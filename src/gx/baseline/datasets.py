"""Deterministic sampling and rejudging before either snapshot is published."""

import json
import random
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from gx.baseline.scoring import rating_group
from gx.baseline.types import Judge, Language, Problem, TestCase
from gx.hub import freeze_dataset
from gx.ports import Hub, Json


class DatasetSource(Protocol):
    def revision(self, repo: str) -> str: ...
    def rows(self, repo: str, revision: str, prefix: str) -> Iterator[Json]: ...


def normalized_problem(row: Json, split: str, *, require_complete: bool = True) -> Problem | None:
    if (
        (require_complete and not row.get("official_tests_complete"))
        or not row.get("official_tests")
        or row.get("input_mode") != "stdio"
        or row.get("interaction_format")
        or row.get("generated_checker")
        or not row.get("executable")
        or (require_complete and not row.get("rating"))
    ):
        return None
    return Problem(
        id=str(row["id"]),
        contest_id=str(row["contest_id"]),
        contest_start=int(row["contest_start"]),
        rating=int(row.get("rating") or 0),
        statement="\n\n".join(
            str(row.get(k) or "")
            for k in ["title", "description", "input_format", "output_format", "note"]
        ),
        time_limit=float(row["time_limit"]),
        memory_limit=int(row["memory_limit"]),
        tests=[TestCase.model_validate(t) for t in row["official_tests"]],
        source_split=split,
        official_tests_complete=bool(row.get("official_tests_complete")),
    )


def submission_language(value: str) -> Language | None:
    if "C++" in value:
        return "cpp"
    if "Python 3" in value or "PyPy 3" in value or "PyPy 2" in value:
        # PyPy 2 is intentionally excluded: Python 2 is not a supported language.
        return None if "PyPy 2" in value else "python"
    return None


def _load_problem_pools(
    source: DatasetSource, problem_repo: str, problem_sha: str
) -> tuple[dict[str, Problem], dict[str, Problem]]:
    codegen_pool: dict[str, Problem] = {}
    hint_pool: dict[str, Problem] = {}
    for split in ["train", "test"]:
        for row in source.rows(problem_repo, problem_sha, f"verifiable/{split}-"):
            problem = normalized_problem(row, split)
            if problem is not None:
                codegen_pool[problem.id] = problem
            hint_problem = normalized_problem(row, split, require_complete=False)
            if hint_problem is not None:
                hint_pool[hint_problem.id] = hint_problem
    return codegen_pool, hint_pool


def _sample_codegen_problems(
    codegen_pool: dict[str, Problem], rng: random.Random
) -> list[Problem]:
    codegen: list[Problem] = []
    for group, count in [("low", 14), ("mid", 14), ("high", 12)]:
        candidates = sorted(
            (p for p in codegen_pool.values() if rating_group(p.rating) == group),
            key=lambda p: p.id,
        )
        if len(candidates) < count:
            raise RuntimeError(f"Insufficient complete official tests in rating group {group}")
        codegen.extend(rng.sample(candidates, count))
    return codegen


def _load_accepted_submissions(
    source: DatasetSource,
    submissions_repo: str,
    submission_sha: str,
    relevant_ids: set[str],
) -> dict[str, tuple[str, Language]]:
    accepted: dict[str, tuple[str, Language]] = {}
    for row in source.rows(submissions_repo, submission_sha, "selected_accepted/"):
        key = str(row["problem_id"])
        language = submission_language(str(row["programmingLanguage"]))
        if key in relevant_ids and key not in accepted and language is not None:
            accepted[key] = (str(row["source"]), language)
    return accepted


def _evaluate_reference(
    problem: Problem,
    accepted: dict[str, tuple[str, Language]],
    judge: Judge,
    verified: dict[str, str],
    reference_failures: dict[str, str],
) -> str | None:
    if problem.id in verified:
        return verified[problem.id]
    if problem.id in reference_failures:
        return None
    if problem.id not in accepted:
        return None
    code, language = accepted[problem.id]
    judgment = judge.evaluate(problem, code, language)
    if judgment.verdict != "AC":
        reference_failures[problem.id] = f"language={language}, verdict={judgment.verdict}"
        return None
    verified[problem.id] = code
    return code


def _validate_codegen_problems(
    codegen: list[Problem],
    accepted: dict[str, tuple[str, Language]],
    judge: Judge,
    verified: dict[str, str],
    reference_failures: dict[str, str],
) -> None:
    for index, problem in enumerate(codegen):
        if _evaluate_reference(problem, accepted, judge, verified, reference_failures) is None:
            reason = reference_failures.get(problem.id, "no supported reference")
            codegen[index] = problem.model_copy(
                update={
                    "judge_supported": False,
                    "checker_type": "unsupported",
                    "judge_reason": f"Accepted reference could not be validated: {reason}",
                }
            )
    if not any(problem.judge_supported for problem in codegen):
        raise RuntimeError("No selected M1 problem could be validated by this judge")


def _collect_incorrect_candidates(
    source: DatasetSource,
    submissions_repo: str,
    submission_sha: str,
    hint_pool: dict[str, Problem],
    accepted: dict[str, tuple[str, Language]],
) -> list[tuple[str, str, Language, str, str]]:
    incorrect = []
    for row in source.rows(submissions_repo, submission_sha, "selected_incorrect/"):
        key = str(row["problem_id"])
        language = submission_language(str(row["programmingLanguage"]))
        if key in hint_pool and key in accepted and language is not None:
            incorrect.append(
                (
                    key,
                    str(row["submission_id"]),
                    language,
                    str(row["source"]),
                    str(row.get("verdict", "")),
                )
            )
    return incorrect


def _select_hint_problems(
    source: DatasetSource,
    submissions_repo: str,
    submission_sha: str,
    hint_pool: dict[str, Problem],
    accepted: dict[str, tuple[str, Language]],
    judge: Judge,
    verified: dict[str, str],
    reference_failures: dict[str, str],
    rng: random.Random,
) -> tuple[list[Problem], dict[str, int]]:
    incorrect = _collect_incorrect_candidates(
        source, submissions_repo, submission_sha, hint_pool, accepted
    )
    rng.shuffle(incorrect)
    targets = {"WA": 36, "TLE": 2, "RE": 2}
    selected: dict[str, list[Problem]] = {v: [] for v in targets}
    used: set[str] = set()
    for key, submission_id, language, code, source_verdict in incorrect:
        if key in used:
            continue
        problem = hint_pool[key]
        judgment = judge.evaluate(problem, code, language)
        verdict = judgment.verdict
        if verdict not in targets or len(selected[verdict]) >= targets[verdict]:
            continue
        correct = _evaluate_reference(problem, accepted, judge, verified, reference_failures)
        if correct is None or judgment.failing_test is None:
            continue
        selected[verdict].append(
            problem.model_copy(
                update={
                    "accepted_code": correct,
                    "incorrect_code": code,
                    "language": language,
                    "submission_id": submission_id,
                    "source_verdict": source_verdict,
                    "verdict": verdict,
                    "failing_test": judgment.failing_test,
                }
            )
        )
        used.add(key)
        if all(len(selected[v]) == count for v, count in targets.items()):
            break
    if any(len(selected[v]) != count for v, count in targets.items()):
        raise RuntimeError(
            f"Insufficient rejudged hint verdicts: { {v: len(s) for v, s in selected.items()} }"
        )
    return [p for verdict in targets for p in selected[verdict]], targets


def _freeze_module_datasets(
    folder: Path,
    lineage: Json,
    codegen: list[Problem],
    hints: list[Problem],
    hub: Hub,
) -> Json:
    result: Json = {"source": lineage}
    for module, problems, repo in [
        ("codegen", codegen, "guidelet/eval-codegen-v1"),
        ("hint", hints, "guidelet/eval-hint-v1"),
    ]:
        target = folder / module
        target.mkdir(parents=True, exist_ok=False)
        module_lineage = {
            **lineage,
            "module": module,
            "official_tests_complete": all(p.official_tests_complete for p in problems),
        }
        (target / "problems.json").write_text(
            json.dumps([p.model_dump() for p in problems], ensure_ascii=False), encoding="utf-8"
        )
        (target / "selection.json").write_text(
            json.dumps(
                {
                    **module_lineage,
                    "selection": [
                        {
                            "id": p.id,
                            "contest_id": p.contest_id,
                            "contest_start": p.contest_start,
                            "contest_date": datetime.fromtimestamp(p.contest_start, UTC)
                            .date()
                            .isoformat(),
                            "source_split": p.source_split,
                            "rating": p.rating,
                        }
                        for p in problems
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        revision, url = freeze_dataset(target, repo, hub, metadata=module_lineage)
        result[module] = {"source": "hf", "repo": repo, "revision": revision}
        result[f"{module}_url"] = url
    return result


def freeze_evaluations(
    source: DatasetSource,
    hub: Hub,
    judge: Judge,
    folder: Path,
    seed: int = 42,
    source_revisions: dict[str, str] | None = None,
) -> Json:
    problem_repo, submissions_repo = "open-r1/codeforces", "open-r1/codeforces-submissions"
    pins = source_revisions or {}
    problem_sha = pins.get(problem_repo) or source.revision(problem_repo)
    submission_sha = pins.get(submissions_repo) or source.revision(submissions_repo)
    codegen_pool, hint_pool = _load_problem_pools(source, problem_repo, problem_sha)
    rng = random.Random(seed)
    codegen = _sample_codegen_problems(codegen_pool, rng)
    accepted = _load_accepted_submissions(
        source, submissions_repo, submission_sha, set(codegen_pool) | set(hint_pool)
    )
    verified: dict[str, str] = {}
    reference_failures: dict[str, str] = {}
    _validate_codegen_problems(codegen, accepted, judge, verified, reference_failures)
    hints, targets = _select_hint_problems(
        source,
        submissions_repo,
        submission_sha,
        hint_pool,
        accepted,
        judge,
        verified,
        reference_failures,
        rng,
    )
    lineage: Json = {
        "seed": seed,
        "problem_source": problem_repo,
        "problem_revision": problem_sha,
        "submission_source": submissions_repo,
        "submission_revision": submission_sha,
        "problem_config": "verifiable",
        "incorrect_config": "selected_incorrect",
        "checker": "tokens",
        "m1_requires_complete_official_tests": True,
        "m2_requires_available_official_tests": True,
        "exclusions": ["interactive", "file IO", "generated_checker"],
        "hint_verdict_counts": targets,
        "judge_unsupported": {p.id: p.judge_reason for p in codegen if not p.judge_supported},
    }
    return _freeze_module_datasets(folder, lineage, codegen, hints, hub)
