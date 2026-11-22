"""Ordered regrading and reporting for M2 teacher input."""

from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from statistics import median
from typing import Protocol

from gx.baseline.types import Judge, Judgment, Problem
from gx.hintdata.sampling import Selection, Submission, select
from gx.hintdata.sampling.ids import codeforces_id
from gx.ports import Json


class SubmissionJudge(Judge, Protocol):
    def discover_languages(self) -> None: ...
    def evaluate(self, problem: Problem, code: str, language: str) -> Judgment: ...


class InputSource(Protocol):
    def load(self) -> tuple[str, list[Submission]]: ...


class OfficialTests(Protocol):
    def load(self, problem_ids: set[str]) -> Mapping[str, Problem]: ...


class ResultStore(Protocol):
    def queue(self, rows: list[Submission]) -> str: ...
    def completed(self) -> Iterable[Json]: ...
    def append(self, row: Json) -> None: ...
    def manifest(self, data: Json) -> None: ...


class JudgeError(RuntimeError):
    """The judge could not establish a verdict."""


class UnsupportedLanguage(JudgeError):
    """The judge cannot run the submission language."""


@dataclass(frozen=True)
class RunSettings:
    selection: Selection
    revision: str
    concurrency: int
    git_sha: str
    judge_host: str
    max_attempted: int | None = None


def _describe(counts: Counter[str]) -> Json:
    return {
        "max": max(counts.values(), default=0),
        "median": median(counts.values()) if counts else 0,
    }


class Regrade:
    def __init__(
        self,
        source: InputSource,
        official: OfficialTests,
        store: ResultStore,
        judge: SubmissionJudge,
        now: Callable[[], datetime],
    ) -> None:
        self.source = source
        self.official = official
        self.store = store
        self.judge = judge
        self.now = now

    def _grade(self, item: Submission, problem: Problem, rank: int, settings: RunSettings) -> Json:
        row: Json = {
            "sample_id": f"{item.problem_id}:{item.source_submission_id}",
            "source": item.source,
            "problem_id": item.problem_id,
            "source_submission_id": item.source_submission_id,
            "language": item.language,
            "verdict_original": item.verdict,
            "verdict_regraded": None,
            "selection": {
                "seed": settings.selection.seed,
                "max_per_problem": settings.selection.max_per_problem,
                "queue_rank": rank,
            },
        }
        try:
            result = self.judge.evaluate(problem, item.code, item.language.lower())
        except UnsupportedLanguage:
            return {**row, "reason": "unsupported_language"}
        except JudgeError as error:
            return {**row, "reason": "judge_error", "error": str(error)}
        row["verdict_regraded"] = "RTE" if result.verdict == "RE" else result.verdict
        if result.verdict in ("AC", "CE"):
            return {**row, "reason": "regraded_ac" if result.verdict == "AC" else "compile_error"}
        test = result.failing_test
        if test is None:
            return {**row, "reason": "judge_error", "error": "Missing failing test"}
        return {
            **row,
            "code": item.code,
            "statement": item.statement,
            "references": [ref.model_dump() for ref in item.references],
            "failing_test": {
                "input": test.input,
                "expected_output": test.output,
                "actual_output": result.actual,
            },
            "judge": {
                "name": "testgen",
                "version": "1.1",
                "commit": self.judge.image_id,
                "host": settings.judge_host,
            },
            "regraded_at": self.now().isoformat(),
        }

    def run(
        self,
        settings: RunSettings,
        eval_ids: Callable[[], Mapping[str, set[str]]],
        config: Json,
    ) -> Json:
        report: Json = {
            "git_sha": settings.git_sha,
            "config": config,
            "schema_version": "hint-sft-input-v1",
            "judge_host": settings.judge_host,
            "open_r1_revision": settings.revision,
        }
        results: list[Json] = []
        try:
            sha, rows = self.source.load()
            ids = {row.problem_id for row in rows}
            report.update(input_sha256=sha, cf_rows=len(rows), problems=len(ids))
            canonical_ids = {codeforces_id(problem_id) for problem_id in ids}
            overlap = {
                name: len(canonical_ids & {codeforces_id(member) for member in members})
                for name, members in eval_ids().items()
            }
            report["eval_overlap"] = overlap
            if any(overlap.values()):
                raise ValueError(f"Codeforces problem overlap with eval: {overlap}")
            problems = self.official.load(ids)
            report.update(
                no_tests=len(ids - problems.keys()),
                problems_with_tests=len(problems),
                mean_tests_per_problem=(
                    sum(len(p.tests) for p in problems.values()) / len(problems) if problems else 0
                ),
            )
            queue = select((row for row in rows if row.problem_id in problems), settings.selection)
            report.update(
                queue_length=len(queue),
                queue_sha256=self.store.queue(queue),
                queue_languages=dict(Counter(row.language for row in queue)),
                queue_samples_per_problem=_describe(Counter(row.problem_id for row in queue)),
            )
            previous = sorted(
                self.store.completed(), key=lambda row: row["selection"]["queue_rank"]
            )
            if len(previous) > len(queue):
                raise ValueError("Saved results exceed queue length")
            for rank, result in enumerate(previous, 1):
                if (
                    result["selection"]["queue_rank"] != rank
                    or (result["problem_id"], result["source_submission_id"]) != queue[rank - 1].key
                ):
                    raise ValueError(f"Saved result differs from queue at rank {rank}")
            results.extend(previous)
            self.judge.discover_languages()
            self._process(settings, problems, queue, results)
            if (
                settings.max_attempted is None
                and sum("reason" not in row for row in results) < settings.selection.target_accepted
            ):
                raise ValueError("Queue exhausted before target_accepted")
            if settings.max_attempted is not None and len(results) != settings.max_attempted:
                raise ValueError("Queue exhausted before smoke sample limit")
            report["status"] = "finished"
        except BaseException as error:
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            accepted = [row for row in results if "reason" not in row]
            matrix: dict[str, Counter[str]] = {}
            for row in results:
                original = row["verdict_original"]
                verdict = row["verdict_regraded"]
                if verdict is not None:
                    matrix.setdefault(original, Counter())[verdict] += 1
            report.update(
                processed=len(results),
                judged=sum(
                    row["reason"] != "unsupported_language" for row in results if "reason" in row
                )
                + len(accepted),
                accepted=len(accepted),
                rejected=dict(Counter(row["reason"] for row in results if "reason" in row)),
                verdict_matrix={key: dict(count) for key, count in matrix.items()},
                accepted_languages=dict(Counter(row["language"] for row in accepted)),
                accepted_samples_per_problem=_describe(
                    Counter(row["problem_id"] for row in accepted)
                ),
            )
            self.store.manifest(report)
        return report

    def _process(
        self,
        settings: RunSettings,
        problems: Mapping[str, Problem],
        queue: list[Submission],
        results: list[Json],
    ) -> None:
        accepted = sum("reason" not in row for row in results)
        recent = deque((row.get("reason") == "judge_error" for row in results), maxlen=100)
        limit = min(len(queue), settings.max_attempted or len(queue))
        with ThreadPoolExecutor(max_workers=settings.concurrency) as executor:
            while True:
                if len(recent) == 100 and sum(recent) > 5:
                    raise JudgeError("judge_error exceeded 5% in the last 100 submissions")
                remaining = settings.selection.target_accepted - accepted
                start = len(results)
                width = min(settings.concurrency, remaining, limit - start)
                if width <= 0:
                    break
                pending = [
                    executor.submit(self._grade, row, problems[row.problem_id], index + 1, settings)
                    for index, row in enumerate(queue[start : start + width], start)
                ]
                for future in pending:
                    result = future.result()
                    self.store.append(result)
                    results.append(result)
                    recent.append(result.get("reason") == "judge_error")
                    accepted += "reason" not in result
                    if len(recent) == 100 and sum(recent) > 5:
                        raise JudgeError("judge_error exceeded 5% in the last 100 submissions")
