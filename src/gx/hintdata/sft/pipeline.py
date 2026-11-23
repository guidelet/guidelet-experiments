import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Protocol, Self

from pydantic import StrictBool, model_validator

from gx.hintdata.sampling.ids import codeforces_id
from gx.hintdata.teacher.models import LEVELS, AcceptedSample, HintRow, Level, Turn
from gx.hintdata.teacher.prompt import TeacherPrompts, diagnostic_json
from gx.modules.m2_pilot.parsers import parse_diagnostic_json
from gx.ports import Json
from gx.validation import StrictModel

from .config import Split
from .rules import HintFilter


class JudgeVerdict(StrictModel):
    item_id: str
    correct: StrictBool | None
    informative: StrictBool | None
    conceal: StrictBool | None
    comprehensible: StrictBool | None
    overall: StrictBool | None
    rationale: str | None = None
    status: str
    model_id: str
    revision: str
    serving_mode: str
    prompt_version: str
    generated_at: str

    @model_validator(mode="after")
    def require_complete_rubric_on_success(self) -> Self:
        rubric = (self.correct, self.informative, self.conceal, self.comprehensible, self.overall)
        if self.status == "ok" and None in rubric:
            raise ValueError("An ok judge verdict requires all rubric fields")
        return self


class Cache(Protocol):
    def get(self, key: str, digest: str, compute: Callable[[], Json]) -> Json: ...


def digest(data: object) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Joined:
    batch: int
    sample: AcceptedSample
    teacher: HintRow

    def key(self, turn: Turn) -> str:
        return f"{self.sample.sample_id}:{turn}"

    def item(self, level: Level, text: str) -> Json:
        return {
            "item_id": self.key(level),
            "sample_id": self.sample.sample_id,
            "batch": self.batch,
            "level": level,
            "hint": text,
            "statement": self.sample.statement,
            "code": self.sample.code,
            "failing_test": self.sample.failing_test.model_dump(),
            "references": self.sample.references,
            "teacher": {
                "model_id": self.teacher.model_id,
                "revision": self.teacher.revision,
                "prompt_version": self.teacher.prompt_version,
            },
        }


def join(batch: int, samples: Iterable[AcceptedSample], hints: Iterable[HintRow]) -> list[Joined]:
    accepted: dict[str, AcceptedSample] = {}
    for sample in samples:
        if sample.sample_id in accepted:
            raise ValueError(f"Duplicate accepted sample_id: {sample.sample_id}")
        accepted[sample.sample_id] = sample
    result: list[Joined] = []
    seen: set[str] = set()
    for hint in hints:
        key = hint.sample_id
        if key not in accepted:
            raise ValueError(f"Missing accepted sample_id {key} in batch {batch}")
        if key in seen:
            raise ValueError(f"Duplicate teacher sample_id: {key}")
        sample = accepted[key]
        if (sample.problem_id, sample.language) != (hint.problem_id, hint.language):
            raise ValueError(f"Teacher identity differs from accepted sample {key}")
        result.append(Joined(batch, sample, hint))
        seen.add(key)
    return result


def _decision(row: Joined, level: Level, rules: HintFilter) -> Json:
    if row.teacher.status != "ok":
        return {"reason": f"teacher_{row.teacher.status}"}
    hint = row.teacher.hints.get(level)
    if hint is None or hint.level != level:
        raise ValueError(f"Missing or invalid hint for {row.key(level)}")
    if hint.status == "insufficient_evidence":
        return {"reason": "insufficient_evidence"}
    if not hint.hint:
        raise ValueError(f"Empty ok hint for {row.key(level)}")
    references = [entry["code"] for entry in row.sample.references if isinstance(entry, dict)]
    if len(references) != len(row.sample.references) or any(
        not isinstance(code, str) for code in references
    ):
        raise ValueError(f"Invalid AC references for {row.sample.sample_id}")
    return {"reason": rules.evaluate(hint.hint, row.sample.code, references)}


def _bucket(batch: int, level: str) -> str:
    return f"{batch}:{level}"


def prefilter(
    rows: Iterable[Joined], rules: HintFilter, cache: Cache, detector_version: str
) -> tuple[list[Json], dict[str, Counter[str]]]:
    items: list[Json] = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    rules_config = [rules.rules.model_dump(mode="json"), detector_version]
    seen: set[str] = set()
    for row in rows:
        if row.sample.sample_id in seen:
            raise ValueError(f"Duplicate sample_id across batches: {row.sample.sample_id}")
        seen.add(row.sample.sample_id)
        lineage = digest(
            [rules_config, row.batch, row.sample.model_dump(), row.teacher.model_dump()]
        )
        for level in LEVELS:
            result = cache.get(row.key(level), lineage, partial(_decision, row, level, rules))
            reason: str = result["reason"]
            counter = counts[_bucket(row.batch, level)]
            counter["input"] += 1
            counter["after_lingua" if reason == "kept" else reason] += 1
            if reason in ("code_block", "reference_overlap", "not_vietnamese", "kept"):
                counter["eligible"] += 1
            if reason in ("not_vietnamese", "kept"):
                counter["after_code"] += 1
            if reason == "kept":
                hint = row.teacher.hints[level]
                assert hint is not None and hint.hint is not None
                items.append(row.item(level, hint.hint))
    return items, dict(counts)


def _example(row: Joined, turn: Turn, prompts: TeacherPrompts, cache: Cache) -> Json:
    raw = row.teacher.raw[turn]
    key = row.key(turn)
    diagnosis = parse_diagnostic_json(row.teacher.raw["diagnosis"])
    if diagnosis is None or diagnosis != row.teacher.diagnosis:
        raise ValueError(f"Cannot reproduce teacher diagnosis for {key}")

    def render() -> Json:
        messages = (
            prompts.build(row.sample, turn)
            if turn == "diagnosis"
            else prompts.build(
                row.sample,
                turn,
                diagnostic_json(diagnosis.model_dump()),
                f"{diagnosis.issue_id}: {diagnosis.relevant_region}",
            )
        )
        return {
            "item_id": key,
            "sample_id": row.sample.sample_id,
            "problem_id": row.sample.problem_id,
            "batch": row.batch,
            "level": turn,
            "messages": [*messages, {"role": "assistant", "content": raw}],
        }

    lineage = digest([prompts.sha256, row.batch, row.sample.model_dump(), row.teacher.model_dump()])
    return cache.get(key, lineage, render)


def build_examples(
    rows: Iterable[Joined],
    items: dict[str, Json],
    verdicts: dict[str, JudgeVerdict],
    prompts: Callable[[str], TeacherPrompts],
    cache: Cache,
    counts: dict[str, Counter[str]],
) -> list[Json]:
    examples: list[Json] = []
    matched: set[str] = set()
    for row in rows:
        selected: list[Level] = []
        for level in LEVELS:
            key = row.key(level)
            if key not in items:
                continue
            matched.add(key)
            hint = row.teacher.hints[level]
            if hint is None or hint.hint is None or row.item(level, hint.hint) != items[key]:
                raise ValueError(f"Prefilter input differs from teacher data for {key}")
            counter = counts[_bucket(row.batch, level)]
            verdict = verdicts.get(key)
            counter["judge_input"] += 1
            if verdict is None:
                counter["judge_missing"] += 1
                continue
            if verdict.status != "ok":
                counter["judge_not_ok"] += 1
                continue
            counter["judge_ok"] += 1
            if not verdict.overall:
                counter["judge_overall_false"] += 1
                continue
            counter["judge_pass"] += 1
            selected.append(level)
        if selected:
            templates = prompts(row.teacher.prompt_version)
            examples.extend(_example(row, level, templates, cache) for level in selected)
            raw = row.teacher.raw.get("diagnosis")
            if raw is not None and parse_diagnostic_json(raw) is not None:
                examples.append(_example(row, "diagnosis", templates, cache))
    if matched != items.keys():
        raise ValueError("Prefilter contains items absent from the teacher snapshot")
    return examples


def split_examples(examples: list[Json], config: Split) -> tuple[list[Json], list[Json]]:
    problems = sorted({codeforces_id(row["problem_id"]) for row in examples})
    random.Random(config.seed).shuffle(problems)
    validation_count = min(
        len(problems) - 1, max(1, round(len(problems) * config.validation_fraction))
    )
    validation = set(problems[: max(0, validation_count)])
    train: list[Json] = []
    val: list[Json] = []
    for row in examples:
        target = val if codeforces_id(row["problem_id"]) in validation else train
        target.append(row)
    return train, val
