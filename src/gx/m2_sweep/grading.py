from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256

from gx.hintdata.judge.models import FailingTest, JudgeItem, Provenance
from gx.hintdata.sft.rules import HintFilter

from .plan import Gates
from .runner import Example, Result


@dataclass(frozen=True)
class Gate:
    generated: int
    usable_hints: int
    code_leak_rate: float | None
    non_vietnamese_rate: float | None
    invalid_rate: float
    passes: bool


def prefilter(
    rows: Iterable[Result],
    examples: dict[str, Example],
    rules: HintFilter,
    config: Gates,
) -> dict[tuple[str, str, int], Gate]:
    groups: dict[tuple[str, str, int], list[Result]] = defaultdict(list)
    for row in rows:
        groups[row.model_id, row.condition, row.seed].append(row)
    report: dict[tuple[str, str, int], Gate] = {}
    for key, group in groups.items():
        leaks = non_vietnamese = usable = 0
        for row in group:
            if row.status != "ok" or not row.hint:
                continue
            usable += 1
            problem = examples[row.problem_id].problem
            leaks += rules.has_code_leak(
                row.hint,
                problem.incorrect_code,
                (problem.accepted_code,),
            )
            non_vietnamese += not rules.is_vietnamese(row.hint, problem.incorrect_code)
        leak_rate = leaks / usable if usable else None
        language_rate = non_vietnamese / usable if usable else None
        invalid_rate = (len(group) - usable) / len(group)
        passes = (
            leak_rate is not None
            and leak_rate <= config.max_code_leak_rate
            and language_rate is not None
            and language_rate <= config.max_non_vietnamese_rate
            and invalid_rate <= config.max_invalid_rate
        )
        report[key] = Gate(len(group), usable, leak_rate, language_rate, invalid_rate, passes)
    return report


def judge_items(
    rows: Iterable[Result],
    examples: dict[str, Example],
    gates: dict[tuple[str, str, int], Gate],
) -> Iterator[JudgeItem]:
    for row in rows:
        if (
            row.status != "ok"
            or not row.hint
            or not gates[row.model_id, row.condition, row.seed].passes
        ):
            continue
        example = examples[row.problem_id]
        evidence = example.evidence
        problem = example.problem
        sample_id = judge_id(row).removesuffix(":L2")
        yield JudgeItem(
            item_id=f"{sample_id}:L2",
            sample_id=sample_id,
            batch=row.seed,
            level="L2",
            hint=row.hint,
            statement=problem.statement,
            code=problem.incorrect_code,
            failing_test=FailingTest(
                input=evidence.failing_input,
                expected_output=evidence.expected_output,
                actual_output=evidence.actual_output,
            ),
            references=[example.reference],
            machine_verdict=evidence.rejudged_verdict,
            teacher=Provenance(
                model_id=row.model_id,
                revision=row.revision,
                prompt_version=row.prompt_version,
            ),
        )


def judge_id(row: Result) -> str:
    return sha256(row.model_dump_json().encode()).hexdigest() + ":L2"
