"""Deterministic sampling of Codeforces submissions."""

import random
from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

from pydantic import Field

from gx.validation import StrictModel

WrongVerdict = Literal["WA", "TLE", "RTE"]


class Reference(StrictModel):
    source: str
    source_submission_id: str
    language: str
    code: str


class Submission(Reference):
    problem_id: str
    verdict: WrongVerdict
    statement: str
    failing_test: None
    references: list[Reference]

    @property
    def key(self) -> tuple[str, str]:
        return self.problem_id, self.source_submission_id


class Selection(StrictModel):
    source: Literal["CODEFORCES"]
    seed: int
    max_per_problem: int = Field(gt=0)
    target_accepted: int = Field(gt=0)
    languages: Literal["all"]


def select(rows: Iterable[Submission], config: Selection) -> list[Submission]:
    groups: dict[str, list[Submission]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if row.key in seen:
            raise ValueError(f"Duplicate submission: {row.key}")
        seen.add(row.key)
        groups[row.problem_id].append(row)
    problems = sorted(groups)
    rng = random.Random(config.seed)
    rng.shuffle(problems)
    queue = []
    for problem in problems:
        candidates = sorted(groups[problem], key=lambda row: row.source_submission_id)
        rng.shuffle(candidates)
        queue.extend(candidates[: config.max_per_problem])
    return queue
