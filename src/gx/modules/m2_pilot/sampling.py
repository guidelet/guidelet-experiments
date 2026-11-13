"""Deterministic dataset validation, pilot/tune splitting, and derangement pairing."""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from gx.baseline.types import Problem

SplitName = Literal["pilot", "tune"]
ALLOWED_SOURCE_VERDICTS: frozenset[str] = frozenset({"WA", "TLE", "RE"})


@dataclass(frozen=True)
class ProblemSplits:
    """Disjoint deterministic problem splits sampled from eval-hint-v1."""

    pilot: tuple[Problem, ...]
    tune: tuple[Problem, ...]


def validate_hint_dataset_problems(problems: Sequence[Problem]) -> None:
    """Verify required fields on every problem before splitting or execution."""
    if not problems:
        raise ValueError("Dataset snapshot contains zero problems")
    seen_ids: set[str] = set()
    for problem in problems:
        if problem.id in seen_ids:
            raise ValueError(f"Duplicate problem ID in dataset: {problem.id!r}")
        seen_ids.add(problem.id)
        if problem.verdict not in ALLOWED_SOURCE_VERDICTS:
            raise ValueError(
                f"Problem {problem.id!r} has unsupported verdict {problem.verdict!r}; "
                f"expected one of {sorted(ALLOWED_SOURCE_VERDICTS)}"
            )
        if not problem.statement.strip():
            raise ValueError(f"Problem {problem.id!r} missing problem statement")
        if not problem.accepted_code.strip():
            raise ValueError(f"Problem {problem.id!r} missing accepted_code")
        if not problem.incorrect_code.strip():
            raise ValueError(f"Problem {problem.id!r} missing incorrect_code")
        if problem.failing_test is None:
            raise ValueError(f"Problem {problem.id!r} missing failing_test")


def split_pilot_problems(
    problems: Sequence[Problem],
    sample_seed: int,
    wa_count: int = 16,
) -> ProblemSplits:
    """Split dataset into deterministic pilot (all TLE/RE + wa_count WA) and tune."""
    validate_hint_dataset_problems(problems)
    ordered = sorted(problems, key=lambda p: p.id)
    non_wa = [p for p in ordered if p.verdict in {"TLE", "RE"}]
    wa = [p for p in ordered if p.verdict == "WA"]
    if wa_count < 0 or len(wa) < wa_count:
        raise ValueError(f"Requested {wa_count} WA problems, only {len(wa)} available")
    rng = random.Random(sample_seed)
    chosen_wa = rng.sample(wa, wa_count)
    pilot_ids = {p.id for p in non_wa} | {p.id for p in chosen_wa}
    pilot = tuple(p for p in ordered if p.id in pilot_ids)
    tune = tuple(p for p in ordered if p.id not in pilot_ids)
    return ProblemSplits(pilot=pilot, tune=tune)


def select_pilot_problems(
    problems: Sequence[Problem],
    sample_seed: int,
    wa_count: int = 16,
    split: SplitName = "pilot",
) -> tuple[Problem, ...]:
    """Return the selected split (pilot or tune) deterministically by sample_seed."""
    splits = split_pilot_problems(problems, sample_seed=sample_seed, wa_count=wa_count)
    return splits.pilot if split == "pilot" else splits.tune


def build_other_problem_pairing(problem_ids: Sequence[str], pair_seed: int) -> dict[str, str]:
    """Build a deterministic derangement mapping every problem_id to a different one."""
    unique_ids = sorted(problem_ids)
    if len(unique_ids) != len(set(unique_ids)):
        raise ValueError("Duplicate problem IDs passed to build_other_problem_pairing")
    if len(unique_ids) < 2:
        raise ValueError("other_problem_hint requires at least 2 selected problems")
    rng = random.Random(pair_seed)
    shuffled = list(unique_ids)
    for _ in range(256):
        rng.shuffle(shuffled)
        if all(src != dst for src, dst in zip(unique_ids, shuffled, strict=True)):
            return dict(zip(unique_ids, shuffled, strict=True))
    # Fallback guaranteed derangement: cyclic rotation of shuffled order if rejection loop exhausted.
    rotated = [*unique_ids[1:], unique_ids[0]]
    return dict(zip(unique_ids, rotated, strict=True))
