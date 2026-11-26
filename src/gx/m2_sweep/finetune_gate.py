"""G2.19 paired analysis and conditional fine-tuning decision."""

import argparse
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from math import ceil, floor
from pathlib import Path
from random import Random
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import Field, PositiveFloat, field_validator

from gx.validation import StrictModel

from .plan import ConditionName


class Bootstrap(StrictModel):
    resamples: Literal[10000]
    confidence: float
    seed: int
    unit: Literal["problem_id"]

    @field_validator("confidence")
    @classmethod
    def check_confidence(cls, value: float) -> float:
        if value != 0.95:
            raise ValueError("G2.19 requires a 95% confidence interval")
        return value


class Top2Policy(StrictModel):
    auto_if_ci_contains_zero: Literal[True]
    otherwise_requires_hau_approval: Literal[True]
    approved_finish_before: str
    early_smoke_max_parameters_b: PositiveFloat


class GpuWindow(StrictModel):
    timezone: str
    pause: str
    resume: str


class Policy(StrictModel):
    dataset: Literal["guidelet/eval-hint-v1"]
    dataset_revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    condition: Literal["baseline_winner"]
    judge: Literal["locked"]
    checkpoint: Literal["final"]
    bootstrap: Bootstrap
    top2: Top2Policy
    gpu_window: GpuWindow


class PairedVerdict(StrictModel):
    item_id: str = Field(min_length=1)
    problem_id: str = Field(min_length=1)
    base_overall: bool
    ft_overall: bool


class LockedComparison(StrictModel):
    dataset: str
    dataset_revision: str
    selected_condition: ConditionName
    judge_config_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pairs: list[PairedVerdict] = Field(min_length=1)


class Top2Smoke(StrictModel):
    train_hours: PositiveFloat
    evaluation_hours: PositiveFloat


@dataclass(frozen=True)
class Delta:
    base_rate: float
    ft_rate: float
    delta: float
    lower: float
    upper: float
    pairs: int
    problems: int

    @property
    def contains_zero(self) -> bool:
        return self.lower <= 0 <= self.upper


def quantile(sorted_values: list[float], probability: float) -> float:
    index = (len(sorted_values) - 1) * probability
    low, high = floor(index), ceil(index)
    return sorted_values[low] + (index - low) * (sorted_values[high] - sorted_values[low])


def paired_bootstrap(rows: Iterable[PairedVerdict], config: Bootstrap) -> Delta:
    groups: dict[str, tuple[int, int]] = {}
    seen: set[str] = set()
    base = tuned = 0
    for row in rows:
        if row.item_id in seen:
            raise ValueError(f"Duplicate evaluation pair {row.item_id}")
        seen.add(row.item_id)
        base += row.base_overall
        tuned += row.ft_overall
        diff, count = groups.get(row.problem_id, (0, 0))
        groups[row.problem_id] = (diff + int(row.ft_overall) - int(row.base_overall), count + 1)
    units = [groups[key] for key in sorted(groups)]
    if not units:
        raise ValueError("Paired evaluation is empty")
    rng = Random(config.seed)
    draws = []
    for _ in range(config.resamples):
        sample = rng.choices(units, k=len(units))
        draws.append(sum(diff for diff, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    alpha = (1.0 - config.confidence) / 2
    return Delta(
        base / len(seen),
        tuned / len(seen),
        (tuned - base) / len(seen),
        quantile(draws, alpha),
        quantile(draws, 1 - alpha),
        len(seen),
        len(units),
    )


def projected_finish(now: datetime, hours: float, window: GpuWindow) -> datetime:
    if now.utcoffset() is None or hours <= 0:
        raise ValueError("Expected a timezone-aware start and positive GPU hours")
    cursor = now.astimezone(ZoneInfo(window.timezone))
    pause, resume = time.fromisoformat(window.pause), time.fromisoformat(window.resume)
    if pause >= resume:
        raise ValueError("Expected a same-day GPU blackout")
    remaining = timedelta(hours=hours)
    while remaining > timedelta():
        cutoff = cursor.replace(hour=pause.hour, minute=pause.minute, second=0, microsecond=0)
        restart = cursor.replace(hour=resume.hour, minute=resume.minute, second=0, microsecond=0)
        if cutoff <= cursor < restart:
            cursor = restart
        if cursor >= restart:
            cutoff += timedelta(days=1)
            restart += timedelta(days=1)
        available = cutoff - cursor
        if remaining <= available:
            return cursor + remaining
        remaining -= available
        cursor = restart
    return cursor


def top2_decision(
    delta: Delta,
    policy: Policy,
    approved: bool,
    now: datetime,
    smoke: Top2Smoke | None,
) -> tuple[str, datetime | None]:
    """Evaluate G2.19: enforce the 29/11 10:00 deadline on BOTH CI-zero and Hau-approved branches."""
    if not delta.contains_zero and not approved:
        return "hold_requires_hau_approval", None
    if smoke is None:
        return "hold_requires_top2_smoke", None
    eta = projected_finish(now, smoke.train_hours + smoke.evaluation_hours, policy.gpu_window)
    cutoff = datetime.fromisoformat(policy.top2.approved_finish_before)
    if eta >= cutoff:
        return "hold_misses_deadline", eta
    if delta.contains_zero:
        return "eligible_ci_contains_zero_within_deadline", eta
    return "eligible_hau_approved_within_deadline", eta


def evaluate_gate(
    policy_path: Path,
    comparison_path: Path,
    now: datetime,
    top2_smoke_path: Path | None = None,
    hau_approved: bool = False,
) -> dict[str, object]:
    policy = Policy.model_validate(yaml.safe_load(policy_path.read_bytes()), strict=True)
    comparison = LockedComparison.model_validate_json(comparison_path.read_bytes(), strict=True)
    if (comparison.dataset, comparison.dataset_revision) != (
        policy.dataset,
        policy.dataset_revision,
    ):
        raise ValueError("Comparison must use the locked eval-hint-v1 revision")
    smoke = (
        Top2Smoke.model_validate_json(top2_smoke_path.read_bytes(), strict=True)
        if top2_smoke_path
        else None
    )
    delta = paired_bootstrap(comparison.pairs, policy.bootstrap)
    decision, eta = top2_decision(delta, policy, hau_approved, now, smoke)
    return {
        **asdict(delta),
        "ci_contains_zero": delta.contains_zero,
        "bootstrap": policy.bootstrap.model_dump(mode="json"),
        "dataset_revision": comparison.dataset_revision,
        "condition": comparison.selected_condition,
        "judge_config_sha256": comparison.judge_config_sha256,
        "top2_decision": decision,
        "top2_projected_finish": eta.isoformat() if eta else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("configs/m2-sweep/finetune-gate.yaml"))
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--top2-smoke", type=Path)
    parser.add_argument("--hau-approved", action="store_true")
    parser.add_argument("--now", required=True, type=datetime.fromisoformat)
    args = parser.parse_args()
    try:
        report = evaluate_gate(
            args.policy, args.comparison, args.now, args.top2_smoke, args.hau_approved
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
