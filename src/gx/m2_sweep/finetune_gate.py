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

from .human_eval import BlindKeyManifest, load_human_labels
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


class JudgeCalibrationMetrics(StrictModel):
    judge_name: str = Field(min_length=1)
    vs_annotator: str = Field(min_length=1)
    n: int = Field(gt=0)
    po: float = Field(ge=0, le=1)
    tpr: float = Field(ge=0, le=1)
    tnr: float = Field(ge=0, le=1)
    always_true_baseline: float = Field(ge=0, le=1)


def _pairs_from_blind_labels(
    key: BlindKeyManifest,
    labels: dict[str, bool],
) -> tuple[list[PairedVerdict], list[PairedVerdict], dict[str, int]]:
    """Build primary (denominator N, invalid=False) and paired-valid-only sensitivity pairs."""
    by_problem: dict[str, dict[str, bool]] = {}
    valid_by_problem: dict[str, set[str]] = {}
    for entry in key.entries:
        if entry.item_id not in labels:
            raise ValueError(f"Missing human label for blind item {entry.item_id}")
        by_problem.setdefault(entry.problem_id, {})[entry.source] = labels[entry.item_id]
        valid_by_problem.setdefault(entry.problem_id, set()).add(entry.source)
    invalid_base = 0
    invalid_ft = 0
    invalid_by_problem: dict[str, set[str]] = {}
    for inv in key.invalid_entries:
        if inv.source in by_problem.get(inv.problem_id, {}):
            raise ValueError(f"Duplicate valid and invalid entry for {inv.problem_id}/{inv.source}")
        by_problem.setdefault(inv.problem_id, {})[inv.source] = False
        invalid_by_problem.setdefault(inv.problem_id, set()).add(inv.source)
        if inv.source == "base":
            invalid_base += 1
        else:
            invalid_ft += 1
    expected_problems = sorted(set(key.all_problems) | set(by_problem))
    primary_pairs: list[PairedVerdict] = []
    paired_valid_pairs: list[PairedVerdict] = []
    both_invalid = 0
    for pid in expected_problems:
        arms = by_problem.get(pid, {})
        if set(arms) != {"base", "ft"}:
            raise ValueError(f"Incomplete base/ft pair for problem {pid}")
        verdict = PairedVerdict(
            item_id=f"{pid}:L2",
            problem_id=pid,
            base_overall=arms["base"],
            ft_overall=arms["ft"],
        )
        primary_pairs.append(verdict)
        if valid_by_problem.get(pid) == {"base", "ft"}:
            paired_valid_pairs.append(verdict)
        if invalid_by_problem.get(pid) == {"base", "ft"}:
            both_invalid += 1
    counts = {
        "total_problems": len(expected_problems),
        "base_invalid": invalid_base,
        "ft_invalid": invalid_ft,
        "both_invalid": both_invalid,
        "paired_valid_problems": len(paired_valid_pairs),
    }
    return primary_pairs, paired_valid_pairs, counts


def evaluate_human_gate(
    policy_path: Path,
    blind_key_path: Path,
    now: datetime,
    *,
    hau_labels_path: Path | None = None,
    khoi_labels_path: Path | None = None,
    judge_comparison_path: Path | None = None,
    judge_calibration: list[JudgeCalibrationMetrics] | None = None,
    top2_smoke_path: Path | None = None,
    hau_approved: bool = False,
    human_deadline: str = "2026-11-29T10:00:00+07:00",
) -> dict[str, object]:
    """G2.62/G2.65: primary G2.19 gate on blind human HOverall (Hau), with paired-valid sensitivity."""
    policy = Policy.model_validate(yaml.safe_load(policy_path.read_bytes()), strict=True)
    key = BlindKeyManifest.model_validate_json(blind_key_path.read_bytes(), strict=True)
    smoke = (
        Top2Smoke.model_validate_json(top2_smoke_path.read_bytes(), strict=True)
        if top2_smoke_path
        else None
    )

    judge_secondary: dict[str, object] | None = None
    judge_delta: Delta | None = None
    if judge_comparison_path is not None:
        comp = LockedComparison.model_validate_json(
            judge_comparison_path.read_bytes(), strict=True
        )
        judge_delta = paired_bootstrap(comp.pairs, policy.bootstrap)
        cal_rows = [row.model_dump(mode="json") for row in (judge_calibration or [])]
        judge_secondary = {
            **asdict(judge_delta),
            "ci_contains_zero": judge_delta.contains_zero,
            "judge_config_sha256": comp.judge_config_sha256,
            "calibration": cal_rows,
            "warning": (
                'Judge khong vuot baseline "luon True" (120b-low vs Hau p_o=0.800 = baseline 0.800); '
                "chi mang gia tri phu/thu bac, doc cung CI."
            ),
        }

    if hau_labels_path is not None:
        hau_raw = load_human_labels(hau_labels_path)
        hau_pairs, valid_pairs, invalid_summary = _pairs_from_blind_labels(
            key, {iid: row.overall for iid, row in hau_raw.items()}
        )
        delta = paired_bootstrap(hau_pairs, policy.bootstrap)
        sens_payload: dict[str, object] | None = None
        if valid_pairs:
            sens_delta = paired_bootstrap(valid_pairs, policy.bootstrap)
            sens_payload = {
                **asdict(sens_delta),
                "ci_contains_zero": sens_delta.contains_zero,
            }
        decision, eta = top2_decision(delta, policy, hau_approved, now, smoke)
        khoi_agreement: dict[str, object] | None = None
        if khoi_labels_path is not None:
            khoi_raw = load_human_labels(khoi_labels_path)
            overlap_ids = [e.item_id for e in key.entries if e.in_khoi_subset]
            missing_k = [iid for iid in overlap_ids if iid not in khoi_raw]
            if missing_k:
                raise ValueError(f"Missing Khoi labels for {len(missing_k)} overlap items")
            agree = sum(hau_raw[iid].overall == khoi_raw[iid].overall for iid in overlap_ids)
            khoi_agreement = {
                "overlap_items": len(overlap_ids),
                "raw_agreement_hoverall": agree / len(overlap_ids),
            }
        return {
            "metric_source": "human_hoverall",
            "primary_annotator": "hau",
            "fallback_used": False,
            "limitation": None,
            **asdict(delta),
            "ci_contains_zero": delta.contains_zero,
            "bootstrap": policy.bootstrap.model_dump(mode="json"),
            "invalid_counts": invalid_summary,
            "sensitivity_paired_valid": sens_payload,
            "top2_decision": decision,
            "top2_projected_finish": eta.isoformat() if eta else None,
            "khoi_overlap": khoi_agreement,
            "secondary_judge_120b_low": judge_secondary,
        }

    # Human labels unavailable: fallback to secondary judge only if allowed & record limitation
    if judge_delta is None:
        raise ValueError("Cannot evaluate G2.62 gate without human labels or fallback judge verdicts")
    decision, eta = top2_decision(judge_delta, policy, hau_approved, now, smoke)
    return {
        "metric_source": "judge_120b_low_fallback",
        "primary_annotator": None,
        "fallback_used": True,
        "limitation": (
            f"Human labels unavailable before deadline {human_deadline}; "
            "fell back to secondary judge 120b-low (which does not beat always-True baseline)."
        ),
        **asdict(judge_delta),
        "ci_contains_zero": judge_delta.contains_zero,
        "bootstrap": policy.bootstrap.model_dump(mode="json"),
        "top2_decision": decision,
        "top2_projected_finish": eta.isoformat() if eta else None,
        "khoi_overlap": None,
        "secondary_judge_120b_low": judge_secondary,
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
