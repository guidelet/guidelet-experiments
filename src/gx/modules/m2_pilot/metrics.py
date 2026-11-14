"""Metrics, coverage/code-block/truncation rates, and summary CSV exports for MOD-M2-pilot."""

import csv
import io
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from gx.framework.metrics import MetricKind, MetricRegistry
from gx.framework.stats import wilson
from gx.modules.m2_pilot.conditions import ConditionRegistry
from gx.modules.m2_pilot.parsers import (
    require_bool,
    require_float,
    require_int,
    require_str,
    row_unit_label,
)
from gx.ports import GpuSnapshot, Json, Metrics, Storage

_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_STUDENT_CSV_FIELDS = (
    "student_model",
    "condition",
    "n",
    "ac_count",
    "ac_rate",
    "ac_gain",
    "wilson_low",
    "wilson_high",
    "mean_input_tokens",
    "mean_output_tokens",
    "mean_seconds",
    "truncated_count",
    "truncated_rate",
)
_HINT_CSV_FIELDS = (
    "hint_model",
    "level",
    "n",
    "ok_count",
    "insufficient_evidence_count",
    "invalid_output_count",
    "ok_rate",
    "code_block_rate",
    "truncated_count",
    "truncated_rate",
    "mean_output_tokens",
    "mean_seconds",
)
_TIMING_CSV_FIELDS = (
    "model_id",
    "requests",
    "truncated_count",
    "max_tokens_truncated_rate",
    "mean_output_tokens",
    "mean_seconds",
    "mean_tokens_per_second",
    "gpu_free_at_start_mib",
    "gpu_shared",
)


def sanitize_metric_key(raw: str) -> str:
    """Sanitize repo IDs and condition names for scalar tracking keys."""
    return _SANITIZE_RE.sub("_", raw).strip("_")


def _resolve_baseline_condition(
    baseline_condition: str | None,
    condition_registry: ConditionRegistry | None,
) -> str:
    if condition_registry is not None:
        reg_baseline = condition_registry.baseline_condition_name()
        if baseline_condition is not None:
            if not baseline_condition.strip():
                raise ValueError("Parameter 'baseline_condition' must be non-empty")
            condition_registry.get(baseline_condition)
            return baseline_condition
        return reg_baseline
    if baseline_condition is not None:
        if not baseline_condition.strip():
            raise ValueError("Parameter 'baseline_condition' must be non-empty")
        return baseline_condition
    raise ValueError("Baseline condition is required via 'baseline_condition' or 'condition_registry'")


def _completion_tokens_of(row: Mapping[str, object]) -> int:
    return require_int(row, "completion_tokens")


def _write_csv(
    storage: Storage,
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, str | int | float]],
) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    if not storage.exists(path):
        storage.write_text(path, buf.getvalue())


def _compute_student_section(
    student_rows: Sequence[Json],
    baseline_condition: str,
) -> tuple[Metrics, list[dict[str, str | int | float]]]:
    grouped: dict[tuple[str, str], list[Json]] = defaultdict(list)
    for row in student_rows:
        grouped[(require_str(row, "model_id", non_empty=True), require_str(row, "condition", non_empty=True))].append(row)
    baseline_rates = {
        model_id: sum(1 for r in items if require_bool(r, "ac")) / len(items)
        for (model_id, cond), items in grouped.items()
        if cond == baseline_condition and items
    }
    for model_id in sorted({m for m, _ in grouped}):
        if model_id not in baseline_rates:
            raise ValueError(
                f"Missing baseline condition {baseline_condition!r} for student model {model_id!r} to compute ac_gain"
            )
    metrics: Metrics = {}
    csv_rows: list[dict[str, str | int | float]] = []
    for (model_id, cond), items in sorted(grouped.items()):
        n = len(items)
        ac_n = sum(1 for r in items if require_bool(r, "ac"))
        ac_rate = ac_n / n
        gain = ac_rate - baseline_rates[model_id]
        lo, hi = wilson(ac_n, n)
        mean_in = sum(require_int(r, "prompt_tokens") for r in items) / n
        mean_out = sum(_completion_tokens_of(r) for r in items) / n
        mean_sec = sum(require_float(r, "seconds") for r in items) / n
        trunc_n = sum(1 for r in items if require_str(r, "finish_reason") == "length")
        mkey, ckey = sanitize_metric_key(model_id), sanitize_metric_key(cond)
        metrics[f"ac.{mkey}.{ckey}"] = ac_rate
        metrics[f"ac_gain.{mkey}.{ckey}"] = gain
        metrics[f"wilson_low.{mkey}.{ckey}"] = lo
        metrics[f"wilson_high.{mkey}.{ckey}"] = hi
        csv_rows.append(
            {
                "student_model": model_id,
                "condition": cond,
                "n": n,
                "ac_count": ac_n,
                "ac_rate": ac_rate,
                "ac_gain": gain,
                "wilson_low": lo,
                "wilson_high": hi,
                "mean_input_tokens": mean_in,
                "mean_output_tokens": mean_out,
                "mean_seconds": mean_sec,
                "truncated_count": trunc_n,
                "truncated_rate": trunc_n / n,
            }
        )
    return metrics, csv_rows


def _hint_status_of(row: Mapping[str, object]) -> str:
    st = require_str(row, "hint_status", non_empty=True)
    if st not in {"ok", "insufficient_evidence", "invalid_output"}:
        raise ValueError(f"Invalid hint_status {st!r} in unit {row_unit_label(row)}")
    return st


def _compute_hint_section(
    hint_rows: Sequence[Json],
) -> tuple[Metrics, list[dict[str, str | int | float]]]:
    grouped: dict[tuple[str, int], list[Json]] = defaultdict(list)
    for row in hint_rows:
        grouped[(require_str(row, "model_id", non_empty=True), require_int(row, "level"))].append(row)
    metrics: Metrics = {}
    csv_rows: list[dict[str, str | int | float]] = []
    for (model_id, level), items in sorted(grouped.items()):
        n = len(items)
        statuses = [_hint_status_of(r) for r in items]
        ok_n = sum(1 for st in statuses if st == "ok")
        insuf_n = sum(1 for st in statuses if st == "insufficient_evidence")
        inv_n = sum(1 for st in statuses if st == "invalid_output")
        code_n = sum(1 for r in items if require_bool(r, "has_code_block"))
        trunc_n = sum(1 for r in items if require_str(r, "finish_reason") == "length")
        mean_out = sum(_completion_tokens_of(r) for r in items) / n
        mean_sec = sum(require_float(r, "seconds") for r in items) / n
        mkey = sanitize_metric_key(model_id)
        metrics[f"hint_coverage_ok.{mkey}.L{level}"] = ok_n / n
        metrics[f"hint_coverage_insufficient_evidence.{mkey}.L{level}"] = insuf_n / n
        metrics[f"hint_coverage_invalid_output.{mkey}.L{level}"] = inv_n / n
        metrics[f"hint_code_block_rate.{mkey}.L{level}"] = code_n / n
        csv_rows.append(
            {
                "hint_model": model_id,
                "level": f"L{level}",
                "n": n,
                "ok_count": ok_n,
                "insufficient_evidence_count": insuf_n,
                "invalid_output_count": inv_n,
                "ok_rate": ok_n / n,
                "code_block_rate": code_n / n,
                "truncated_count": trunc_n,
                "truncated_rate": trunc_n / n,
                "mean_output_tokens": mean_out,
                "mean_seconds": mean_sec,
            }
        )
    return metrics, csv_rows


def _compute_timing_section(
    all_rows: Sequence[Json],
    gpu_snapshots: Mapping[str, GpuSnapshot],
) -> tuple[Metrics, list[dict[str, str | int | float]]]:
    by_model: dict[str, list[Json]] = defaultdict(list)
    for row in all_rows:
        mid = require_str(row, "model_id", non_empty=True)
        if require_str(row, "finish_reason") == "skipped_uncertain":
            continue
        by_model[mid].append(row)
    metrics: Metrics = {}
    csv_rows: list[dict[str, str | int | float]] = []
    for mid in sorted(set(by_model) | set(gpu_snapshots)):
        items = by_model.get(mid, [])
        n = len(items)
        trunc_n = sum(1 for r in items if require_str(r, "finish_reason") == "length")
        tot_out = sum(_completion_tokens_of(r) for r in items)
        tot_sec = sum(require_float(r, "seconds") for r in items)
        trunc_rate = (trunc_n / n) if n else 0.0
        mean_out = (tot_out / n) if n else 0.0
        mean_sec = (tot_sec / n) if n else 0.0
        tps = (tot_out / tot_sec) if tot_sec > 0.0 else 0.0
        mkey = sanitize_metric_key(mid)
        metrics[f"max_tokens_truncated_rate.{mkey}"] = trunc_rate
        metrics[f"mean_tokens_per_second.{mkey}"] = tps
        metrics[f"mean_seconds_per_request.{mkey}"] = mean_sec
        snap = gpu_snapshots.get(mid)
        free_mib = snap.free_mib if snap is not None else 0.0
        gpu_shared = 1.0 if (snap is None or len(snap.compute_pids) > 0) else 0.0
        if snap is not None:
            metrics[f"gpu_free_at_start_mib.{mkey}"] = free_mib
            metrics[f"gpu_shared.{mkey}"] = gpu_shared
        csv_rows.append(
            {
                "model_id": mid,
                "requests": n,
                "truncated_count": trunc_n,
                "max_tokens_truncated_rate": trunc_rate,
                "mean_output_tokens": mean_out,
                "mean_seconds": mean_sec,
                "mean_tokens_per_second": tps,
                "gpu_free_at_start_mib": free_mib,
                "gpu_shared": int(gpu_shared),
            }
        )
    return metrics, csv_rows


def compute_m2_pilot_metrics(
    rows: Sequence[Json],
    *,
    baseline_condition: str | None = None,
    condition_registry: ConditionRegistry | None = None,
    gpu_snapshots: Mapping[str, GpuSnapshot] | None = None,
    verdict_mismatch_count: int = 0,
    storage: Storage | None = None,
    directory: Path | None = None,
) -> Metrics:
    """Compute scalar metrics and optional summary CSV artifacts across all pilot phases."""
    resolved_baseline = _resolve_baseline_condition(baseline_condition, condition_registry)
    phases = [require_str(r, "phase", non_empty=True) for r in rows]
    diag_rows = [r for r, p in zip(rows, phases, strict=True) if p == "diagnose"]
    hint_rows = [r for r, p in zip(rows, phases, strict=True) if p == "hint"]
    student_rows = [r for r, p in zip(rows, phases, strict=True) if p == "student"]
    if len(diag_rows) + len(hint_rows) + len(student_rows) != len(rows):
        bad = next((r for r, p in zip(rows, phases, strict=True) if p not in {"diagnose", "hint", "student"}), {})
        raise ValueError(f"Unknown phase {bad.get('phase')!r} in unit {row_unit_label(bad)}")
    metrics: Metrics = {
        "diagnose_n": float(len(diag_rows)),
        "hint_n": float(len(hint_rows)),
        "student_n": float(len(student_rows)),
        "verdict_mismatch_count": float(verdict_mismatch_count),
        "student_parse_fail_count": float(
            sum(1 for r in student_rows if not require_bool(r, "parse_ok"))
        ),
    }
    student_metrics, student_csv = _compute_student_section(student_rows, resolved_baseline)
    hint_metrics, hint_csv = _compute_hint_section(hint_rows)
    timing_metrics, timing_csv = _compute_timing_section(rows, gpu_snapshots or {})
    metrics.update(student_metrics)
    metrics.update(hint_metrics)
    metrics.update(timing_metrics)
    if storage is not None and directory is not None:
        art = directory / "artifact"
        if not storage.exists(art):
            storage.mkdir(art)
        _write_csv(storage, art / "m2_pilot_summary.csv", _STUDENT_CSV_FIELDS, student_csv)
        _write_csv(storage, art / "m2_pilot_hint_summary.csv", _HINT_CSV_FIELDS, hint_csv)
        _write_csv(storage, art / "m2_pilot_model_timing.csv", _TIMING_CSV_FIELDS, timing_csv)
    return metrics


class M2PilotQualityMetric:
    """Registered framework MetricStrategy computing MOD-M2-pilot scalar metrics."""

    name = "m2_pilot_quality"
    kind: MetricKind = "quality"

    def __init__(
        self,
        *,
        baseline_condition: str | None = None,
        condition_registry: ConditionRegistry | None = None,
    ) -> None:
        self.baseline_condition = baseline_condition
        self.condition_registry = condition_registry

    def compute(self, rows: Sequence[Json]) -> Metrics:
        return compute_m2_pilot_metrics(
            rows,
            baseline_condition=self.baseline_condition,
            condition_registry=self.condition_registry,
        )


def register_m2_pilot_metrics(
    registry: MetricRegistry,
    *,
    baseline_condition: str | None = None,
    condition_registry: ConditionRegistry | None = None,
) -> None:
    """Register MOD-M2-pilot metrics cleanly into the framework metric registry."""
    registry.register_strategy(
        M2PilotQualityMetric(
            baseline_condition=baseline_condition,
            condition_registry=condition_registry,
        )
    )
