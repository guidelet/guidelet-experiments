"""Metrics, coverage/code-block/truncation rates, and summary CSV exports for MOD-M2-pilot."""

import csv
import io
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from gx.framework.metrics import MetricKind, MetricRegistry
from gx.framework.stats import wilson
from gx.modules.m2_pilot.parsers import as_bool, as_float, as_int, as_str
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


def _completion_tokens_of(row: Mapping[str, object]) -> int:
    comp = as_int(row.get("completion_tokens", 0))
    return comp if comp > 0 else as_int(row.get("tokens", 0))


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
) -> tuple[Metrics, list[dict[str, str | int | float]]]:
    grouped: dict[tuple[str, str], list[Json]] = defaultdict(list)
    for row in student_rows:
        grouped[(as_str(row.get("model_id", "")), as_str(row.get("condition", "")))].append(row)
    baseline_rates: dict[str, float] = {}
    for (model_id, cond), items in grouped.items():
        if cond == "no_hint" and items:
            ac_n = sum(1 for r in items if as_bool(r.get("ac", False)))
            baseline_rates[model_id] = ac_n / len(items)
    metrics: Metrics = {}
    csv_rows: list[dict[str, str | int | float]] = []
    for (model_id, cond), items in sorted(grouped.items()):
        n = len(items)
        ac_n = sum(1 for r in items if as_bool(r.get("ac", False)))
        ac_rate = ac_n / n
        gain = 0.0 if cond == "no_hint" or model_id not in baseline_rates else ac_rate - baseline_rates[model_id]
        lo, hi = wilson(ac_n, n)
        mean_in = sum(as_int(r.get("prompt_tokens", 0)) for r in items) / n
        mean_out = sum(_completion_tokens_of(r) for r in items) / n
        mean_sec = sum(as_float(r.get("seconds", 0.0)) for r in items) / n
        trunc_n = sum(1 for r in items if as_str(r.get("finish_reason", "")) == "length")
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


def _compute_hint_section(
    hint_rows: Sequence[Json],
) -> tuple[Metrics, list[dict[str, str | int | float]]]:
    grouped: dict[tuple[str, int], list[Json]] = defaultdict(list)
    for row in hint_rows:
        grouped[(as_str(row.get("model_id", "")), as_int(row.get("level", 1)))].append(row)
    metrics: Metrics = {}
    csv_rows: list[dict[str, str | int | float]] = []
    for (model_id, level), items in sorted(grouped.items()):
        n = len(items)
        ok_n = sum(1 for r in items if as_str(r.get("hint_status", "")) == "ok")
        insuf_n = sum(1 for r in items if as_str(r.get("hint_status", "")) == "insufficient_evidence")
        inv_n = sum(1 for r in items if as_str(r.get("hint_status", "")) == "invalid_output")
        code_n = sum(1 for r in items if as_bool(r.get("has_code_block", False)))
        trunc_n = sum(1 for r in items if as_str(r.get("finish_reason", "")) == "length")
        mean_out = sum(_completion_tokens_of(r) for r in items) / n
        mean_sec = sum(as_float(r.get("seconds", 0.0)) for r in items) / n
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
        if as_str(row.get("finish_reason", "")) == "skipped_uncertain":
            continue
        mid = as_str(row.get("model_id", ""))
        if mid:
            by_model[mid].append(row)
    metrics: Metrics = {}
    csv_rows: list[dict[str, str | int | float]] = []
    for mid in sorted(set(by_model) | set(gpu_snapshots)):
        items = by_model.get(mid, [])
        n = len(items)
        trunc_n = sum(1 for r in items if as_str(r.get("finish_reason", "")) == "length")
        tot_out = sum(_completion_tokens_of(r) for r in items)
        tot_sec = sum(as_float(r.get("seconds", 0.0)) for r in items)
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
    gpu_snapshots: Mapping[str, GpuSnapshot] | None = None,
    verdict_mismatch_count: int = 0,
    storage: Storage | None = None,
    directory: Path | None = None,
) -> Metrics:
    """Compute scalar metrics and optional summary CSV artifacts across all pilot phases."""
    diag_rows = [r for r in rows if as_str(r.get("phase", "")) == "diagnose"]
    hint_rows = [r for r in rows if as_str(r.get("phase", "")) == "hint"]
    student_rows = [r for r in rows if as_str(r.get("phase", "")) == "student"]
    metrics: Metrics = {
        "diagnose_n": float(len(diag_rows)),
        "hint_n": float(len(hint_rows)),
        "student_n": float(len(student_rows)),
        "verdict_mismatch_count": float(verdict_mismatch_count),
        "student_parse_fail_count": float(
            sum(1 for r in student_rows if not as_bool(r.get("parse_ok", False)))
        ),
    }
    student_metrics, student_csv = _compute_student_section(student_rows)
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

    def compute(self, rows: Sequence[Json]) -> Metrics:
        return compute_m2_pilot_metrics(rows)


def register_m2_pilot_metrics(registry: MetricRegistry) -> None:
    """Register MOD-M2-pilot metrics cleanly into the framework metric registry."""
    registry.register_strategy(M2PilotQualityMetric())
