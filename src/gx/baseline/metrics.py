"""Baseline hint quality metrics and metric registration."""

from collections.abc import Sequence

from gx.framework.metrics import MetricKind, MetricRegistry
from gx.ports import Json, Metrics

__all__ = [
    "HintQualityMetric",
    "compute_hint_metrics",
    "register_baseline_metrics",
]


class HintQualityMetric:
    """Calculates hint quality metrics across hint evaluation outputs.

    Nguồn:
        - Chưa có nguồn công bố, chờ chốt metric M2 (Decision-log B5, B8).
        - Đây là metric tự định nghĩa nội bộ phục vụ giai đoạn baseline, kiểm tra định dạng
          cấu trúc gợi ý 4 mức và không rò rỉ mã nguồn lời giải.

    Cách tính:
        - leaks_code_rate: tỉ lệ phản hồi rò rỉ mã nguồn lời giải.
        - vietnamese_rate: tỉ lệ phản hồi đạt chuẩn ngôn ngữ tiếng Việt (qua detector).
        - four_levels_rate: tỉ lệ phản hồi tuân thủ đủ 4 mức cấu trúc theo thứ tự.
        - mean_length_chars / mean_length_words: độ dài trung bình ký tự và từ.
    """

    name = "hint_quality"
    kind: MetricKind = "quality"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("hint_quality requires at least one row")
        metrics: Metrics = {"n": float(len(rows))}
        for key in ["leaks_code", "vietnamese", "four_levels"]:
            metrics[f"{key}_count"] = sum(float(r[key]) for r in rows)
            metrics[f"{key}_rate"] = metrics[f"{key}_count"] / len(rows)
        for key in ["length_chars", "length_words"]:
            metrics[f"mean_{key}"] = sum(float(r[key]) for r in rows) / len(rows)
        return metrics


def register_baseline_metrics(registry: MetricRegistry) -> None:
    registry.register_strategy(HintQualityMetric())


def compute_hint_metrics(
    rows: Sequence[Json],
    registry: MetricRegistry,
    *,
    gpu_shared: bool = True,
    gpu_free_at_start_mib: float = 0.0,
) -> Metrics:
    quality = registry.create("hint_quality").compute(rows)
    peak_vram = registry.create("peak_vram_mib").compute(rows)
    seconds = registry.create("mean_seconds").compute(rows)
    tokens = registry.create("mean_tokens").compute(rows)
    metrics: Metrics = {
        "n": quality["n"],
        "gpu_shared": float(gpu_shared),
        "gpu_free_at_start_mib": gpu_free_at_start_mib,
        "peak_vram_mib": peak_vram["peak_vram_mib"],
    }
    for key, val in quality.items():
        if key != "n":
            metrics[key] = val
    metrics.update(seconds)
    metrics.update(tokens)
    return metrics

