"""Module M1 (codegen) specific quality metrics and metric registration."""

from collections.abc import Sequence

from gx.framework.metrics import MetricKind, MetricRegistry
from gx.framework.stats import wilson
from gx.ports import Json, Metrics

__all__ = [
    "CodegenQualityMetric",
    "compute_codegen_metrics",
    "register_m1_metrics",
]


class CodegenQualityMetric:
    """Calculates codegen quality metrics including pass@1 and verdict distributions.

    Nguồn:
        - pass@1: Chen et al., 2021, "Evaluating Large Language Models Trained on Code" (arXiv:2107.03374).
          Lưu ý: Ở đây là pass@1 với 1 mẫu/đề (k = 1, n = 1) = tỉ lệ AC trên tổng số đề hợp lệ được judge hỗ trợ.
        - Khoảng tin cậy: Wilson score interval (Wilson, E. B., 1927, "Probable Inference, the Law
          of Succession, and Statistical Inference", Journal of the American Statistical Association).

    Cách tính:
        - Lọc các mẫu hợp lệ (loại JUDGE_UNSUPPORTED).
        - pass_at_1 = ac_count / n_eligible.
        - wilson_low, wilson_high = wilson(ac_count, n_eligible) ở mức tin cậy 95%.
        - Phân bổ tỷ lệ theo các phán quyết (AC, WA, CE, TLE, RE, PARSE_ERROR) và theo nhóm độ khó.
    """

    name = "codegen_quality"
    kind: MetricKind = "quality"

    def __init__(
        self,
        verdicts: tuple[str, ...] = ("AC", "WA", "CE", "TLE", "RE", "PARSE_ERROR"),
    ) -> None:
        self.verdicts = verdicts

    def compute(self, rows: Sequence[Json]) -> Metrics:
        eligible = [row for row in rows if row.get("verdict") != "JUDGE_UNSUPPORTED"]
        if not eligible:
            raise RuntimeError("No judge-supported M1 samples")
        metrics: Metrics = {
            "n": float(len(eligible)),
            "requested_n": float(len(rows)),
            "judge_unsupported_count": float(len(rows) - len(eligible)),
        }
        for verdict in self.verdicts:
            count = sum(r.get("verdict") == verdict for r in eligible)
            metrics[f"{verdict.lower()}_count"] = float(count)
            metrics[f"{verdict.lower()}_rate"] = count / len(eligible)
        metrics["pass_at_1"] = metrics["ac_rate"]
        lo, hi = wilson(int(metrics["ac_count"]), len(eligible))
        metrics.update(wilson_low=lo, wilson_high=hi)
        for group in ["low", "mid", "high"]:
            selected = [r for r in eligible if r.get("rating_group") == group]
            metrics[f"{group}_n"] = float(len(selected))
            metrics[f"{group}_ac"] = float(sum(r.get("verdict") == "AC" for r in selected))
        return metrics


def register_m1_metrics(registry: MetricRegistry) -> None:
    registry.register_strategy(CodegenQualityMetric())
    registry.register("pass_at_1", lambda _: CodegenQualityMetric())


def compute_codegen_metrics(
    rows: Sequence[Json],
    registry: MetricRegistry,
    *,
    gpu_shared: bool = True,
    gpu_free_at_start_mib: float = 0.0,
) -> Metrics:
    quality = registry.create("codegen_quality").compute(rows)
    peak_vram = registry.create("peak_vram_mib").compute(rows)
    out_tokens = registry.create("mean_output_tokens").compute(rows)
    seconds = registry.create("mean_seconds").compute(rows)
    metrics: Metrics = {
        "n": quality["n"],
        "gpu_shared": float(gpu_shared),
        "gpu_free_at_start_mib": gpu_free_at_start_mib,
        "requested_n": quality["requested_n"],
        "judge_unsupported_count": quality["judge_unsupported_count"],
        "peak_vram_mib": peak_vram["peak_vram_mib"],
    }
    for key, val in quality.items():
        if key not in metrics:
            metrics[key] = val
    metrics.update(out_tokens)
    metrics.update(seconds)
    return metrics

