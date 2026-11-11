"""Metric Strategy protocol, MetricRegistry, and shared performance metric strategies."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import Field

from gx.baseline.scoring import wilson
from gx.ports import Json, Metrics
from gx.registry import Registry
from gx.validation import StrictModel

__all__ = [
    "CodegenQualityMetric",
    "HintQualityMetric",
    "MeanOutputTokensMetric",
    "MeanSecondsMetric",
    "MeanTokensMetric",
    "MetricFactory",
    "MetricKind",
    "MetricRegistry",
    "MetricSpec",
    "MetricStrategy",
    "PeakVramMetric",
    "compute_codegen_metrics",
    "compute_hint_metrics",
    "default_metric_registry",
    "load_metric_specs",
]

MetricKind = Literal["quality", "performance"]


class MetricSpec(StrictModel):
    name: str = Field(min_length=1)
    parameters: dict[str, int | float | str | bool] = Field(default_factory=dict)


class MetricListConfig(StrictModel):
    metrics: list[MetricSpec] = Field(default_factory=list)


class MetricStrategy(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> MetricKind: ...
    def compute(self, rows: Sequence[Json]) -> Metrics: ...


MetricFactory = Callable[[MetricSpec], MetricStrategy]


class MetricRegistry(Registry[MetricFactory]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate metric: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown metric: {name}"),
        )

    def register_strategy(self, strategy: MetricStrategy) -> None:
        self.register(strategy.name, lambda _: strategy)

    def create(self, spec: MetricSpec | str) -> MetricStrategy:
        parsed = MetricSpec(name=spec) if isinstance(spec, str) else spec
        return self.get(parsed.name)(parsed)

    def compute_all(self, specs: Sequence[MetricSpec | str], rows: Sequence[Json]) -> Metrics:
        combined: Metrics = {}
        for item in specs:
            strategy = self.create(item)
            combined.update(strategy.compute(rows))
        return combined

    def performance_keys(self, sample_rows: Sequence[Json] | None = None) -> set[str]:
        probe: list[Json] = (
            list(sample_rows)
            if sample_rows is not None
            else [
                {
                    "verdict": "AC",
                    "rating_group": "low",
                    "tokens": 1,
                    "seconds": 1.0,
                    "peak_vram_mib": 1.0,
                    "leaks_code": 0.0,
                    "vietnamese": 1.0,
                    "four_levels": 1.0,
                    "length_chars": 10.0,
                    "length_words": 2.0,
                }
            ]
        )
        keys: set[str] = set()
        for name in self.names():
            strategy = self.create(name)
            if strategy.kind == "performance":
                keys.add(strategy.name)
                keys.update(strategy.compute(probe).keys())
        return keys

    def kind_lookup(self) -> dict[str, MetricKind]:
        perf = self.performance_keys()
        lookup: dict[str, MetricKind] = {}
        for name in self.names():
            strategy = self.create(name)
            lookup[strategy.name] = strategy.kind
        for key in perf:
            lookup[key] = "performance"
        return lookup


class MeanSecondsMetric:
    name = "mean_seconds"
    kind: MetricKind = "performance"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("mean_seconds requires at least one row")
        return {"mean_seconds": sum(float(r["seconds"]) for r in rows) / len(rows)}


class MeanOutputTokensMetric:
    name = "mean_output_tokens"
    kind: MetricKind = "performance"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("mean_output_tokens requires at least one row")
        return {"mean_output_tokens": sum(int(r["tokens"]) for r in rows) / len(rows)}


class MeanTokensMetric:
    name = "mean_tokens"
    kind: MetricKind = "performance"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("mean_tokens requires at least one row")
        return {"mean_tokens": sum(float(r["tokens"]) for r in rows) / len(rows)}


class PeakVramMetric:
    name = "peak_vram_mib"
    kind: MetricKind = "performance"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("peak_vram_mib requires at least one row")
        return {"peak_vram_mib": max(float(r["peak_vram_mib"]) for r in rows)}


class CodegenQualityMetric:
    name = "codegen_quality"
    kind: MetricKind = "quality"

    def __init__(self, verdicts: tuple[str, ...] = ("AC", "WA", "CE", "TLE", "RE", "PARSE_ERROR")) -> None:
        self.verdicts = verdicts

    def compute(self, rows: Sequence[Json]) -> Metrics:
        eligible = [row for row in rows if row["verdict"] != "JUDGE_UNSUPPORTED"]
        if not eligible:
            raise RuntimeError("No judge-supported M1 samples")
        metrics: Metrics = {
            "n": float(len(eligible)),
            "requested_n": float(len(rows)),
            "judge_unsupported_count": float(len(rows) - len(eligible)),
        }
        for verdict in self.verdicts:
            count = sum(r["verdict"] == verdict for r in eligible)
            metrics[f"{verdict.lower()}_count"] = float(count)
            metrics[f"{verdict.lower()}_rate"] = count / len(eligible)
        metrics["pass_at_1"] = metrics["ac_rate"]
        lo, hi = wilson(int(metrics["ac_count"]), len(eligible))
        metrics.update(wilson_low=lo, wilson_high=hi)
        for group in ["low", "mid", "high"]:
            selected = [r for r in eligible if r["rating_group"] == group]
            metrics[f"{group}_n"] = float(len(selected))
            metrics[f"{group}_ac"] = float(sum(r["verdict"] == "AC" for r in selected))
        return metrics


class HintQualityMetric:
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


def default_metric_registry() -> MetricRegistry:
    registry = MetricRegistry()
    registry.register_strategy(MeanSecondsMetric())
    registry.register_strategy(MeanOutputTokensMetric())
    registry.register_strategy(MeanTokensMetric())
    registry.register_strategy(PeakVramMetric())
    registry.register("latency", lambda _: MeanSecondsMetric())
    registry.register("tokens", lambda _: MeanOutputTokensMetric())
    registry.register("peak_vram", lambda _: PeakVramMetric())
    registry.register_strategy(CodegenQualityMetric())
    registry.register("pass_at_1", lambda _: CodegenQualityMetric())
    registry.register_strategy(HintQualityMetric())
    return registry


def load_metric_specs(path: str | Path) -> list[MetricSpec]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [MetricSpec(name=item) if isinstance(item, str) else MetricSpec.model_validate(item) for item in raw]
    return MetricListConfig.model_validate(raw or {}).metrics


def compute_codegen_metrics(
    rows: Sequence[Json],
    *,
    gpu_shared: bool = True,
    gpu_free_at_start_mib: float = 0.0,
    registry: MetricRegistry | None = None,
) -> Metrics:
    reg = registry or default_metric_registry()
    quality = reg.create("codegen_quality").compute(rows)
    peak_vram = reg.create("peak_vram_mib").compute(rows)
    out_tokens = reg.create("mean_output_tokens").compute(rows)
    seconds = reg.create("mean_seconds").compute(rows)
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


def compute_hint_metrics(
    rows: Sequence[Json],
    *,
    gpu_shared: bool = True,
    gpu_free_at_start_mib: float = 0.0,
    registry: MetricRegistry | None = None,
) -> Metrics:
    reg = registry or default_metric_registry()
    quality = reg.create("hint_quality").compute(rows)
    peak_vram = reg.create("peak_vram_mib").compute(rows)
    seconds = reg.create("mean_seconds").compute(rows)
    tokens = reg.create("mean_tokens").compute(rows)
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
