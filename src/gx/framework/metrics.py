"""Metric Strategy protocol, MetricRegistry, and shared performance metric strategies."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import Field

from gx.ports import Json, Metrics
from gx.registry import Registry
from gx.validation import StrictModel

__all__ = [
    "MeanOutputTokensMetric",
    "MeanSecondsMetric",
    "MeanTokensMetric",
    "MetricFactory",
    "MetricKind",
    "MetricRegistry",
    "MetricSpec",
    "MetricStrategy",
    "PeakVramMetric",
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
    """Thống kê mô tả: Thời gian phản hồi trung bình mỗi đề (giây).

    Lưu ý: Đây là thống kê mô tả đo lường hiệu năng/tài nguyên, không phải metric chất lượng.
    Cách tính: sum(seconds) / len(rows).
    """

    name = "mean_seconds"
    kind: MetricKind = "performance"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("mean_seconds requires at least one row")
        return {"mean_seconds": sum(float(r["seconds"]) for r in rows) / len(rows)}


class MeanOutputTokensMetric:
    """Thống kê mô tả: Số lượng token sinh ra trung bình mỗi đề (dạng số nguyên).

    Lưu ý: Đây là thống kê mô tả đo lường hiệu năng/tài nguyên, không phải metric chất lượng.
    Cách tính: sum(int(tokens)) / len(rows).
    """

    name = "mean_output_tokens"
    kind: MetricKind = "performance"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("mean_output_tokens requires at least one row")
        return {"mean_output_tokens": sum(int(r["tokens"]) for r in rows) / len(rows)}


class MeanTokensMetric:
    """Thống kê mô tả: Số lượng token trung bình mỗi đề (dạng số thực).

    Lưu ý: Đây là thống kê mô tả đo lường hiệu năng/tài nguyên, không phải metric chất lượng.
    Cách tính: sum(float(tokens)) / len(rows).
    """

    name = "mean_tokens"
    kind: MetricKind = "performance"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("mean_tokens requires at least one row")
        return {"mean_tokens": sum(float(r["tokens"]) for r in rows) / len(rows)}


class PeakVramMetric:
    """Thống kê mô tả: Đỉnh VRAM lớn nhất (MiB) quan sát được qua các đề.

    Lưu ý: Đây là thống kê mô tả đo lường hiệu năng/tài nguyên, không phải metric chất lượng.
    Cách tính: max(float(peak_vram_mib)).
    """

    name = "peak_vram_mib"
    kind: MetricKind = "performance"

    def compute(self, rows: Sequence[Json]) -> Metrics:
        if not rows:
            raise ValueError("peak_vram_mib requires at least one row")
        return {"peak_vram_mib": max(float(r["peak_vram_mib"]) for r in rows)}


def default_metric_registry() -> MetricRegistry:
    registry = MetricRegistry()
    registry.register_strategy(MeanSecondsMetric())
    registry.register_strategy(MeanOutputTokensMetric())
    registry.register_strategy(MeanTokensMetric())
    registry.register_strategy(PeakVramMetric())
    registry.register("latency", lambda _: MeanSecondsMetric())
    registry.register("tokens", lambda _: MeanOutputTokensMetric())
    registry.register("peak_vram", lambda _: PeakVramMetric())
    return registry


def load_metric_specs(path: str | Path) -> list[MetricSpec]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [
            MetricSpec(name=item) if isinstance(item, str) else MetricSpec.model_validate(item)
            for item in raw
        ]
    return MetricListConfig.model_validate(raw or {}).metrics
