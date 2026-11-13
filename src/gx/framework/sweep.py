"""Deterministic parameter sweep expansion and sequential resumable sweep execution."""

import itertools
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import Field, field_validator

from gx.blackout import JsonStateStore
from gx.data import canonical_hash
from gx.framework.models import ModelRegistry
from gx.framework.runner import ModuleRunner, ModuleRunSpec, ParamValue, RunKind
from gx.gpu import GpuBudget
from gx.ports import Json, Metrics, ResumableState
from gx.validation import StrictModel

__all__ = [
    "SweepConfig",
    "SweepEntry",
    "SweepResult",
    "expand_sweep",
    "load_sweep_config",
    "run_sweep",
]

ParamScalar = int | float | str | bool | None


class SweepConfig(StrictModel):
    module: str = Field(min_length=1)
    name_prefix: str = Field(pattern=r"^[a-z][a-z0-9-]{0,26}$")
    run_kind: RunKind = "exploratory"
    host: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    benchmark: str = Field(min_length=1)
    dataset_repo: str | None = None
    dataset_revision: str | None = None
    dataset_path: str | None = None
    seed: int = Field(default=42, ge=0)
    max_problems: int | None = Field(default=None, ge=1)
    checkpoint_every: int = Field(default=1, ge=1)
    publish_catalog: bool = True
    models: list[str] = Field(min_length=1)
    grid: dict[str, list[ParamScalar]] = Field(default_factory=dict)
    generation: dict[str, ParamScalar] = Field(default_factory=dict)
    gpu: GpuBudget | None = None
    metrics: list[str] = Field(default_factory=list)
    enabled_modules: list[str] = Field(default_factory=list)

    @field_validator("host")
    @classmethod
    def validate_host(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("host must not be empty or whitespace")
        return value.strip()


@dataclass(frozen=True)
class SweepEntry:
    sweep_run_id: str
    spec: ModuleRunSpec
    grid_params: dict[str, ParamScalar]


@dataclass(frozen=True)
class SweepResult:
    sweep_run_id: str
    run_id: str
    directory: Path
    metrics: Metrics
    skipped_resume: bool


def load_sweep_config(path: str | Path) -> SweepConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SweepConfig.model_validate(raw)


def _expand_grid(grid: dict[str, list[ParamScalar]]) -> list[dict[str, ParamScalar]]:
    if not grid:
        return [{}]
    keys = sorted(grid.keys())
    for key in keys:
        if not grid[key]:
            raise ValueError(f"Sweep grid parameter '{key}' must be a non-empty list")
    value_lists = [grid[k] for k in keys]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*value_lists)]


def expand_sweep(config: SweepConfig, model_registry: ModelRegistry) -> list[SweepEntry]:
    combos = _expand_grid(config.grid)
    entries: list[SweepEntry] = []
    for model_id in config.models:
        model_entry = model_registry.get(model_id)
        for params in combos:
            gen_params: dict[str, ParamScalar] = dict(config.generation)
            extra_params: dict[str, ParamValue] = {}
            for k, v in sorted(params.items()):
                if k in {"temperature", "top_p", "max_tokens", "seed"}:
                    gen_params[k] = v
                else:
                    extra_params[k] = v
            content_payload: Json = {
                "module": config.module,
                "run_kind": config.run_kind,
                "model_id": model_entry.model_id,
                "revision": model_entry.revision,
                "serving_mode": model_entry.serving_mode,
                "quantization": model_entry.quantization,
                "prompt_version": config.prompt_version,
                "benchmark": config.benchmark,
                "dataset_repo": config.dataset_repo,
                "dataset_revision": config.dataset_revision,
                "dataset_path": config.dataset_path,
                "seed": config.seed,
                "max_problems": config.max_problems,
                "generation": gen_params,
                "parameters": extra_params,
                "metrics": sorted(config.metrics),
            }
            sweep_id = canonical_hash(content_payload)[:12]
            spec = ModuleRunSpec(
                module=config.module,
                name=f"{config.name_prefix}-{sweep_id}",
                run_kind=config.run_kind,
                host=config.host,
                gpu=config.gpu,
                model_id=model_entry.model_id,
                revision=model_entry.revision,
                serving_mode=model_entry.serving_mode,
                quantization=model_entry.quantization,
                prompt_version=config.prompt_version,
                benchmark=config.benchmark,
                dataset_repo=config.dataset_repo,
                dataset_revision=config.dataset_revision,
                dataset_path=config.dataset_path,
                seed=config.seed,
                max_problems=config.max_problems,
                checkpoint_every=config.checkpoint_every,
                generation=gen_params,
                parameters=extra_params,
                metrics=list(config.metrics),
                enabled_modules=list(config.enabled_modules),
                publish_catalog=config.publish_catalog,
            )
            entries.append(SweepEntry(sweep_run_id=sweep_id, spec=spec, grid_params=params))
    return entries


def run_sweep(
    config: SweepConfig,
    model_registry: ModelRegistry,
    runner: ModuleRunner,
    *,
    state_store: ResumableState | None = None,
    sweep_dir: Path | None = None,
) -> list[SweepResult]:
    entries = expand_sweep(config, model_registry)
    root_dir = sweep_dir or (runner.services.runs / config.module / f"sweep_{config.name_prefix}")
    resumable = state_store or JsonStateStore(root_dir / "sweep_state.json")
    saved = resumable.load_state()
    completed_by_id: dict[str, Json] = {
        str(r["unit_id"]): dict(r)
        for r in saved.get("results", [])
        if r.get("status") == "FINISHED" and "unit_id" in r
    }
    results: list[SweepResult] = []
    for entry in entries:
        uid = entry.sweep_run_id
        if resumable.is_unit_completed(uid) and uid in completed_by_id:
            prev = completed_by_id[uid]
            prev_metrics: Metrics = {
                str(k): float(v) for k, v in dict(prev.get("metrics", {})).items()
            }
            results.append(
                SweepResult(
                    sweep_run_id=uid,
                    run_id=str(prev["run_id"]),
                    directory=Path(str(prev["directory"])),
                    metrics=prev_metrics,
                    skipped_resume=True,
                )
            )
            continue
        run_dir = root_dir / entry.spec.name
        directory, metrics, run_id = runner.run(entry.spec, run_dir=run_dir)
        resumable.mark_unit_completed(
            uid,
            {
                "sweep_run_id": uid,
                "run_id": run_id,
                "directory": str(directory),
                "metrics": metrics,
            },
        )
        results.append(
            SweepResult(
                sweep_run_id=uid,
                run_id=run_id,
                directory=directory,
                metrics=metrics,
                skipped_resume=False,
            )
        )
    return results

