"""Module specification, registry, required run tag enforcement, and resumable work-unit runner."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Self

import yaml
from pydantic import Field, model_validator

from gx.blackout import BlackoutGuard, JsonStateStore
from gx.catalog import RunCatalog
from gx.config import BlackoutOverride, TrackingConfig
from gx.framework.models import ModelRegistry
from gx.gpu import GpuBudget
from gx.ports import Json, Metrics, ModelServer, ResumableState, Tracking
from gx.registry import Registry
from gx.run import Services
from gx.validation import SHA, StrictModel

RunKind = Literal["smoke", "exploratory", "baseline", "finetune"]
REQUIRED_RUN_TAG_KEYS: tuple[str, ...] = (
    "model_id",
    "revision",
    "serving_mode",
    "prompt_version",
    "module",
    "run_kind",
)
REQUIRED_SERVING_KEYS: tuple[str, ...] = (
    "gpu_memory_utilization",
    "max_num_seqs",
    "max_model_len",
    "sampler_backend",
)


class RequiredRunTags(StrictModel):
    model_id: str = Field(min_length=1)
    revision: str
    serving_mode: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    module: str = Field(min_length=1)
    run_kind: RunKind
    dtype: str | None = None

    @model_validator(mode="after")
    def valid_revision_sha(self) -> "RequiredRunTags":
        if not SHA.fullmatch(self.revision):
            raise ValueError(
                f"Required tag 'revision' must be a 40-character lowercase hex SHA, got: {self.revision!r}"
            )
        return self

    def as_tags(self) -> dict[str, str]:
        tags = {
            "model_id": self.model_id,
            "revision": self.revision,
            "serving_mode": self.serving_mode,
            "prompt_version": self.prompt_version,
            "module": self.module,
            "run_kind": self.run_kind,
        }
        if self.dtype:
            tags["dtype"] = self.dtype
        return tags


def validate_required_tags(values: Json | dict[str, str | None]) -> RequiredRunTags:
    missing = [
        key
        for key in REQUIRED_RUN_TAG_KEYS
        if key not in values or values[key] is None or str(values[key]).strip() == ""
    ]
    if missing:
        raise ValueError(f"Missing required run tags/params before execution: {', '.join(missing)}")
    payload = {key: values[key] for key in REQUIRED_RUN_TAG_KEYS}
    if "dtype" in values and values["dtype"] is not None:
        payload["dtype"] = values["dtype"]
    return RequiredRunTags.model_validate(payload)


class ModuleRunSpec(StrictModel):
    module: str = Field(min_length=1)
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    run_kind: RunKind
    host: str = Field(default="")
    gpu: GpuBudget | None = None
    model_id: str = Field(default="")
    revision: str | None = None
    serving_mode: str | None = None
    quantization: str | None = None
    dtype: str | None = None
    serving: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    storage_root: str | None = None
    prompt_version: str = Field(min_length=1)
    benchmark: str = Field(min_length=1)
    dataset_repo: str | None = None
    dataset_revision: str | None = None
    dataset_path: str | None = None
    seed: int = Field(default=42, ge=0)
    max_problems: int | None = Field(default=None, ge=1)
    checkpoint_every: int = Field(default=1, ge=1)
    generation: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    parameters: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    metrics: list[str] = Field(default_factory=list)
    enabled_modules: list[str] = Field(default_factory=list)
    publish_catalog: bool = True
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    blackout_override: BlackoutOverride | None = None

    @model_validator(mode="after")
    def validate_blackout_override(self) -> Self:
        if self.blackout_override is not None and self.run_kind != "smoke":
            raise ValueError("blackout_override is only permitted when run_kind == 'smoke'")
        return self

    def required_tags(
        self,
        *,
        resolved_revision: str | None = None,
        resolved_serving_mode: str | None = None,
        resolved_model_id: str | None = None,
        resolved_dtype: str | None = None,
    ) -> RequiredRunTags:
        rev = resolved_revision if resolved_revision is not None else (self.revision or "")
        mode = (
            resolved_serving_mode
            if resolved_serving_mode is not None
            else (self.serving_mode or "")
        )
        mid = (
            resolved_model_id
            if resolved_model_id is not None
            else (self.model_id or "")
        )
        dt = (
            resolved_dtype
            if resolved_dtype is not None
            else self.dtype
        )
        values: dict[str, str | None] = {
            "model_id": mid,
            "revision": rev,
            "serving_mode": mode,
            "prompt_version": self.prompt_version,
            "module": self.module,
            "run_kind": self.run_kind,
            "dtype": dt,
        }
        return validate_required_tags(values)


def load_module_run_spec(
    path: str | Path,
    modules: "ModuleRegistry | None" = None,
) -> ModuleRunSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Config YAML must be a mapping")
    if "host" not in raw or not raw["host"] or not str(raw["host"]).strip():
        raise ValueError(f"Missing required 'host' in module config: {path}")
    module_name = str(raw.get("module", ""))
    requires_model = (
        modules.get(module_name).requires_model
        if modules is not None and module_name in modules
        else module_name != "smoke"
    )
    if requires_model:
        if "gpu" not in raw or raw["gpu"] is None:
            raise ValueError(
                f"Missing required 'gpu' budget in module config for {module_name!r}: {path}"
            )
        if "serving" in raw and raw["serving"] is not None:
            serving_dict = raw["serving"]
            if not isinstance(serving_dict, dict):
                raise TypeError(f"Config 'serving' must be a mapping: {path}")
            for key in REQUIRED_SERVING_KEYS:
                if (
                    key not in serving_dict
                    or serving_dict[key] is None
                    or str(serving_dict[key]).strip() == ""
                ):
                    raise ValueError(f"Missing required serving key {key!r} in config: {path}")
    return ModuleRunSpec.model_validate(raw)


class ModuleExecutor(Protocol):
    def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]: ...
    def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json: ...
    def compute_metrics(
        self, rows: Sequence[Json], spec: ModuleRunSpec, directory: Path, tracker: Tracking
    ) -> Metrics: ...


ModuleExecutorFactory = Callable[[ModuleRunSpec, Services], ModuleExecutor]


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    owner: str
    benchmarks: tuple[str, ...]
    metrics: tuple[str, ...]
    primary_metric: str
    executor_factory: ModuleExecutorFactory
    requires_model: bool = True


class ModuleRegistry(Registry[ModuleSpec]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate module: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown module: {name}"),
        )

    def register_spec(self, spec: ModuleSpec) -> None:
        if not spec.name or not spec.owner:
            raise ValueError("ModuleSpec requires non-empty name and owner")
        self.register(spec.name, spec)


def _record_run_tags_and_lineage(
    services: Services,
    tracker: Tracking,
    tags: RequiredRunTags,
    spec: ModuleRunSpec,
    directory: Path,
) -> Json:
    state = services.runtime.git_state(services.root)
    machine = services.runtime.machine_info(services.root)
    config_dump = spec.model_dump()
    tag_map = tags.as_tags()
    config_dump.update(tag_map)
    meta: Json = {
        **state,
        "created_at": services.clock.now().isoformat(),
        "config": config_dump,
        "machine": machine,
        "dataset": {
            "benchmark": spec.benchmark,
            "repo": spec.dataset_repo,
            "revision": spec.dataset_revision,
            "path": spec.dataset_path,
        },
        "model": {
            "repo": tags.model_id,
            "model_id": tags.model_id,
            "revision": tags.revision,
            "serving_mode": tags.serving_mode,
            "quantization": spec.quantization,
            "dtype": tags.dtype,
        },
        "mlflow_run_id": tracker.run_id,
        **tag_map,
    }
    services.storage.write_json(directory / "run_meta.json", meta)
    tracker.lineage(meta, directory)
    for key, value in tag_map.items():
        services.store.tag(tracker.run_id, key, value)
    services.store.params(tracker.run_id, tag_map)
    return meta


def _execute_units_with_resume(
    executor: ModuleExecutor,
    spec: ModuleRunSpec,
    directory: Path,
    state_store: ResumableState,
    guard: BlackoutGuard | None,
    release_cb: Callable[[], None],
    reload_cb: Callable[[], None],
) -> list[Json]:
    units = list(executor.load_units(spec, directory))
    saved = state_store.load_state()
    rows_by_id: dict[str, Json] = {
        str(r["unit_id"]): dict(r["row"])
        for r in saved.get("results", [])
        if r.get("status") == "FINISHED" and "row" in r
    }
    rows: list[Json] = []
    for idx, unit in enumerate(units):
        unit_id = str(unit.get("id", f"unit-{idx:04d}"))
        if state_store.is_unit_completed(unit_id) and unit_id in rows_by_id:
            rows.append(rows_by_id[unit_id])
            continue
        if guard is not None and idx % spec.checkpoint_every == 0:
            guard.checkpoint(
                lambda: state_store.save_state(state_store.load_state()),
                release_cb,
                reload_cb,
            )
        row = executor.run_unit(unit, spec, directory)
        state_store.mark_unit_completed(unit_id, {"id": unit_id, "row": row})
        rows.append(row)
    return rows


class ModuleRunner:
    def __init__(
        self,
        services: Services,
        modules: ModuleRegistry,
        *,
        models: ModelRegistry | None = None,
        guard: BlackoutGuard | None = None,
        release_callback: Callable[[], None] | None = None,
        reload_callback: Callable[[], None] | None = None,
        server: ModelServer | None = None,
    ) -> None:
        self.services = services
        self.modules = modules
        self.models = models
        self.guard = guard
        self.release_callback = release_callback or (lambda: None)
        self.reload_callback = reload_callback or (lambda: None)
        self.server = server

    def _resolve_model_tags(
        self,
        spec: ModuleRunSpec,
        resolved_revision: str | None,
        resolved_serving_mode: str | None,
        resolved_dtype: str | None = None,
    ) -> tuple[str, str, str | None]:
        module_spec = self.modules.get(spec.module)
        if not module_spec.requires_model:
            if resolved_revision is not None:
                rev = resolved_revision
            elif spec.revision:
                rev = spec.revision
            else:
                raise ValueError(
                    f"Module {spec.module!r} requires 'revision' to be explicitly declared in config"
                )

            if resolved_serving_mode is not None:
                mode = resolved_serving_mode
            elif spec.serving_mode:
                mode = spec.serving_mode
            else:
                raise ValueError(
                    f"Module {spec.module!r} requires 'serving_mode' to be explicitly declared in config"
                )
            return rev, mode, resolved_dtype or spec.dtype
        if self.models is not None:
            if not spec.model_id or spec.model_id not in self.models:
                raise ValueError(f"Model {spec.model_id!r} chưa đăng ký trong models.yaml")
            model_entry = self.models.get(spec.model_id)
            if resolved_revision is None:
                resolved_revision = model_entry.revision
            if resolved_serving_mode is None:
                resolved_serving_mode = model_entry.serving_mode
            if resolved_dtype is None:
                resolved_dtype = model_entry.dtype
        elif not spec.model_id:
            raise ValueError(f"Model {spec.model_id!r} chưa đăng ký trong models.yaml")
        return (
            resolved_revision if resolved_revision is not None else "",
            resolved_serving_mode if resolved_serving_mode is not None else "",
            resolved_dtype if resolved_dtype is not None else spec.dtype,
        )

    def _run_execution_steps(
        self,
        module_spec: ModuleSpec,
        spec: ModuleRunSpec,
        directory: Path,
        tracker: Tracking,
        resumable: ResumableState,
    ) -> Metrics:
        executor = module_spec.executor_factory(spec, self.services)

        def _on_release() -> None:
            if self.server is not None:
                self.server.stop()
            self.release_callback()

        def _on_reload() -> None:
            self.reload_callback()
            if self.server is not None:
                self.server.start()

        rows = _execute_units_with_resume(
            executor,
            spec,
            directory,
            resumable,
            self.guard,
            _on_release,
            _on_reload,
        )
        self.services.storage.write_json(directory / "rows.json", {"rows": rows})
        tracker.artifact(directory / "rows.json")
        metrics = executor.compute_metrics(rows, spec, directory, tracker)
        tracker.metrics(metrics)
        self.services.storage.write_json(directory / "metrics.json", metrics)
        tracker.artifact(directory / "metrics.json")
        return metrics

    def _bind_guard_tracking(self, tracker_run_id: str) -> None:
        if self.guard is not None:
            if self.guard.tracking is None:
                self.guard.tracking = self.services.store
            if self.guard.run_id is None:
                self.guard.run_id = tracker_run_id

    def _prepare_tags(
        self,
        module_spec: ModuleSpec,
        spec: ModuleRunSpec,
        resolved_revision: str | None,
        resolved_serving_mode: str | None,
        resolved_dtype: str | None = None,
    ) -> RequiredRunTags:
        rev, mode, dtype = self._resolve_model_tags(
            spec, resolved_revision, resolved_serving_mode, resolved_dtype
        )
        mid = spec.model_id
        if not mid:
            raise ValueError(
                f"Module {spec.module!r} requires 'model_id' to be explicitly declared in config"
            )
        return spec.required_tags(
            resolved_revision=rev,
            resolved_serving_mode=mode,
            resolved_model_id=mid,
            resolved_dtype=dtype,
        )

    def run(
        self,
        spec: ModuleRunSpec,
        *,
        run_dir: Path | None = None,
        mlflow_run_id: str | None = None,
        state_store: ResumableState | None = None,
        resolved_revision: str | None = None,
        resolved_serving_mode: str | None = None,
        allow_dirty: bool = False,
    ) -> tuple[Path, Metrics, str]:
        state = self.services.runtime.git_state(self.services.root)
        if state["dirty"] and not allow_dirty:
            raise RuntimeError("Working tree is dirty; use --allow-dirty to record dirty=true")
        module_spec = self.modules.get(spec.module)
        if spec.benchmark not in module_spec.benchmarks:
            raise ValueError(
                f"Benchmark {spec.benchmark!r} is not registered for module {spec.module!r}"
            )
        tags = self._prepare_tags(module_spec, spec, resolved_revision, resolved_serving_mode)
        tracker = self.services.tracking(spec.module, mlflow_run_id)
        self._bind_guard_tracking(tracker.run_id)
        directory = (
            run_dir
            if run_dir is not None
            else self.services.runs / spec.module / f"{self.services.clock.now():%Y%m%d}_{spec.name}_{tracker.run_id[:8]}"
        )
        self.services.storage.mkdir(directory)
        meta = _record_run_tags_and_lineage(self.services, tracker, tags, spec, directory)
        resumable = (
            state_store
            if state_store is not None
            else JsonStateStore(directory / "resume_state.json")
        )
        failed = False
        metrics: Metrics = {}
        if self.server is not None:
            self.server.start()
        try:
            metrics = self._run_execution_steps(module_spec, spec, directory, tracker, resumable)
        except (OSError, RuntimeError, ValueError, KeyError, LookupError) as error:
            failed = True
            self.services.storage.write_json(
                directory / "failed.json", {"type": type(error).__name__, "message": str(error)}
            )
            raise
        finally:
            if self.server is not None:
                self.server.stop()
            tracker.finish(failed)
            if spec.publish_catalog:
                RunCatalog(self.services.hub, self.services.store).record(
                    meta, metrics, "FAILED" if failed else "FINISHED"
                )
        self.services.storage.write_json(directory / "finished.json", {"status": "FINISHED"})
        return directory, metrics, tracker.run_id
