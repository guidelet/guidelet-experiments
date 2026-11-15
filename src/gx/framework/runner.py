"""Module specification, registry, required run tag enforcement, and resumable work-unit runner."""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Self

import yaml
from pydantic import Field, field_validator, model_validator

from gx.blackout import BlackoutGuard, JsonStateStore
from gx.catalog import RunCatalog
from gx.config import BlackoutOverride, TrackingConfig
from gx.framework.models import ModelEntry, ModelRegistry
from gx.gpu import GpuBudget
from gx.hosts import HostSpec, localize, resolve_host_spec
from gx.ports import (
    GpuMonitor,
    GpuSnapshot,
    Json,
    Metrics,
    ModelServer,
    ResumableState,
    ServingProvider,
    Tracking,
)
from gx.registry import Registry
from gx.run import Services
from gx.validation import SHA, StrictModel

ScalarParam = int | float | str | bool | None
ParamValue = ScalarParam | list[ScalarParam] | dict[str, ScalarParam]

RunKind = Literal["smoke", "exploratory", "baseline", "finetune"]
RevisionKind = Literal["model_sha", "pool_digest"]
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
    revision_kind: RevisionKind = "model_sha"
    model_revisions: str | None = None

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
            "revision_kind": self.revision_kind,
        }
        if self.dtype:
            tags["dtype"] = self.dtype
        if self.model_revisions:
            tags["model_revisions"] = self.model_revisions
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
    for optional_key in ("dtype", "revision_kind", "model_revisions"):
        if optional_key in values and values[optional_key] is not None:
            payload[optional_key] = values[optional_key]
    return RequiredRunTags.model_validate(payload)


class ModuleModelSpec(StrictModel):
    model_id: str = ""
    role: str = Field(min_length=1)
    gpu: GpuBudget | None = None
    serving: dict[str, ScalarParam] = Field(default_factory=dict)
    generation: dict[str, ScalarParam] = Field(default_factory=dict)
    chat_template_kwargs: dict[str, ScalarParam] | None = None
    output_parser: str = ""
    system_role_mode: str = ""
    prompt_version: str | None = None


class ModuleRunSpec(StrictModel):
    module: str = Field(min_length=1)
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    run_kind: RunKind
    host: str = Field(min_length=1)
    gpu: GpuBudget | None = None
    model_id: str = Field(default="")
    revision: str | None = None
    serving_mode: str | None = None
    quantization: str | None = None
    dtype: str | None = None
    serving: dict[str, ScalarParam] = Field(default_factory=dict)
    models: list[ModuleModelSpec] = Field(default_factory=list)
    storage_root: str | None = None
    prompt_version: str = Field(default="")
    benchmark: str = Field(min_length=1)
    dataset_repo: str | None = None
    dataset_revision: str | None = None
    dataset_path: str | None = None
    seed: int = Field(default=42, ge=0)
    max_problems: int | None = Field(default=None, ge=1)
    checkpoint_every: int = Field(default=1, ge=1)
    generation: dict[str, ScalarParam] = Field(default_factory=dict)
    parameters: dict[str, ParamValue] = Field(default_factory=dict)
    metrics: list[str] = Field(default_factory=list)
    enabled_modules: list[str] = Field(default_factory=list)
    publish_catalog: bool = True
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    blackout_override: BlackoutOverride | None = None

    @field_validator("host")
    @classmethod
    def validate_host(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("host must not be empty or whitespace")
        return value.strip()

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
        resolved_revision_kind: RevisionKind | None = None,
        resolved_model_revisions: str | None = None,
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
            "revision_kind": resolved_revision_kind or "model_sha",
            "model_revisions": resolved_model_revisions,
        }
        return validate_required_tags(values)


def load_module_run_spec(path: str | Path) -> ModuleRunSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Config YAML must be a mapping")
    return ModuleRunSpec.model_validate(raw)


class ModuleExecutor(Protocol):
    def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]: ...
    def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json: ...
    def compute_metrics(
        self,
        rows: Sequence[Json],
        spec: ModuleRunSpec,
        directory: Path,
        tracker: Tracking,
        gpu_snapshot: GpuSnapshot | None = None,
    ) -> Metrics: ...


ModuleExecutorFactory = Callable[..., ModuleExecutor]
PoolExecutorFactory = Callable[[ModuleRunSpec, Services, ServingProvider | None], ModuleExecutor]
SpecValidator = Callable[[ModuleRunSpec, ModelRegistry | None], None]


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    owner: str
    benchmarks: tuple[str, ...]
    metrics: tuple[str, ...]
    primary_metric: str
    executor_factory: ModuleExecutorFactory
    requires_model: bool = True
    uses_model_pool: bool = False
    pool_executor_factory: PoolExecutorFactory | None = None
    validate_spec: SpecValidator | None = None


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


def _build_models_lineage(spec: ModuleRunSpec, registry: ModelRegistry | None) -> list[Json]:
    items: list[Json] = []
    for item in spec.models:
        entry: ModelEntry | None = (
            registry.get(item.model_id)
            if registry is not None and item.model_id in registry
            else None
        )
        items.append(
            {
                "model_id": item.model_id,
                "role": item.role,
                "revision": entry.revision if entry is not None else None,
                "serving_mode": entry.serving_mode if entry is not None else None,
                "quantization": entry.quantization if entry is not None else None,
                "dtype": entry.dtype if entry is not None else None,
            }
        )
    return items


def _write_models_lock(
    services: Services,
    tracker: Tracking,
    tags: RequiredRunTags,
    model_items: list[Json],
    directory: Path,
) -> None:
    lock_path = directory / "models_lock.json"
    if not lock_path.is_file():
        lock_items = [
            {
                "model_id": item["model_id"],
                "revision": item["revision"],
                "dtype": item["dtype"],
                "quantization": item["quantization"],
                "serving_mode": item["serving_mode"],
            }
            for item in model_items
        ]
        services.storage.write_json(
            lock_path,
            {
                "revision_kind": tags.revision_kind,
                "revision": tags.revision,
                "models": lock_items,
            },
        )
    tracker.artifact(lock_path)


def _record_run_tags_and_lineage(
    services: Services,
    tracker: Tracking,
    tags: RequiredRunTags,
    spec: ModuleRunSpec,
    directory: Path,
    models: ModelRegistry | None = None,
) -> Json:
    state = services.runtime.git_state(services.root)
    machine = services.runtime.machine_info(services.root)
    config_dump = spec.model_dump()
    tag_map = tags.as_tags()
    config_dump.update(tag_map)
    model_meta: Json = (
        {"models": _build_models_lineage(spec, models)}
        if spec.models
        else {
            "repo": tags.model_id,
            "model_id": tags.model_id,
            "revision": tags.revision,
            "serving_mode": tags.serving_mode,
            "quantization": spec.quantization,
            "dtype": tags.dtype,
        }
    )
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
        "model": model_meta,
        "mlflow_run_id": tracker.run_id,
        **tag_map,
    }
    meta_path = directory / "run_meta.json"
    if not meta_path.is_file():
        services.storage.write_json(meta_path, meta)
    tracker.lineage(meta, directory)
    if spec.models:
        _write_models_lock(services, tracker, tags, list(model_meta["models"]), directory)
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
        serving_provider: ServingProvider | None = None,
        gpu_monitor: GpuMonitor | None = None,
        host: HostSpec | None = None,
    ) -> None:
        self.services = services
        self.modules = modules
        self.models = models
        self.guard = guard
        self.release_callback = release_callback or (lambda: None)
        self.reload_callback = reload_callback or (lambda: None)
        self.server = server
        self.serving_provider = serving_provider
        self.gpu_monitor = gpu_monitor
        self.host = host

    def _resolve_pool_tags(self, spec: ModuleRunSpec) -> RequiredRunTags:
        if not spec.models:
            raise ValueError(f"Module {spec.module!r} requires non-empty 'models' list")
        if self.models is None:
            raise ValueError(f"Module {spec.module!r} requires ModelRegistry (configs/models.yaml)")
        entries: list[ModelEntry] = []
        for item in spec.models:
            if not item.model_id or not item.model_id.strip() or item.model_id.strip() == "<chưa chốt>":
                raise ValueError("Undecided or empty model_id in spec.models (Q1)")
            if item.model_id not in self.models:
                raise ValueError(f"Model {item.model_id!r} chưa đăng ký trong models.yaml (Q2)")
            entries.append(self.models.get(item.model_id))
        if len(entries) == 1:
            only = entries[0]
            return spec.required_tags(
                resolved_model_id=only.model_id,
                resolved_revision=only.revision,
                resolved_serving_mode=only.serving_mode,
                resolved_dtype=only.dtype,
                resolved_revision_kind="model_sha",
            )
        digest_input = ";".join(f"{e.model_id}@{e.revision}" for e in entries)
        return spec.required_tags(
            resolved_model_id=",".join(e.model_id for e in entries),
            resolved_revision=hashlib.sha1(digest_input.encode("utf-8")).hexdigest(),
            resolved_serving_mode=",".join(sorted({e.serving_mode for e in entries})),
            resolved_dtype=",".join(sorted({e.dtype for e in entries})),
            resolved_revision_kind="pool_digest",
            resolved_model_revisions=",".join(f"{e.model_id}@{e.revision}" for e in entries),
        )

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

    def _create_executor(
        self, module_spec: ModuleSpec, spec: ModuleRunSpec
    ) -> ModuleExecutor:
        if module_spec.uses_model_pool and module_spec.pool_executor_factory is not None:
            return module_spec.pool_executor_factory(spec, self.services, self.serving_provider)
        try:
            return module_spec.executor_factory(spec, self.services, self.server)
        except TypeError:
            return module_spec.executor_factory(spec, self.services)

    def _run_execution_steps(
        self,
        module_spec: ModuleSpec,
        spec: ModuleRunSpec,
        directory: Path,
        tracker: Tracking,
        resumable: ResumableState,
        gpu_snapshot: GpuSnapshot | None,
    ) -> Metrics:
        executor = self._create_executor(module_spec, spec)

        def _on_release() -> None:
            if self.server is not None:
                self.server.stop()
            if self.serving_provider is not None:
                self.serving_provider.stop_active()
            self.release_callback()

        def _on_reload() -> None:
            self.reload_callback()
            if self.server is not None:
                self.server.start()
            if self.serving_provider is not None:
                self.serving_provider.resume_active()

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
        metrics = executor.compute_metrics(rows, spec, directory, tracker, gpu_snapshot)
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
        if module_spec.uses_model_pool:
            return self._resolve_pool_tags(spec)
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

    def _run_directory(self, spec: ModuleRunSpec, tracker_run_id: str) -> Path:
        active_host = (
            self.host
            if self.host is not None
            else (
                self.guard.host
                if self.guard is not None
                else resolve_host_spec(spec.host, root=self.services.root)
            )
        )
        local_now = localize(self.services.clock.now(), active_host.timezone)
        return (
            self.services.runs
            / spec.module
            / f"{local_now:%Y%m%d}_{spec.name}_{tracker_run_id[:8]}"
        )

    def _resolve_start_gpu_snapshot(self, spec: ModuleRunSpec) -> GpuSnapshot | None:
        snap = self.server.start_gpu_snapshot if self.server is not None else None
        if snap is None and self.gpu_monitor is not None and self.modules.get(spec.module).requires_model:
            pids = tuple(spec.gpu.wait_for_pids) if spec.gpu else ()
            snap = self.gpu_monitor.snapshot(pids)
        return snap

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
        if module_spec.validate_spec is not None:
            module_spec.validate_spec(spec, self.models)
        tags = self._prepare_tags(module_spec, spec, resolved_revision, resolved_serving_mode)
        tracker = self.services.tracking(spec.module, mlflow_run_id)
        self._bind_guard_tracking(tracker.run_id)
        directory = run_dir if run_dir is not None else self._run_directory(spec, tracker.run_id)
        if run_dir is None or not directory.exists():
            self.services.storage.mkdir(directory)
        meta = _record_run_tags_and_lineage(
            self.services, tracker, tags, spec, directory, models=self.models
        )
        resumable = (
            state_store
            if state_store is not None
            else JsonStateStore(directory / "resume_state.json")
        )
        failed = False
        metrics: Metrics = {}
        try:
            if self.server is not None:
                self.server.start()
            gpu_snapshot = self._resolve_start_gpu_snapshot(spec)
            metrics = self._run_execution_steps(
                module_spec, spec, directory, tracker, resumable, gpu_snapshot
            )
        except (OSError, RuntimeError, ValueError, KeyError, LookupError) as error:
            failed = True
            self.services.storage.write_json(
                directory / "failed.json", {"type": type(error).__name__, "message": str(error)}
            )
            raise
        finally:
            self._finalize_run(spec, tracker, meta, metrics, failed)
        self.services.storage.write_json(directory / "finished.json", {"status": "FINISHED"})
        return directory, metrics, tracker.run_id

    def _finalize_run(
        self,
        spec: ModuleRunSpec,
        tracker: Tracking,
        meta: Json,
        metrics: Metrics,
        failed: bool,
    ) -> None:
        if self.server is not None:
            self.server.close()
        if self.serving_provider is not None:
            self.serving_provider.close()
        tracker.finish(failed)
        if spec.publish_catalog:
            RunCatalog(self.services.hub, self.services.store).record(
                meta, metrics, "FAILED" if failed else "FINISHED"
            )
