"""Composition root: choose production adapters only at the application boundary."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from gx.adapters.clock import SystemClock
from gx.adapters.commands import SubprocessRunner
from gx.adapters.gpu import NvidiaGpuMonitor, SystemSleeper
from gx.adapters.hf_tracking import HuggingFaceTrackingSink
from gx.adapters.huggingface import HuggingFaceAdapter
from gx.adapters.mlflow import MlflowTrackingStore
from gx.adapters.runtime import LocalRuntime
from gx.adapters.spreadsheet import export_xlsx
from gx.adapters.storage import LocalStorage
from gx.adapters.tensorboard import TensorBoardSink
from gx.blackout import BlackoutGuard, JsonStateStore
from gx.config import ExperimentConfig, TrackingConfig
from gx.framework.metrics import MetricRegistry, default_metric_registry
from gx.framework.runner import ModuleRegistry
from gx.gpu import GpuBudget, GpuSnapshot
from gx.hosts import (
    BlackoutPolicy,
    HostRegistry,
    HostSpec,
    RelativeBlackoutPolicy,
    load_host_registry,
)
from gx.hub import hf_token
from gx.ops import OpsServices
from gx.ports import (
    Clock,
    CommandRunner,
    GpuMonitor,
    Hub,
    Json,
    Metrics,
    ModelSource,
    ServingInference,
    ServingProvider,
    Sleeper,
    SpreadsheetExporter,
    Tracking,
    TrackingSink,
    TrackingStore,
)
from gx.registry import Registry
from gx.run import RunLifecycle, Services
from gx.serving_env import StorageCachePaths
from gx.tracking import Tracker
from gx.tracking_composite import DEFAULT_SINKS_PENDING_FILE, CompositeTrackingStore

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gx.adapters.baseline_serving import ManagedVllm
    from gx.baseline.queue import BaselineQueueServices, ServingFactory
    from gx.baseline.types import Judge, JudgeConfig
    from gx.config import ConfigKindRegistry, ConfigStrategy, SnapshotUploadConfig
    from gx.framework.models import ModelEntry, ModelRegistry
    from gx.framework.runner import ModuleRunner, ModuleRunSpec, ModuleSpec
    from gx.modules.judge.engine import JudgeRun
    from gx.modules.judge.ports import JudgeItemSource, JudgeModelClient, VramVerifier
    from gx.modules.judge.rubrics import RubricRegistry
    from gx.modules.m1 import M1ModuleExecutor
    from gx.modules.m2_pilot import M2PilotExecutor
    from gx.modules.m2_pilot.conditions import ConditionRegistry
    from gx.modules.m2_pilot.parsers import OutputParserRegistry, SystemRoleRegistry
    from gx.modules.m2_pilot.spec import M2PilotConfig
    from gx.run import ExecutorRegistry


def default_hub() -> HuggingFaceAdapter:
    return HuggingFaceAdapter(hf_token())


def default_store() -> MlflowTrackingStore:
    return MlflowTrackingStore(os.environ["MLFLOW_TRACKING_URI"])


def default_storage() -> LocalStorage:
    return LocalStorage()


def default_command_runner() -> SubprocessRunner:
    return SubprocessRunner()


def default_clock() -> SystemClock:
    return SystemClock()


def default_sleeper() -> SystemSleeper:
    return SystemSleeper()


def default_gpu_monitor(commands: CommandRunner | None = None) -> NvidiaGpuMonitor:
    return NvidiaGpuMonitor(commands or default_command_runner())


def default_runtime(commands: CommandRunner | None = None) -> LocalRuntime:
    return LocalRuntime(commands or default_command_runner())


def default_spreadsheet_exporter() -> SpreadsheetExporter:
    return export_xlsx


def _prepare_storage_cache_paths(storage_root: str | None) -> StorageCachePaths:
    if storage_root is None or not storage_root.strip():
        raise ValueError("storage_root must be non-empty before constructing HF model source")
    cache_paths = StorageCachePaths.from_storage_root(storage_root)
    # hf_xet.XetSession() reads HF_XET_CACHE only from environment (no SDK parameter exists);
    # configure cache env once at the composition root before instantiating any HF adapter.
    for env_key, raw_path in cache_paths.env_vars().items():
        os.environ[env_key] = raw_path
    return cache_paths


def default_model_source(
    *,
    storage_root: str | None,
    disk_margin_gb: float,
) -> ModelSource:
    from gx.adapters.baseline_hf import ModuleHF
    from gx.adapters.storage import disk_free_bytes

    cache_paths = _prepare_storage_cache_paths(storage_root)
    return ModuleHF(
        hf_token(),
        cache_paths=cache_paths,
        disk_margin_gb=disk_margin_gb,
        disk_free_bytes=disk_free_bytes,
    )


def default_ops_services(
    commands: CommandRunner | None = None,
    clock: Clock | None = None,
    tracking: TrackingStore | None = None,
    host_registry: HostRegistry | None = None,
) -> OpsServices:
    return OpsServices(
        commands=commands or default_command_runner(),
        clock=clock or default_clock(),
        tracking=tracking or default_store(),
        host_registry=host_registry,
    )


def _resolve_config_path(root: Path, path: str | Path) -> Path:
    candidate = root / path
    return candidate if candidate.is_file() else Path(path)


def _build_queue_guard_factory(
    reg: HostRegistry,
) -> Callable[[str, Clock, Sleeper, TrackingStore, str], BlackoutGuard]:
    def make_guard(
        guard_host: str,
        active_clock: Clock,
        sleeper: Sleeper,
        tracking: TrackingStore,
        run_id: str,
    ) -> BlackoutGuard:
        return BlackoutGuard(
            reg.get(guard_host),
            BlackoutPolicy(reg),
            active_clock,
            sleeper,
            tracking=tracking,
            run_id=run_id,
        )

    return make_guard


def _build_queue_serving_factory(env_overrides: dict[str, str]) -> "ServingFactory":
    from gx.adapters.baseline_serving import ManagedVllm

    return lambda resolved, base, adapter, folder, serving, quant, before_load: ManagedVllm(
        resolved,
        base,
        adapter,
        folder,
        serving,
        quant,
        before_load,
        env_overrides=env_overrides,
    )


def default_baseline_queue_services(
    judge_config: "JudgeConfig | None" = None,
    *,
    clock: Clock | None = None,
    storage_root: str,
    host: str,
) -> "BaselineQueueServices":
    from gx.adapters.baseline import DockerJudge, LinguaDetector
    from gx.adapters.baseline_hf import BaselineHF
    from gx.adapters.storage import disk_free_bytes
    from gx.baseline.queue import BaselineQueueServices
    from gx.baseline.types import JudgeConfig

    reg = load_host_registry()
    cache_paths = _prepare_storage_cache_paths(storage_root)
    margin = reg.get(host).disk_margin_gb
    source = BaselineHF(
        hf_token(),
        cache_paths=cache_paths,
        disk_margin_gb=margin,
        disk_free_bytes=disk_free_bytes,
    )
    return BaselineQueueServices(
        services=default_services(),
        source=source,
        judge=DockerJudge(judge_config or JudgeConfig()),
        detector=LinguaDetector(),
        gpu_monitor=default_gpu_monitor(),
        sleeper=default_sleeper(),
        clock=clock or default_clock(),
        host_registry=reg,
        serving_factory=_build_queue_serving_factory(cache_paths.env_vars()),
        guard_factory=_build_queue_guard_factory(reg),
    )


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


def tracking_config_from_env() -> TrackingConfig:
    raw_keys = os.environ.get("GX_TRACKING_PERFORMANCE_KEYS", "")
    perf_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    return TrackingConfig(
        tensorboard=_env_flag("GX_TRACKING_TENSORBOARD", False),
        hf_sync=_env_flag("GX_TRACKING_HF_SYNC", False),
        hf_sync_every=int(os.environ.get("GX_TRACKING_HF_SYNC_EVERY", "0")),
        hf_max_retries=int(os.environ.get("GX_TRACKING_HF_MAX_RETRIES", "3")),
        performance_keys=perf_keys,
    )


def build_composite_store(
    primary: TrackingStore,
    runs_dir: Path,
    hub: Hub,
    tracking_config: TrackingConfig | None = None,
    clock: Clock | None = None,
    metric_registry: MetricRegistry | None = None,
) -> CompositeTrackingStore:
    cfg = tracking_config or tracking_config_from_env()
    if metric_registry is not None:
        metrics_reg = metric_registry
    else:
        from gx.baseline.metrics import register_baseline_metrics
        from gx.modules.m1.metrics import register_m1_metrics
        from gx.modules.m2_pilot.metrics import register_m2_pilot_metrics

        metrics_reg = default_metric_registry()
        register_baseline_metrics(metrics_reg)
        register_m1_metrics(metrics_reg)
        register_m2_pilot_metrics(metrics_reg)
    sinks: list[tuple[str, TrackingSink]] = []
    if cfg.tensorboard:
        sinks.append(("tensorboard", TensorBoardSink(runs_dir)))
    if cfg.hf_sync:
        hf = HuggingFaceTrackingSink(
            hub,
            primary,
            runs_dir,
            sync_every=cfg.hf_sync_every,
            max_retries=cfg.hf_max_retries,
            performance_keys=cfg.performance_keys,
            metric_kinds=metrics_reg.kind_lookup(),
        )
        sinks.append(("hf", hf))
    return CompositeTrackingStore(
        primary,
        clock=clock or default_clock(),
        sinks=sinks,
        pending_path=runs_dir / DEFAULT_SINKS_PENDING_FILE,
    )


def default_services(tracking_config: TrackingConfig | None = None) -> Services:
    primary = default_store()
    runs_dir = Path(os.environ.get("GX_RUNS_DIR", "runs"))
    hub = HuggingFaceAdapter(hf_token())
    clock = default_clock()
    sleeper = default_sleeper()
    store = build_composite_store(primary, runs_dir, hub, tracking_config, clock=clock)

    def tracking(module: str, run_id: str | None = None) -> Tracking:
        return Tracker(module, store, run_id)

    return Services(
        tracking, store, hub, LocalStorage(), default_runtime(), Path.cwd(), runs_dir, clock, sleeper
    )


def baseline_executor(config: "ExperimentConfig", services: Services) -> "RunLifecycle":
    from gx.adapters.baseline import DockerJudge, LinguaDetector, VllmInference
    from gx.baseline.experiment import CodegenRun, HintRun
    from gx.baseline.types import BackendRegistry

    assert config.baseline is not None and config.model is not None
    registry = BackendRegistry()
    registry.register("vllm", VllmInference)
    inference = registry.create(config.baseline.backend, config.model.repo)
    if config.module == "codegen":
        return CodegenRun(services, inference, DockerJudge(config.baseline.judge))
    return HintRun(services, inference, LinguaDetector())


def _optional_blackout_guard(services: Services) -> BlackoutGuard | None:
    host_name = os.environ.get("GX_HOST", "").strip()
    if not host_name or _env_flag("GX_IGNORE_BLACKOUT"):
        return None
    hosts_path = services.root / "configs/hosts.yaml"
    reg = load_host_registry(hosts_path if hosts_path.is_file() else Path("configs/hosts.yaml"))
    return BlackoutGuard(
        reg.get(host_name),
        BlackoutPolicy(reg),
        services.clock,
        services.sleeper,
        tracking=services.store,
    )


def rl1_executor(config: "ExperimentConfig", services: Services) -> "RunLifecycle":
    from gx.rl1.experiment import RL1Run
    from gx.rl1.model import default_learner_registry
    from gx.rl1.policies import default_registry

    assert config.rl1 is not None
    return RL1Run(
        services,
        default_registry(config.rl1.heuristic_k),
        learner_registry=default_learner_registry(),
    )


def rl1_diagnostic_executor(config: "ExperimentConfig", services: Services) -> "RunLifecycle":
    from gx.rl1.experiment import RL1DiagnosticRun

    assert config.rl1 is not None
    return RL1DiagnosticRun(services, guard=_optional_blackout_guard(services))


def rl1_learner_eval_executor(config: "ExperimentConfig", services: Services) -> "RunLifecycle":
    from gx.rl1.learner_eval import RL1LearnerEvalRun
    from gx.rl1.model import default_learner_registry

    assert config.rl1 is not None
    return RL1LearnerEvalRun(
        services,
        guard=_optional_blackout_guard(services),
        learner_registry=default_learner_registry(),
    )


def rl1_pfa_sim_executor(config: "ExperimentConfig", services: Services) -> "RunLifecycle":
    from gx.rl1.env import default_dynamics_registry
    from gx.rl1.model import default_learner_registry
    from gx.rl1.pfa_sim import RL1PfaSimRun
    from gx.rl1.policies import default_registry

    assert config.rl1 is not None
    return RL1PfaSimRun(
        services,
        default_registry(config.rl1.heuristic_k),
        guard=_optional_blackout_guard(services),
        learner_registry=default_learner_registry(),
        dynamics_registry=default_dynamics_registry(),
    )


def load_module_registry(enabled_modules: list[str] | tuple[str, ...]) -> ModuleRegistry:
    import importlib

    registry = ModuleRegistry()
    for name in enabled_modules:
        mod = importlib.import_module(f"gx.modules.{name}")
        if not hasattr(mod, "register"):
            raise ValueError(f"Module 'gx.modules.{name}' does not define register(registry)")
        register_fn = mod.register
        register_fn(registry)
    return registry


def m1_module_executor(
    spec: "ModuleRunSpec",
    services: Services,
    server: "ServingInference | None" = None,
    judge: "Judge | None" = None,
    gpu_monitor: GpuMonitor | None = None,
) -> "M1ModuleExecutor":
    from gx.adapters.baseline import DockerJudge, VllmInference
    from gx.baseline.types import BackendRegistry, Judge, JudgeConfig
    from gx.framework.metrics import default_metric_registry
    from gx.framework.models import load_model_registry
    from gx.modules.m1 import M1ModuleExecutor
    from gx.modules.m1.metrics import register_m1_metrics

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    active_judge: Judge = judge if judge is not None else DockerJudge(JudgeConfig())
    active_gpu_monitor = gpu_monitor if gpu_monitor is not None else default_gpu_monitor()
    if server is not None:
        return M1ModuleExecutor(
            services,
            server,
            active_judge,
            metric_registry=metric_reg,
            gpu_monitor=active_gpu_monitor,
        )

    registry = BackendRegistry()
    registry.register("vllm", VllmInference)
    serving_mode = spec.serving_mode
    if not serving_mode:
        models = load_model_registry()
        if spec.model_id not in models:
            raise ValueError(f"Model {spec.model_id!r} chưa đăng ký trong models.yaml")
        serving_mode = models.get(spec.model_id).serving_mode
    if not serving_mode:
        raise ValueError(f"Missing serving_mode for model {spec.model_id!r}")
    inference = registry.create(serving_mode, spec.model_id)
    return M1ModuleExecutor(
        services,
        inference,
        active_judge,
        metric_registry=metric_reg,
        gpu_monitor=active_gpu_monitor,
    )


def _m2_pilot_prompts_dir(services: Services) -> Path:
    candidate = services.root / "prompts" / "m2_pilot"
    return candidate if candidate.is_dir() else Path("prompts/m2_pilot")


def m2_pilot_condition_registry(spec: "ModuleRunSpec") -> "ConditionRegistry":
    from gx.modules.m2_pilot.conditions import default_condition_registry

    hint_ids = [m.model_id for m in spec.models if m.role == "hint"]
    raw_levels = spec.parameters.get("levels")
    levels = (
        [x for x in raw_levels if isinstance(x, int) and not isinstance(x, bool)]
        if isinstance(raw_levels, list)
        else []
    )
    return default_condition_registry(hint_ids, levels)


def validate_m2_pilot_spec_from_composition(
    spec: "ModuleRunSpec",
    model_registry: "ModelRegistry | None" = None,
    *,
    condition_registry: "ConditionRegistry | None" = None,
    output_parser_registry: "OutputParserRegistry | None" = None,
    system_role_registry: "SystemRoleRegistry | None" = None,
) -> "M2PilotConfig":
    from gx.modules.m2_pilot.parsers import (
        default_output_parser_registry,
        default_system_role_registry,
    )
    from gx.modules.m2_pilot.spec import parse_m2_pilot_config

    cond_reg = (
        condition_registry
        if condition_registry is not None
        else m2_pilot_condition_registry(spec)
    )
    parser_reg = (
        output_parser_registry
        if output_parser_registry is not None
        else default_output_parser_registry()
    )
    role_reg = (
        system_role_registry
        if system_role_registry is not None
        else default_system_role_registry()
    )
    return parse_m2_pilot_config(
        spec,
        model_registry=model_registry,
        condition_registry=cond_reg,
        output_parser_registry=parser_reg,
        system_role_registry=role_reg,
    )


def _m2_pilot_provider(
    spec: "ModuleRunSpec",
    services: Services,
    model_registry: "ModelRegistry | None",
    models_path: str | Path,
    hosts_path: str | Path,
) -> ServingProvider:
    from gx.framework.models import load_model_registry

    resolved_models = model_registry or load_model_registry(
        _resolve_config_path(services.root, models_path)
    )
    cache_paths = _prepare_storage_cache_paths(spec.storage_root)
    host_margin = (
        load_host_registry(_resolve_config_path(services.root, hosts_path))
        .get(spec.host)
        .disk_margin_gb
    )
    return _build_serving_provider(
        spec,
        resolved_models,
        services,
        None,
        default_model_source(storage_root=spec.storage_root, disk_margin_gb=host_margin),
        default_gpu_monitor(),
        cache_paths=cache_paths,
    )


def m2_pilot_executor(
    spec: "ModuleRunSpec",
    services: Services,
    serving_provider: ServingProvider | None = None,
    judge: "Judge | None" = None,
    *,
    prompts_dir: Path | None = None,
    condition_registry: "ConditionRegistry | None" = None,
    output_parser_registry: "OutputParserRegistry | None" = None,
    system_role_registry: "SystemRoleRegistry | None" = None,
    models_path: str | Path = Path("configs/models.yaml"),
    hosts_path: str | Path = Path("configs/hosts.yaml"),
) -> "M2PilotExecutor":
    from gx.adapters.baseline import DockerJudge
    from gx.baseline.types import JudgeConfig
    from gx.framework.metrics import default_metric_registry
    from gx.framework.models import load_model_registry
    from gx.modules.m2_pilot import M2PilotExecutor
    from gx.modules.m2_pilot.metrics import register_m2_pilot_metrics
    from gx.modules.m2_pilot.parsers import (
        default_output_parser_registry,
        default_system_role_registry,
    )

    cond_reg = (
        condition_registry if condition_registry is not None else m2_pilot_condition_registry(spec)
    )
    parser_reg = (
        output_parser_registry
        if output_parser_registry is not None
        else default_output_parser_registry()
    )
    role_reg = (
        system_role_registry
        if system_role_registry is not None
        else default_system_role_registry()
    )
    raw_base = spec.parameters.get("baseline_condition")
    baseline_cond = raw_base if isinstance(raw_base, str) and raw_base.strip() else None
    metric_reg = default_metric_registry()
    register_m2_pilot_metrics(metric_reg, baseline_condition=baseline_cond, condition_registry=cond_reg)
    resolved_models = _resolve_config_path(services.root, models_path)
    model_registry = load_model_registry(resolved_models) if resolved_models.is_file() else None
    active_provider = serving_provider or _m2_pilot_provider(
        spec, services, model_registry, models_path, hosts_path
    )
    return M2PilotExecutor(
        services,
        active_provider,
        judge if judge is not None else DockerJudge(JudgeConfig()),
        metric_reg,
        model_registry=model_registry,
        prompts_dir=prompts_dir if prompts_dir is not None else _m2_pilot_prompts_dir(services),
        condition_registry=cond_reg,
        output_parser_registry=parser_reg,
        system_role_registry=role_reg,
    )


def _validate_serving_keys(
    serving: dict[str, int | float | str | bool | None], label: str
) -> None:
    from gx.framework.runner import REQUIRED_SERVING_KEYS

    if not serving:
        raise ValueError(f"Missing required {label!r} config for model execution")
    for key in REQUIRED_SERVING_KEYS:
        val = serving.get(key)
        if val is None or str(val).strip() == "":
            raise ValueError(f"Missing required serving key {key!r} in {label}")


def _validate_module_requirements(
    spec: "ModuleRunSpec",
    module_spec: "ModuleSpec",
) -> None:
    if not module_spec.requires_model:
        return
    if not spec.storage_root or not (
        Path(spec.storage_root).is_absolute() or spec.storage_root.startswith("/")
    ):
        raise ValueError(f"Module {spec.module!r} requires absolute 'storage_root'")
    if module_spec.uses_model_pool:
        if not spec.models:
            raise ValueError(f"Module {spec.module!r} requires non-empty 'models' list")
        for item in spec.models:
            if item.gpu is None:
                raise ValueError(f"Model {item.model_id!r} requires 'gpu' budget in YAML")
            _validate_serving_keys(item.serving, f"models[{item.model_id!r}].serving")
        return
    if spec.gpu is None:
        raise ValueError(f"Missing required 'gpu' budget for module {spec.module!r}")
    _validate_serving_keys(spec.serving, "spec.serving")


def _build_managed_server_for_model(
    model_entry: "ModelEntry",
    serving: dict[str, int | float | str | bool | None],
    gpu: GpuBudget | None,
    folder: Path,
    svc: Services,
    model_source: ModelSource,
    gpu_monitor: GpuMonitor,
    *,
    cache_paths: StorageCachePaths | None = None,
) -> ServingInference:
    from gx.adapters.baseline_serving import ManagedVllm

    svc.storage.mkdir(folder)
    resolved = model_source.resolve(model_entry.model_id, model_entry.revision)
    if resolved.get("base_repo") or resolved.get("base_revision"):
        raise ValueError("adapter model chưa hỗ trợ trên đường module; cần pin base_revision")
    model_base, model_adapter = model_source.download(resolved)
    if model_adapter is not None:
        raise ValueError("adapter model chưa hỗ trợ trên đường module; cần pin base_revision")
    pids = tuple(gpu.wait_for_pids) if gpu else ()
    return ManagedVllm(
        resolved=resolved,
        base=model_base,
        adapter=model_adapter,
        folder=folder,
        serving=dict(serving),
        quantization=model_entry.quantization,
        before_load=lambda: gpu_monitor.snapshot(pids),
        env_overrides=cache_paths.env_vars() if cache_paths is not None else None,
    )


def _build_serving_provider(
    spec: "ModuleRunSpec",
    models: "ModelRegistry",
    svc: Services,
    mlflow_run_id: str | None,
    model_source: ModelSource,
    gpu_monitor: GpuMonitor,
    *,
    cache_paths: StorageCachePaths | None = None,
) -> ServingProvider:
    from gx.framework.paths import safe_filename_component
    from gx.framework.serving import SequentialServingPool

    factories: dict[str, Callable[[], ServingInference]] = {}
    base_folder = svc.runs / spec.module / (mlflow_run_id or "serving")
    for item in spec.models:
        if item.model_id not in models:
            raise ValueError(f"Model {item.model_id!r} chưa đăng ký trong models.yaml")
        model_entry = models.get(item.model_id)
        if model_entry.serving_mode != "vllm":
            raise ValueError(
                f"Model {item.model_id!r} requires serving_mode='vllm', got {model_entry.serving_mode!r}"
            )
        folder = base_folder / safe_filename_component(item.model_id)

        def _make_factory(
            entry: "ModelEntry" = model_entry,
            item_spec: object = item,
            srv_folder: Path = folder,
        ) -> Callable[[], ServingInference]:
            from gx.framework.runner import ModuleModelSpec

            assert isinstance(item_spec, ModuleModelSpec)
            srv = dict(item_spec.serving)
            budget = item_spec.gpu
            return lambda: _build_managed_server_for_model(
                entry,
                srv,
                budget,
                srv_folder,
                svc,
                model_source,
                gpu_monitor,
                cache_paths=cache_paths,
            )

        factories[item.model_id] = _make_factory()
    return SequentialServingPool(factories)


def _build_managed_server(
    spec: "ModuleRunSpec",
    module_spec: "ModuleSpec",
    models: "ModelRegistry",
    svc: Services,
    mlflow_run_id: str | None,
    model_source: ModelSource,
    gpu_monitor: GpuMonitor | None = None,
    *,
    cache_paths: StorageCachePaths | None = None,
) -> ServingInference | None:
    if not (module_spec.requires_model and spec.model_id):
        return None
    if spec.model_id not in models:
        raise ValueError(f"Model {spec.model_id!r} chưa đăng ký trong models.yaml")
    model_entry = models.get(spec.model_id)
    if model_entry.serving_mode != "vllm":
        return None
    folder = svc.runs / spec.module / (mlflow_run_id or "serving")
    return _build_managed_server_for_model(
        model_entry,
        dict(spec.serving),
        spec.gpu,
        folder,
        svc,
        model_source,
        gpu_monitor if gpu_monitor is not None else default_gpu_monitor(),
        cache_paths=cache_paths,
    )


def _build_blackout_guard(
    spec: "ModuleRunSpec",
    svc: Services,
    hosts_path: str | Path,
    mlflow_run_id: str | None,
) -> tuple[BlackoutGuard, HostSpec]:
    if not spec.host or not spec.host.strip():
        raise ValueError("Module spec requires 'host' to be specified")
    reg = load_host_registry(hosts_path)
    host_spec = reg.get(spec.host)
    base_policy = BlackoutPolicy(reg)
    policy = (
        RelativeBlackoutPolicy(base_policy, spec.blackout_override, svc.clock.now())
        if spec.blackout_override is not None
        else base_policy
    )
    guard = BlackoutGuard(
        host_spec,
        policy,
        svc.clock,
        svc.sleeper,
        tracking=svc.store,
        run_id=mlflow_run_id,
    )
    return guard, host_spec


def _resolve_runner_inference_targets(
    spec: "ModuleRunSpec",
    module_spec: "ModuleSpec",
    models: "ModelRegistry",
    svc: Services,
    mlflow_run_id: str | None,
    model_source: ModelSource | None,
    host_spec: HostSpec,
    active_gpu_monitor: GpuMonitor,
    server: ServingInference | None,
    serving_provider: ServingProvider | None,
) -> tuple[ServingInference | None, ServingProvider | None]:
    if module_spec.uses_model_pool:
        if serving_provider is not None or not module_spec.requires_model:
            return None, serving_provider
        cache_paths = _prepare_storage_cache_paths(spec.storage_root)
        active_source = model_source or default_model_source(
            storage_root=spec.storage_root, disk_margin_gb=host_spec.disk_margin_gb
        )
        provider = _build_serving_provider(
            spec,
            models,
            svc,
            mlflow_run_id,
            active_source,
            active_gpu_monitor,
            cache_paths=cache_paths,
        )
        return None, provider
    if server is not None or not (module_spec.requires_model and spec.model_id):
        return server, serving_provider
    if spec.model_id in models and models.get(spec.model_id).serving_mode != "vllm":
        return None, serving_provider
    cache_paths = _prepare_storage_cache_paths(spec.storage_root)
    active_source = model_source or default_model_source(
        storage_root=spec.storage_root, disk_margin_gb=host_spec.disk_margin_gb
    )
    active_server = _build_managed_server(
        spec,
        module_spec,
        models,
        svc,
        mlflow_run_id,
        active_source,
        active_gpu_monitor,
        cache_paths=cache_paths,
    )
    return active_server, serving_provider


def build_module_runner(
    spec: "ModuleRunSpec",
    services: Services | None = None,
    *,
    models_path: str | Path = Path("configs/models.yaml"),
    hosts_path: str | Path = Path("configs/hosts.yaml"),
    mlflow_run_id: str | None = None,
    server: ServingInference | None = None,
    serving_provider: ServingProvider | None = None,
    model_source: ModelSource | None = None,
    gpu_monitor: GpuMonitor | None = None,
) -> "ModuleRunner":
    from gx.framework.models import load_model_registry
    from gx.framework.runner import ModuleRunner

    svc = services if services is not None else default_services()
    enabled = list(spec.enabled_modules)
    if spec.module not in enabled:
        enabled.append(spec.module)
    modules = load_module_registry(enabled)
    models = load_model_registry(models_path)
    guard, host_spec = _build_blackout_guard(spec, svc, hosts_path, mlflow_run_id)
    module_spec = modules.get(spec.module)
    if module_spec.validate_spec is not None:
        module_spec.validate_spec(spec, models)
    _validate_module_requirements(spec, module_spec)
    active_gpu_monitor = gpu_monitor if gpu_monitor is not None else default_gpu_monitor()
    active_server, active_provider = _resolve_runner_inference_targets(
        spec,
        module_spec,
        models,
        svc,
        mlflow_run_id,
        model_source,
        host_spec,
        active_gpu_monitor,
        server,
        serving_provider,
    )
    return ModuleRunner(
        svc,
        modules,
        models=models,
        guard=guard,
        server=active_server,
        serving_provider=active_provider,
        gpu_monitor=active_gpu_monitor if module_spec.requires_model else gpu_monitor,
        host=host_spec,
    )


def run_module_spec(
    spec: "ModuleRunSpec",
    services: Services | None = None,
    *,
    allow_dirty: bool = False,
    mlflow_run_id: str | None = None,
    models_path: str | Path = Path("configs/models.yaml"),
    hosts_path: str | Path = Path("configs/hosts.yaml"),
    model_source: ModelSource | None = None,
    gpu_monitor: GpuMonitor | None = None,
    serving_provider: ServingProvider | None = None,
) -> tuple[Path, Metrics]:
    runner = build_module_runner(
        spec,
        services,
        models_path=models_path,
        hosts_path=hosts_path,
        mlflow_run_id=mlflow_run_id,
        model_source=model_source,
        gpu_monitor=gpu_monitor,
        serving_provider=serving_provider,
    )
    directory, metrics, _ = runner.run(
        spec, mlflow_run_id=mlflow_run_id, allow_dirty=allow_dirty
    )
    return directory, metrics


class ConfigExecutor(Protocol):
    def __call__(
        self,
        config_path: Path,
        allow_dirty: bool = False,
        mlflow_run_id: str | None = None,
        services: Services | None = None,
        registry: "ExecutorRegistry | None" = None,
    ) -> tuple[Path, Metrics]: ...


def _execute_baseline_queue(
    config_path: Path,
    allow_dirty: bool = False,
    mlflow_run_id: str | None = None,
    services: Services | None = None,
    registry: "ExecutorRegistry | None" = None,
) -> tuple[Path, Metrics]:
    raise ValueError("baseline-queue must be run with gx.baseline.queue")


def _execute_module(
    config_path: Path,
    allow_dirty: bool = False,
    mlflow_run_id: str | None = None,
    services: Services | None = None,
    registry: "ExecutorRegistry | None" = None,
    model_source: ModelSource | None = None,
) -> tuple[Path, Metrics]:
    from gx.framework.runner import load_module_run_spec

    spec = load_module_run_spec(config_path)
    return run_module_spec(
        spec,
        services=services,
        allow_dirty=allow_dirty,
        mlflow_run_id=mlflow_run_id,
        model_source=model_source,
    )


def _execute_experiment(
    config_path: Path,
    allow_dirty: bool = False,
    mlflow_run_id: str | None = None,
    services: Services | None = None,
    registry: "ExecutorRegistry | None" = None,
) -> tuple[Path, Metrics]:
    from gx.config import load_config
    from gx.run import default_executor_registry

    config = load_config(config_path)
    svc = services if services is not None else default_services()
    executors = registry if registry is not None else default_executor_registry()
    return executors.create(config, svc).run(config_path, allow_dirty, mlflow_run_id)


def default_config_execution_registry() -> Registry[ConfigExecutor]:
    reg: Registry[ConfigExecutor] = Registry(
        duplicate_error=lambda name: ValueError(f"Duplicate executor: {name}"),
        unknown_error=lambda name: ValueError(f"Unknown config kind for execution: {name}"),
    )
    reg.register("baseline-queue", _execute_baseline_queue)
    reg.register("module", _execute_module)
    reg.register("judge", _execute_experiment)
    reg.register("experiment", _execute_experiment)
    return reg


def execute_config(
    config_path: str | Path,
    allow_dirty: bool = False,
    mlflow_run_id: str | None = None,
    services: Services | None = None,
    registry: "ExecutorRegistry | None" = None,
    execution_registry: Registry[ConfigExecutor] | None = None,
) -> tuple[Path, Metrics]:
    from gx.config import classify_config

    path = Path(config_path)
    kind_name = classify_config(path)
    exec_reg = (
        execution_registry
        if execution_registry is not None
        else default_config_execution_registry()
    )
    executor = exec_reg.get(kind_name)
    return executor(
        path,
        allow_dirty=allow_dirty,
        mlflow_run_id=mlflow_run_id,
        services=services,
        registry=registry,
    )


def resolve_config_strategy_with_modules(
    path: str | Path,
    registry: "ConfigKindRegistry | None" = None,
    *,
    module_registry: "ModuleRegistry | None" = None,
) -> tuple["ConfigStrategy", Path, Json]:
    import yaml

    from gx.config import default_config_kind_registry, resolve_config_strategy

    raw_path = Path(path)
    loaded = yaml.safe_load(raw_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Config YAML must be a mapping")
    reg = registry if registry is not None else default_config_kind_registry()
    strategy = reg.classify(loaded)
    mod_reg = module_registry
    if mod_reg is None and strategy.requires_module_registry:
        mod_name = strategy.required_module_name(loaded)
        if mod_name:
            try:
                mod_reg = load_module_registry([mod_name])
            except (ImportError, ValueError):
                mod_reg = None
    return resolve_config_strategy(raw_path, reg, module_registry=mod_reg)


def wire_backup(database: Path, runs: Path) -> tuple[str, str]:
    from gx.backup import backup

    return backup(database, runs, default_hub())


def wire_freeze(folder: Path, repo: str) -> tuple[str, str]:
    from gx.hub import freeze_dataset

    return freeze_dataset(folder, repo, default_hub())


def wire_push(run_directory: Path) -> str:
    import json

    from gx.hub import push_model, run_repo_name

    root = Path(run_directory)
    meta: Json = json.loads((root / "run_meta.json").read_text("utf-8"))
    metrics: Metrics = json.loads((root / "metrics.json").read_text("utf-8"))
    config = meta["config"]
    repo = run_repo_name(str(config["module"]), str(config["name"]))
    revision, url = push_model(
        root / "artifact", repo, str(meta["mlflow_run_id"]), meta, metrics, default_hub()
    )
    default_store().tag(str(meta["mlflow_run_id"]), "hf_url", url)
    with (root / "hub.json").open("x", encoding="utf-8") as stream:
        json.dump({"revision": revision, "url": url}, stream)
    return url


def wire_report(output: Path, sync: bool = False) -> None:
    import json

    from gx.report import export, rebuild

    hub, store = default_hub(), default_store()
    rows = rebuild(store, hub)
    export(rows, output, default_spreadsheet_exporter())
    if sync:
        snapshot = hub.read_records("guidelet/experiment-runs")
        rows = rebuild(store, hub)
        snapshot = hub.read_records("guidelet/experiment-runs")
        merged = {**snapshot.records, **rows}
        result = hub.write_records("guidelet/experiment-runs", merged, snapshot.revision)
        print(f"tracking_revision={result.revision}\ntracking_url={result.url}")
    print(json.dumps({"rows": len(rows), "xlsx": str(output)}))


def wire_upload_snapshot(source: Path, settings: "SnapshotUploadConfig") -> tuple[str, str]:
    from gx.rl1.difficulty import default_difficulty_registry
    from gx.rl1.upload import upload_snapshot

    estimator = default_difficulty_registry().create(settings.difficulty)
    return upload_snapshot(source, hub=default_hub(), settings=settings, estimator=estimator)


def wire_publish_reports(repo: Path, state: Json, reports: Path, branch: str) -> list[str]:
    from gx.baseline.publish import publish_reports

    return publish_reports(repo, state, reports, branch, default_command_runner())


def wire_ops_launch(
    repo: Path,
    config_value: str,
    allow_dirty: bool = False,
    host: str | None = None,
    ignore_blackout: bool = False,
) -> None:
    from gx.ops import launch

    launch(
        repo,
        config_value,
        ops_services=default_ops_services(),
        allow_dirty=allow_dirty,
        host=host,
        ignore_blackout=ignore_blackout,
    )


def wire_ops_status(run_id: str) -> None:
    from gx.ops import status

    status(run_id, ops_services=default_ops_services())


def wire_ops_gpu_check(
    budget: GpuBudget | None = None,
    commands: CommandRunner | None = None,
) -> GpuSnapshot:
    from gx.ops import gpu_check

    runner = commands or default_command_runner()
    return gpu_check(
        default_gpu_monitor(runner),
        default_sleeper(),
        budget=budget,
    )


def wire_ops_gpu_wait(config: str) -> GpuSnapshot:
    strategy, path, raw = resolve_config_strategy_with_modules(config)
    return wire_ops_gpu_check(budget=strategy.gpu_budget(path, raw))


def wire_record_failure(run_id: str, runs_dir: Path, reason: str) -> None:
    from gx.baseline.failure import record_failure

    record_failure(default_store(), run_id, runs_dir, reason)


def wire_baseline_queue(
    config_path: Path,
    queue_run_id: str,
    *,
    clock: Clock | None = None,
    guard: BlackoutGuard | None = None,
) -> None:
    import yaml

    from gx.baseline.queue import QueueConfig, run_queue

    config = QueueConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    queue_services = default_baseline_queue_services(
        config.judge,
        clock=clock,
        storage_root=config.storage_root,
        host=config.host,
    )
    run_queue(
        config_path,
        queue_run_id,
        queue_services=queue_services,
        clock=clock,
        guard=guard,
    )


def _judge_prompts_root(services: Services) -> Path:
    candidate = services.root / "prompts" / "judge"
    return candidate if candidate.is_dir() else Path("prompts/judge")


def default_judge_rubric_registry(
    prompts_root: Path = Path("prompts/judge"),
    prompt_version: str = "barem-v1.4",
) -> "RubricRegistry":
    from gx.modules.judge.adapters import load_barem_v14_rubric
    from gx.modules.judge.rubrics import RubricRegistry

    registry = RubricRegistry()
    registry.register_rubric(load_barem_v14_rubric(prompts_root, prompt_version=prompt_version))
    return registry


def _create_judge_vllm(
    config: ExperimentConfig,
    services: Services,
    host_spec: HostSpec,
    *,
    model_source: ModelSource | None,
    gpu_monitor: GpuMonitor,
    models_path: Path,
) -> "ManagedVllm":
    import uuid

    from gx.adapters.baseline_serving import ManagedVllm
    from gx.framework.models import load_model_registry

    assert config.judge is not None and config.model is not None
    if models_path.is_file():
        reg = load_model_registry(models_path)
        if config.model.repo in reg:
            entry = reg.get(config.model.repo)
            if entry.revision != config.model.revision:
                raise ValueError(
                    f"Model {config.model.repo!r} revision {config.model.revision} "
                    f"differs from models.yaml ({entry.revision})"
                )
            if entry.quantization != config.judge.quantization:
                raise ValueError(
                    f"Model {config.model.repo!r} quantization {config.judge.quantization!r} "
                    f"differs from models.yaml ({entry.quantization!r})"
                )
    cache_paths = _prepare_storage_cache_paths(config.judge.storage_root)
    active_source = model_source or default_model_source(
        storage_root=config.judge.storage_root,
        disk_margin_gb=host_spec.disk_margin_gb,
    )
    resolved = active_source.resolve(config.model.repo, config.model.revision)
    base_path, adapter_path = active_source.download(resolved)
    if adapter_path is not None:
        raise ValueError("Adapter weights are not supported for judge serving")
    vllm_folder = services.runs / "judge" / "_serving" / uuid.uuid4().hex[:12]
    vllm_folder.mkdir(parents=True, exist_ok=True)
    pids = tuple(config.gpu.wait_for_pids)
    return ManagedVllm(
        resolved=resolved,
        base=base_path,
        adapter=None,
        folder=vllm_folder,
        serving=dict(config.judge.serving),
        quantization=config.judge.quantization,
        before_load=lambda: gpu_monitor.snapshot(pids),
        port=config.judge.vllm_port,
        env_overrides=cache_paths.env_vars(),
    )


def _assemble_judge_run(
    config: ExperimentConfig,
    services: Services,
    *,
    config_path_label: str,
    items_path: str | Path,
    eval_sets: "Sequence[str]",
    limit: int | None,
    resume_dir: Path | None,
    retry_failed: bool,
    rubric_registry: "RubricRegistry | None",
    item_source: "JudgeItemSource | None",
    model_client: "JudgeModelClient | None",
    vram_verifier: "VramVerifier | None",
    model_source: ModelSource | None,
    gpu_monitor: GpuMonitor | None,
    hosts_path: str | Path,
    models_path: str | Path,
    prompts_root: Path | None,
) -> "JudgeRun":
    from gx.modules.judge.adapters import (
        FileJudgeResultSink,
        FilePauseSignal,
        JsonlItemSource,
        ManagedVllmJudgeClient,
        NvidiaVramVerifier,
    )
    from gx.modules.judge.engine import JudgeRun

    assert config.judge is not None and config.model is not None
    reg = load_host_registry(_resolve_config_path(services.root, hosts_path))
    host_spec = reg.get(config.judge.host)
    guard = BlackoutGuard(
        host_spec,
        BlackoutPolicy(reg),
        services.clock,
        services.sleeper,
        tracking=services.store,
    )
    active_prompts = prompts_root if prompts_root is not None else _judge_prompts_root(services)
    active_rubrics = (
        rubric_registry
        if rubric_registry is not None
        else default_judge_rubric_registry(
            active_prompts, prompt_version=config.judge.prompt_version
        )
    )
    active_items = item_source if item_source is not None else JsonlItemSource(items_path)
    active_gpu = gpu_monitor if gpu_monitor is not None else default_gpu_monitor()
    resolved_models = _resolve_config_path(services.root, models_path)
    active_client = (
        model_client
        if model_client is not None
        else ManagedVllmJudgeClient(
            lambda: _create_judge_vllm(
                config,
                services,
                host_spec,
                model_source=model_source,
                gpu_monitor=active_gpu,
                models_path=resolved_models,
            )
        )
    )
    active_verifier = (
        vram_verifier
        if vram_verifier is not None
        else NvidiaVramVerifier(default_command_runner())
    )
    return JudgeRun(
        services,
        rubric_registry=active_rubrics,
        item_source=active_items,
        model_client=active_client,
        result_sink_factory=FileJudgeResultSink,
        state_store_factory=JsonStateStore,
        pause_signal_factory=FilePauseSignal,
        vram_verifier=active_verifier,
        blackout_guard=guard,
        host=host_spec,
        config_path_label=config_path_label,
        items_path_label=str(items_path),
        eval_sets=eval_sets,
        limit=limit,
        resume_dir=resume_dir,
        retry_failed=retry_failed,
    )


def build_judge_run(
    config_path: str | Path,
    *,
    services: Services | None = None,
    items_path: str | Path | None = None,
    eval_sets: "Sequence[str] | None" = None,
    limit: int | None = None,
    resume_dir: Path | None = None,
    retry_failed: bool = False,
    rubric_registry: "RubricRegistry | None" = None,
    item_source: "JudgeItemSource | None" = None,
    model_client: "JudgeModelClient | None" = None,
    vram_verifier: "VramVerifier | None" = None,
    model_source: ModelSource | None = None,
    gpu_monitor: GpuMonitor | None = None,
    hosts_path: str | Path = Path("configs/hosts.yaml"),
    models_path: str | Path = Path("configs/models.yaml"),
    prompts_root: Path | None = None,
) -> "JudgeRun":
    from gx.config import load_config

    cfg_path = Path(config_path)
    config = load_config(cfg_path)
    assert config.judge is not None
    svc = services if services is not None else default_services()
    resolved_items = items_path or config.judge.items_path or config.dataset.path
    if resolved_items is None and item_source is None:
        raise ValueError("Judge run requires --items or judge.items_path / dataset.path")
    active_sets = tuple(eval_sets) if eval_sets else tuple(config.judge.eval_sets)
    active_limit = limit if limit is not None else config.judge.limit
    return _assemble_judge_run(
        config,
        svc,
        config_path_label=str(cfg_path),
        items_path=resolved_items or "",
        eval_sets=active_sets,
        limit=active_limit,
        resume_dir=resume_dir,
        retry_failed=retry_failed,
        rubric_registry=rubric_registry,
        item_source=item_source,
        model_client=model_client,
        vram_verifier=vram_verifier,
        model_source=model_source,
        gpu_monitor=gpu_monitor,
        hosts_path=hosts_path,
        models_path=models_path,
        prompts_root=prompts_root,
    )


def judge_executor(config: "ExperimentConfig", services: Services) -> "RunLifecycle":
    assert config.judge is not None
    resolved_items = config.judge.items_path or config.dataset.path
    if not resolved_items:
        raise ValueError("Judge executor requires judge.items_path or dataset.path in YAML")
    return _assemble_judge_run(
        config,
        services,
        config_path_label=f"configs/judge/{config.name}.yaml",
        items_path=resolved_items,
        eval_sets=tuple(config.judge.eval_sets),
        limit=config.judge.limit,
        resume_dir=None,
        retry_failed=False,
        rubric_registry=None,
        item_source=None,
        model_client=None,
        vram_verifier=None,
        model_source=None,
        gpu_monitor=None,
        hosts_path=Path("configs/hosts.yaml"),
        models_path=Path("configs/models.yaml"),
        prompts_root=None,
    )


def wire_judge_run(
    config_path: Path,
    items_path: Path,
    *,
    eval_sets: "Sequence[str]" = (),
    limit: int | None = None,
    allow_dirty: bool = False,
    mlflow_run_id: str | None = None,
    services: Services | None = None,
) -> tuple[Path, Metrics]:
    runner = build_judge_run(
        config_path,
        services=services,
        items_path=items_path,
        eval_sets=eval_sets,
        limit=limit,
    )
    return runner.run(config_path, allow_dirty=allow_dirty, mlflow_run_id=mlflow_run_id)


def wire_judge_pause(
    run_id: str,
    runs_dir: Path,
    *,
    wait: bool = True,
    timeout_seconds: float = 120.0,
) -> Json:
    from gx.modules.judge.adapters import NvidiaVramVerifier
    from gx.modules.judge.cli import pause_judge_run

    return pause_judge_run(
        run_id,
        runs_dir,
        wait=wait,
        timeout_seconds=timeout_seconds,
        clock=default_clock(),
        sleeper=default_sleeper(),
        vram_verifier=NvidiaVramVerifier(default_command_runner()),
    )


def wire_judge_resume(
    run_id: str,
    runs_dir: Path,
    *,
    config_path: Path | None = None,
    retry_failed: bool = False,
    allow_dirty: bool = False,
    mlflow_run_id: str | None = None,
    services: Services | None = None,
) -> tuple[Path, Metrics]:
    from gx.modules.judge.adapters import find_judge_workspace

    workspace = find_judge_workspace(runs_dir, run_id)
    state = JsonStateStore(workspace / "judge_state.json").load_state()
    saved_cfg = state.get("config_path")
    effective_cfg = config_path if config_path is not None else Path(str(saved_cfg))
    items_path = Path(str(state["items_path"]))
    raw_sets = state.get("eval_sets")
    eval_sets = tuple(str(x) for x in raw_sets) if isinstance(raw_sets, list) else ()
    raw_limit = state.get("limit")
    limit = int(raw_limit) if isinstance(raw_limit, int) and not isinstance(raw_limit, bool) else None
    runner = build_judge_run(
        effective_cfg,
        services=services,
        items_path=items_path,
        eval_sets=eval_sets,
        limit=limit,
        resume_dir=workspace,
        retry_failed=retry_failed,
    )
    return runner.run(effective_cfg, allow_dirty=allow_dirty, mlflow_run_id=mlflow_run_id)


def wire_judge_status(run_id: str, runs_dir: Path) -> Json:
    from gx.modules.judge.cli import judge_run_status

    return judge_run_status(run_id, runs_dir)




