"""Composition root: choose production adapters only at the application boundary."""

import os
from pathlib import Path

from gx.adapters.hf_tracking import HuggingFaceTrackingSink
from gx.adapters.huggingface import HuggingFaceAdapter
from gx.adapters.mlflow import MlflowTrackingStore
from gx.adapters.runtime import LocalRuntime
from gx.adapters.storage import LocalStorage
from gx.adapters.tensorboard import TensorBoardSink
from gx.config import ExperimentConfig, TrackingConfig
from gx.hub import hf_token
from gx.ports import Hub, Tracking, TrackingSink, TrackingStore
from gx.run import RunLifecycle, Services
from gx.tracking import Tracker
from gx.tracking_composite import DEFAULT_SINKS_PENDING_FILE, CompositeTrackingStore


def default_hub() -> HuggingFaceAdapter:
    return HuggingFaceAdapter(hf_token())


def default_store() -> MlflowTrackingStore:
    return MlflowTrackingStore(os.environ["MLFLOW_TRACKING_URI"])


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
) -> CompositeTrackingStore:
    cfg = tracking_config or tracking_config_from_env()
    sinks: list[tuple[str, TrackingSink]] = []
    if cfg.tensorboard:
        sinks.append(("tensorboard", TensorBoardSink(runs_dir)))
    if cfg.hf_sync:
        hf = HuggingFaceTrackingSink(
            hub, primary, runs_dir,
            sync_every=cfg.hf_sync_every, max_retries=cfg.hf_max_retries, performance_keys=cfg.performance_keys,
        )
        sinks.append(("hf", hf))
    return CompositeTrackingStore(primary, sinks=sinks, pending_path=runs_dir / DEFAULT_SINKS_PENDING_FILE)


def default_services(tracking_config: TrackingConfig | None = None) -> Services:
    primary = default_store()
    runs_dir = Path(os.environ.get("GX_RUNS_DIR", "runs"))
    hub = HuggingFaceAdapter(hf_token())
    store = build_composite_store(primary, runs_dir, hub, tracking_config)

    def tracking(module: str, run_id: str | None = None) -> Tracking:
        return Tracker(module, store, run_id)

    return Services(tracking, store, hub, LocalStorage(), LocalRuntime(), Path.cwd(), runs_dir)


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
