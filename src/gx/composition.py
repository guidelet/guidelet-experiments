"""Composition root: choose production adapters only at the application boundary."""

import os
from pathlib import Path

from gx.adapters.huggingface import HuggingFaceAdapter
from gx.adapters.mlflow import MlflowTrackingStore
from gx.adapters.runtime import LocalRuntime
from gx.adapters.storage import LocalStorage
from gx.hub import hf_token
from gx.ports import Tracking
from gx.run import Services
from gx.tracking import Tracker


def default_hub() -> HuggingFaceAdapter:
    return HuggingFaceAdapter(hf_token())


def default_store() -> MlflowTrackingStore:
    return MlflowTrackingStore(os.environ["MLFLOW_TRACKING_URI"])


def default_services() -> Services:
    store = default_store()

    def tracking(module: str, run_id: str | None = None) -> Tracking:
        return Tracker(module, store, run_id)

    return Services(
        tracking,
        store,
        HuggingFaceAdapter(hf_token()),
        LocalStorage(),
        LocalRuntime(),
        Path.cwd(),
        Path(os.environ.get("GX_RUNS_DIR", "runs")),
    )
