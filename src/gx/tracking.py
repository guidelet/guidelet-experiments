"""Application tracking facade, backed by the TrackingStore port."""

import json
from pathlib import Path

from gx.ports import Json, Metrics, TrackingStore


def flatten(value: Json, prefix: str = "") -> dict[str, str]:
    result: dict[str, str] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten(item, name))
        else:
            result[name] = json.dumps(item, sort_keys=True) if not isinstance(item, str) else item
    return result


class Tracker:
    def __init__(self, module: str, store: TrackingStore, run_id: str | None = None) -> None:
        self.store = store
        self.run = store.get(run_id) if run_id else store.create(module, {})
        self.run_id = self.run.run_id

    def lineage(self, meta: Json, directory: Path) -> None:
        self.store.params(self.run_id, {k: v[:5900] for k, v in flatten(meta).items()})
        self.store.tag(self.run_id, "dirty", str(meta["dirty"]).lower())
        self.store.tag(self.run_id, "gx_run_id", directory.name)
        self.store.artifact(self.run_id, directory / "run_meta.json")

    def metrics(self, values: Metrics) -> None:
        self.store.metrics(self.run_id, values)

    def artifact(self, path: Path) -> None:
        self.store.artifact(self.run_id, path)

    def hub_url(self, url: str) -> None:
        self.store.tag(self.run_id, "hf_url", url)

    def finish(self, failed: bool = False) -> None:
        self.store.terminate(self.run_id, failed)
