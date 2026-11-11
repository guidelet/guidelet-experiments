"""Hugging Face tracking sink: sync run directory, split metrics, and config to a private repo."""

import json
import logging
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

import yaml

from gx.hub import run_repo_name
from gx.ports import Hub, Json, MetadataUnavailable, Metrics, Publication, RunRecord, TrackingStore

logger = logging.getLogger(__name__)
HF_SYNC_COMMIT_TAG = "hf_tracking_commit"


MetricKindLiteral = Literal["quality", "performance"]


def split_metrics(
    values: Metrics,
    performance_keys: Iterable[str] = (),
    metric_kinds: Mapping[str, MetricKindLiteral] | None = None,
) -> tuple[Metrics, Metrics]:
    """Classify metrics into `(quality, performance)` using metric `kind` or `performance_keys`."""
    perf_set = set(performance_keys)
    if metric_kinds is not None:
        perf_set.update(k for k, kind in metric_kinds.items() if kind == "performance")
    quality: Metrics = {}
    performance: Metrics = {}
    for key, val in sorted(values.items()):
        (performance if key in perf_set else quality)[key] = float(val)
    return quality, performance


class HuggingFaceTrackingSink:
    """Sync `runs/`, `metrics/{quality,performance}.json`, `config.yaml` to `run_repo_name(module, name)`.

    Reads params/metrics/tags from `primary.get(run_id)` and config from `<runs_dir>/<run_id>/run_meta.json`,
    `primary.metadata(run_id)`, or primary params. Metric classification uses `metric_kinds` (from
    MetricRegistry passed via composition) and/or `performance_keys`.
    """

    def __init__(
        self,
        hub: Hub,
        primary: TrackingStore,
        runs_dir: Path,
        *,
        sync_every: int = 0,
        max_retries: int = 3,
        performance_keys: Iterable[str] = (),
        metric_kinds: Mapping[str, MetricKindLiteral] | None = None,
        repo_type: Literal["model", "dataset"] = "dataset",
    ) -> None:
        if sync_every < 0 or max_retries < 1:
            raise ValueError("sync_every >= 0 and max_retries >= 1 are required")
        self.hub, self.primary, self.runs_dir = hub, primary, runs_dir
        self.sync_every, self.max_retries = sync_every, max_retries
        self.performance_keys: frozenset[str] = frozenset(performance_keys)
        self.metric_kinds: dict[str, MetricKindLiteral] = (
            dict(metric_kinds) if metric_kinds is not None else {}
        )
        self.repo_type: Literal["model", "dataset"] = repo_type
        self._metric_calls: dict[str, int] = {}

    def params(self, run_id: str, values: dict[str, str]) -> None:
        return None

    def tag(self, run_id: str, key: str, value: str) -> None:
        return None

    def artifact(self, run_id: str, path: Path) -> None:
        return None

    def metrics(self, run_id: str, values: Metrics) -> None:
        count = self._metric_calls.get(run_id, 0) + 1
        self._metric_calls[run_id] = count
        if self.sync_every > 0 and count % self.sync_every == 0:
            self._sync(run_id)

    def terminate(self, run_id: str, failed: bool = False) -> None:
        self._sync(run_id)

    def _load_run_state(self, run_id: str) -> tuple[RunRecord, Json]:
        try:
            record = self.primary.get(run_id)
        except Exception as error:
            raise RuntimeError(f"Primary store run unavailable: {run_id}") from error
        local_meta = self.runs_dir / run_id / "run_meta.json"
        if local_meta.is_file():
            meta: Json = json.loads(local_meta.read_text(encoding="utf-8"))
            if isinstance(meta.get("config"), dict):
                return record, dict(meta["config"])
        try:
            stored_meta = self.primary.metadata(run_id)
            if isinstance(stored_meta.get("config"), dict):
                return record, dict(stored_meta["config"])
        except MetadataUnavailable:
            pass
        module = record.params.get("config.module") or record.tags.get("module")
        name = record.params.get("config.name")
        if not module or not name:
            raise RuntimeError(f"Run config unavailable for {run_id}; refusing empty bundle")
        return record, {"module": module, "name": name, "params": dict(record.params)}

    def _write_bundle(self, run_id: str, record: RunRecord, cfg: Json, target: Path) -> None:
        runs_target = target / "runs"
        tb_source = self.runs_dir / run_id / "runs"
        if tb_source.is_dir():
            shutil.copytree(tb_source, runs_target)
        else:
            runs_target.mkdir(parents=True, exist_ok=True)
            (runs_target / ".gitkeep").write_text("", encoding="utf-8")
        metrics_dir = target / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        quality, performance = split_metrics(
            record.metrics, self.performance_keys, self.metric_kinds
        )
        (metrics_dir / "quality.json").write_text(json.dumps(quality, indent=2, sort_keys=True), encoding="utf-8")
        (metrics_dir / "performance.json").write_text(json.dumps(performance, indent=2, sort_keys=True), encoding="utf-8")
        (target / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True, allow_unicode=True), encoding="utf-8")

    def _sync(self, run_id: str) -> None:
        record, cfg = self._load_run_state(run_id)
        repo = run_repo_name(str(cfg["module"]), str(cfg["name"]))
        branch = f"tracking-{run_id}"
        with tempfile.TemporaryDirectory(prefix="gx-hf-track-") as temp:
            bundle = Path(temp)
            self._write_bundle(run_id, record, cfg, bundle)
            last_error: Exception | None = None
            pub: Publication | None = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    pub = self.hub.sync_branch(bundle, repo, self.repo_type, branch)
                    break
                except (OSError, RuntimeError, ValueError) as error:
                    last_error = error
                    logger.warning(
                        "HF tracking sync attempt %d/%d failed for repo %s (%s)",
                        attempt, self.max_retries, repo, type(error).__name__,
                    )
            if pub is None:
                assert last_error is not None
                raise last_error
        self.primary.tag(run_id, HF_SYNC_COMMIT_TAG, pub.revision)
