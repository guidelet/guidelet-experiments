"""Hugging Face tracking sink: sync run directory, split metrics, and config to a private repo."""

import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Literal

import yaml

from gx.ports import Hub, Json, Metrics, Publication, TrackingStore

logger = logging.getLogger(__name__)
HF_SYNC_COMMIT_TAG = "hf_tracking_commit"
PERFORMANCE_KEYS = ("vram", "mib", "seconds", "time", "tokens", "latency", "throughput", "speed")


def split_metrics(values: Metrics) -> tuple[Metrics, Metrics]:
    quality: Metrics = {}
    performance: Metrics = {}
    for key, val in sorted(values.items()):
        lowered = key.lower()
        is_perf = any(part in lowered for part in PERFORMANCE_KEYS)
        (performance if is_perf else quality)[key] = float(val)
    return quality, performance


class HuggingFaceTrackingSink:
    """Sync `runs/`, `metrics/{quality,performance}.json`, `config.yaml` to `guidelet/{module}-{name}`."""

    def __init__(
        self,
        hub: Hub,
        primary: TrackingStore,
        runs_dir: Path,
        *,
        sync_every: int = 1,
        max_retries: int = 3,
        repo_type: Literal["model", "dataset"] = "dataset",
    ) -> None:
        if sync_every < 0 or max_retries < 1:
            raise ValueError("sync_every >= 0 and max_retries >= 1 are required")
        self.hub, self.primary, self.runs_dir = hub, primary, runs_dir
        self.sync_every, self.max_retries = sync_every, max_retries
        self.repo_type: Literal["model", "dataset"] = repo_type
        self._params: dict[str, dict[str, str]] = {}
        self._metrics: dict[str, Metrics] = {}
        self._tags: dict[str, dict[str, str]] = {}
        self._config: dict[str, Json] = {}
        self._metric_calls: dict[str, int] = {}
        self._sync_seq: dict[str, int] = {}

    def params(self, run_id: str, values: dict[str, str]) -> None:
        self._params.setdefault(run_id, {}).update(values)

    def tag(self, run_id: str, key: str, value: str) -> None:
        self._tags.setdefault(run_id, {})[key] = value

    def artifact(self, run_id: str, path: Path) -> None:
        if path.name == "run_meta.json" and path.is_file():
            meta: Json = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(meta.get("config"), dict):
                self._config[run_id] = dict(meta["config"])

    def metrics(self, run_id: str, values: Metrics) -> None:
        self._metrics.setdefault(run_id, {}).update(values)
        count = self._metric_calls.get(run_id, 0) + 1
        self._metric_calls[run_id] = count
        if self.sync_every > 0 and count % self.sync_every == 0:
            self._sync(run_id, suffix=f"step-{count}")

    def terminate(self, run_id: str, failed: bool = False) -> None:
        self._sync(run_id, suffix="final")

    def _resolve_config(self, run_id: str) -> Json:
        if run_id in self._config:
            return self._config[run_id]
        params = self._params.get(run_id, {})
        module = params.get("config.module") or self._tags.get(run_id, {}).get("module", "unknown")
        return {"module": module, "name": params.get("config.name", "run"), "params": dict(params)}

    def _write_bundle(self, run_id: str, target: Path) -> None:
        runs_target = target / "runs"
        tb_source = self.runs_dir / run_id / "runs"
        if tb_source.is_dir():
            shutil.copytree(tb_source, runs_target)
        else:
            runs_target.mkdir(parents=True, exist_ok=True)
            (runs_target / ".gitkeep").write_text("", encoding="utf-8")
        metrics_dir = target / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        quality, performance = split_metrics(self._metrics.get(run_id, {}))
        (metrics_dir / "quality.json").write_text(json.dumps(quality, indent=2, sort_keys=True), encoding="utf-8")
        (metrics_dir / "performance.json").write_text(json.dumps(performance, indent=2, sort_keys=True), encoding="utf-8")
        cfg = self._resolve_config(run_id)
        (target / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True, allow_unicode=True), encoding="utf-8")

    def _publish_with_retry(self, folder: Path, repo: str, branch: str) -> Publication:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self.hub.publish(folder, repo, self.repo_type, branch)
            except (OSError, RuntimeError, ValueError) as error:
                last_error = error
                logger.warning(
                    "HF tracking sync attempt %d/%d failed for repo %s (%s)",
                    attempt, self.max_retries, repo, type(error).__name__,
                )
        assert last_error is not None
        raise last_error

    def _sync(self, run_id: str, suffix: str) -> None:
        seq = self._sync_seq.get(run_id, 0) + 1
        self._sync_seq[run_id] = seq
        cfg = self._resolve_config(run_id)
        repo = f"guidelet/{cfg.get('module') or 'unknown'}-{cfg.get('name') or 'run'}"
        branch = f"tracking-{run_id}-{suffix}-{seq}"
        with tempfile.TemporaryDirectory(prefix="gx-hf-track-") as temp:
            bundle = Path(temp)
            self._write_bundle(run_id, bundle)
            pub = self._publish_with_retry(bundle, repo, branch)
        self.primary.tag(run_id, HF_SYNC_COMMIT_TAG, pub.revision)
