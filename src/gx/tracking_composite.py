"""Composite TrackingStore: MLflow primary store + non-blocking secondary sinks with retry queue."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path

from gx.ports import Clock, Json, Metrics, RunRecord, TrackingSink, TrackingStore

logger = logging.getLogger(__name__)
DEFAULT_SINKS_PENDING_FILE = "tracking_sinks_pending.json"


class CompositeTrackingStore:
    """Delegate reads/writes to the primary store and fan-out writes to secondary sinks."""

    def __init__(
        self,
        primary: TrackingStore,
        sinks: Sequence[tuple[str, TrackingSink]] = (),
        pending_path: Path | None = None,
        clock: Clock | None = None,
    ) -> None:
        if clock is None:
            from gx.composition import default_clock

            clock = default_clock()
        self.primary = primary
        self.sinks: tuple[tuple[str, TrackingSink], ...] = tuple(sinks)
        self.pending_path = pending_path
        self.clock = clock

    def create(self, module: str, tags: dict[str, str]) -> RunRecord:
        return self.primary.create(module, tags)

    def get(self, run_id: str) -> RunRecord:
        return self.primary.get(run_id)

    def list_runs(self) -> list[RunRecord]:
        return self.primary.list_runs()

    def metadata(self, run_id: str) -> Json:
        return self.primary.metadata(run_id)

    def params(self, run_id: str, values: dict[str, str]) -> None:
        self.primary.params(run_id, values)
        self._fan_out("params", run_id, {"values": dict(values)})

    def metrics(self, run_id: str, values: Metrics) -> None:
        self.primary.metrics(run_id, values)
        self._fan_out("metrics", run_id, {"values": {k: float(v) for k, v in values.items()}})

    def tag(self, run_id: str, key: str, value: str) -> None:
        self.primary.tag(run_id, key, value)
        self._fan_out("tag", run_id, {"key": key, "value": value})

    def artifact(self, run_id: str, path: Path) -> None:
        self.primary.artifact(run_id, path)
        self._fan_out("artifact", run_id, {"path": str(path)})

    def terminate(self, run_id: str, failed: bool = False) -> None:
        self.primary.terminate(run_id, failed)
        self._fan_out("terminate", run_id, {"failed": bool(failed)})

    def read_pending(self) -> list[Json]:
        if self.pending_path is None or not self.pending_path.exists():
            return []
        try:
            raw = json.loads(self.pending_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
                raise ValueError("Pending queue must be a JSON list of objects")
            data: list[Json] = raw
            return data
        except (OSError, ValueError) as error:
            stamp = int(self.clock.now().timestamp() * 1000)
            corrupt = self.pending_path.with_name(f"{self.pending_path.stem}.corrupt-{stamp}.json")
            logger.warning(
                "Corrupt pending tracking file %s (%s); renaming to %s",
                self.pending_path.name, type(error).__name__, corrupt.name,
            )
            try:
                self.pending_path.replace(corrupt)
            except OSError as rename_error:
                logger.warning("Could not rename corrupt pending file (%s)", type(rename_error).__name__)
            return []

    def _write_pending(self, items: list[Json]) -> None:
        if self.pending_path is None:
            return
        try:
            self.pending_path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.pending_path.with_suffix(".tmp")
            temp.write_text(json.dumps(items, indent=2, sort_keys=True), encoding="utf-8")
            temp.replace(self.pending_path)
        except OSError as error:
            logger.warning("Failed writing pending tracking file (%s)", type(error).__name__)

    def flush_pending(self) -> int:
        pending = self.read_pending()
        if not pending:
            return 0
        sink_map = dict(self.sinks)
        remaining: list[Json] = []
        for item in pending:
            sink_name = str(item.get("sink", ""))
            sink = sink_map.get(sink_name)
            if sink is None:
                remaining.append(item)
                continue
            try:
                _apply_sink_op(sink, str(item["op"]), str(item["run_id"]), item["payload"])
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                logger.warning(
                    "Secondary tracking sink '%s' failed replaying %s for run %s (%s)",
                    sink_name, item.get("op"), item.get("run_id"), type(error).__name__,
                )
                remaining.append({**item, "error": type(error).__name__})
        self._write_pending(remaining)
        return len(remaining)

    def _fan_out(self, op: str, run_id: str, payload: Json) -> None:
        if not self.sinks:
            return
        self.flush_pending()
        new_failures: list[Json] = []
        for sink_name, sink in self.sinks:
            try:
                _apply_sink_op(sink, op, run_id, payload)
            except (OSError, RuntimeError, ValueError) as error:
                logger.warning(
                    "Secondary tracking sink '%s' failed on %s for run %s (%s)",
                    sink_name, op, run_id, type(error).__name__,
                )
                new_failures.append(
                    {"sink": sink_name, "op": op, "run_id": run_id, "payload": payload, "error": type(error).__name__}
                )
        if new_failures:
            self._write_pending(self.read_pending() + new_failures)


def _apply_sink_op(sink: TrackingSink, op: str, run_id: str, payload: Json) -> None:
    if op == "params":
        sink.params(run_id, dict(payload["values"]))
    elif op == "metrics":
        sink.metrics(run_id, {k: float(v) for k, v in payload["values"].items()})
    elif op == "tag":
        sink.tag(run_id, str(payload["key"]), str(payload["value"]))
    elif op == "artifact":
        sink.artifact(run_id, Path(str(payload["path"])))
    elif op == "terminate":
        sink.terminate(run_id, bool(payload["failed"]))
    else:
        raise ValueError(f"Unknown tracking sink operation: {op}")
