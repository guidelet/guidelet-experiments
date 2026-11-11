"""TensorBoard scalar sink writing event files under <runs_dir>/<run_id>/runs/."""

import struct
from pathlib import Path

from tensorboardX import SummaryWriter
from tensorboardX.proto import event_pb2

from gx.ports import Metrics


class TensorBoardSink:
    """Write scalar metrics to TensorBoard event files.

    Step convention:
    Each metric key maintains its own monotonic integer step counter starting at 0
    within a run (`step = 0, 1, 2, ...` on successive `metrics()` calls that include
    that key).
    """

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir
        self._steps: dict[tuple[str, str], int] = {}
        self._writers: dict[str, SummaryWriter] = {}

    def log_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id / "runs"

    def _writer(self, run_id: str) -> SummaryWriter:
        writer = self._writers.get(run_id)
        if writer is None:
            target = self.log_dir(run_id)
            target.mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(logdir=str(target))
            self._writers[run_id] = writer
        return writer

    def params(self, run_id: str, values: dict[str, str]) -> None:
        return None

    def metrics(self, run_id: str, values: Metrics) -> None:
        writer = self._writer(run_id)
        for key, value in sorted(values.items()):
            step = self._steps.get((run_id, key), 0)
            writer.add_scalar(key, float(value), global_step=step)
            self._steps[(run_id, key)] = step + 1
        writer.flush()

    def tag(self, run_id: str, key: str, value: str) -> None:
        return None

    def artifact(self, run_id: str, path: Path) -> None:
        return None

    def terminate(self, run_id: str, failed: bool = False) -> None:
        writer = self._writers.pop(run_id, None)
        if writer is not None:
            writer.flush()
            writer.close()


def read_scalars(log_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """Read `(step, value)` scalar series from all TensorBoard event files in `log_dir`."""
    series: dict[str, list[tuple[int, float]]] = {}
    for path in sorted(log_dir.glob("events.out.tfevents.*")):
        data = path.read_bytes()
        offset = 0
        while offset < len(data):
            (length,) = struct.unpack("<Q", data[offset : offset + 8])
            offset += 12
            event = event_pb2.Event.FromString(data[offset : offset + length])
            offset += length + 4
            for item in event.summary.value:
                series.setdefault(str(item.tag), []).append(
                    (int(event.step), float(item.simple_value))
                )
    return series
