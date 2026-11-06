"""Read-only memory/PID metadata. No signals, resets or foreign file access."""

import subprocess
import time

from gx.adapters.commands import SubprocessRunner
from gx.gpu import GpuSnapshot
from gx.ports import CommandRunner


class NvidiaGpuMonitor:
    def __init__(self, commands: CommandRunner | None = None) -> None:
        self.commands = commands or SubprocessRunner()

    def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
        query = self.commands.output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ]
        )
        rows = [line.split(",") for line in query.strip().splitlines()]
        if len(rows) != 1 or len(rows[0]) != 3 or "A6000" not in rows[0][0]:
            raise RuntimeError("Expected exactly one RTX A6000")
        name, total, free = rows[0]
        pids = self.commands.output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ]
        )
        alive: tuple[int, ...] = ()
        if watch_pids:
            # PID liveness only; never kill(pid, 0), process arguments/cwd, or
            # the fine-tune directory. This also covers CPU/checkpoint phases.
            try:
                watched = self.commands.output(
                    ["ps", "-p", ",".join(str(pid) for pid in watch_pids), "-o", "pid="]
                )
            except subprocess.CalledProcessError as error:
                if error.returncode != 1:
                    raise
                watched = ""
            alive = tuple(int(pid) for pid in watched.split())
        return GpuSnapshot(
            name.strip(),
            float(total),
            float(free),
            tuple(int(pid.strip()) for pid in pids.splitlines() if pid.strip()),
            alive,
        )


class SystemSleeper:
    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)
