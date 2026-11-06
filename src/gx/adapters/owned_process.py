"""Stop only a process group created by this serving adapter."""

import subprocess
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from typing import Protocol


class OwnedProcess(Protocol):
    pid: int

    def wait(self, timeout: float | None = None) -> int: ...


def stop_owned_process(
    process: OwnedProcess,
    protected: AbstractSet[int],
    terminate: Callable[[int], None],
    kill: Callable[[int], None],
) -> None:
    if process.pid in protected:
        raise RuntimeError("Refusing to signal a pre-existing GPU process")
    try:
        terminate(process.pid)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        kill(process.pid)
        process.wait()
