"""Executed inside a networkless, unprivileged, memory/CPU-limited container."""

import json
import math
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run(payload):
    def limits():
        resource.setrlimit(
            resource.RLIMIT_CPU, (math.ceil(payload["seconds"]), math.ceil(payload["seconds"]) + 1)
        )
        memory = payload["memory_mb"] * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        resource.setrlimit(
            resource.RLIMIT_FSIZE, (payload["output_bytes"], payload["output_bytes"])
        )
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    command = ["/work/main"] if payload["language"] == "cpp" else ["python3", "-I", "/work/main.py"]
    for index, test in enumerate(payload["tests"]):
        with tempfile.TemporaryDirectory(dir="/tmp") as temp:
            root = Path(temp)
            (root / "input").write_text(test["input"])
            with (root / "input").open("rb") as inp, (root / "output").open("wb") as out:
                process = subprocess.Popen(
                    command,
                    stdin=inp,
                    stdout=out,
                    stderr=subprocess.DEVNULL,
                    cwd=root,
                    start_new_session=True,
                    preexec_fn=limits,  # noqa: PLW1509 -- this container process is single-threaded
                )
                start = time.monotonic()
                verdict = None
                try:
                    process.wait(timeout=payload["seconds"])
                except subprocess.TimeoutExpired:
                    verdict = "TLE"
                finally:
                    # Kill descendants too, even after a parent exits successfully.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                if verdict is None and process.returncode:
                    verdict = "TLE" if process.returncode == -signal.SIGXCPU else "RE"
                actual = (root / "output").read_text(errors="replace")
                if (
                    verdict is None
                    and actual.replace("\r\n", "\n").split()
                    != test["output"].replace("\r\n", "\n").split()
                ):
                    verdict = "WA"
                if verdict:
                    return {
                        "verdict": verdict,
                        "failing_index": index,
                        "actual": actual[:4096],
                        "seconds": time.monotonic() - start,
                    }
    return {"verdict": "AC"}


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin))))
