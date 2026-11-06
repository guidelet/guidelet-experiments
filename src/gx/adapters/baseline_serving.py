"""Own only the vLLM process started for this model; never stop other GPU jobs."""

import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from dataclasses import replace
from pathlib import Path
from typing import IO

from gx.adapters.baseline import VllmInference
from gx.baseline.types import Completion, Generation, ModelFailure
from gx.ports import Json


class ManagedVllm:
    def __init__(
        self,
        resolved: Json,
        base: Path,
        adapter: Path | None,
        folder: Path,
        serving: Json,
        quantization: str,
    ) -> None:
        self.resolved, self.base, self.adapter = resolved, base, adapter
        self.session_id = uuid.uuid4().hex
        self._log_paths: list[Path] = []
        self.folder, self.serving, self.quantization = folder, serving, quantization
        self.process: subprocess.Popen[bytes] | None = None
        self.log: IO[bytes] | None = None
        self.peak_mib = 0.0
        self.attempt = 0
        self.stopped = threading.Event()
        self.monitor = threading.Thread(target=self._sample, daemon=True)
        self.monitor.start()

    @property
    def server_pid(self) -> int | None:
        if self.process is not None and self.process.poll() is None:
            return self.process.pid
        return None

    @property
    def log_paths(self) -> tuple[Path, ...]:
        return tuple(self._log_paths)

    def begin_phase(self, folder: Path) -> None:
        self.folder = folder
        # A reused server retains its process/weights, but VRAM is measured anew
        # for this module. Capture resident memory even before the first request.
        self.peak_mib = 0.0
        if self.server_pid is not None:
            self._sample_once()

    def _sample_once(self) -> None:
        value = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        self.peak_mib = max(self.peak_mib, float(value.strip()))

    def _sample(self) -> None:
        while not self.stopped.is_set():
            try:
                self._sample_once()
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stopped.wait(0.2)

    def _start(self) -> None:
        # An existing listener is a real infrastructure conflict, never something to kill.
        import socket

        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", 8765)) == 0:
                raise RuntimeError("Port 8765 is already occupied; refusing to reuse/stop it")
        self.attempt += 1
        python = Path(
            os.environ.get(
                "GX_BASELINE_SERVING_PYTHON", str(Path.cwd() / "serving/.venv/bin/python")
            )
        )
        args = [
            str(python),
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(self.base),
            "--served-model-name",
            "baseline-base" if self.adapter else self.resolved["repo"],
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--generation-config",
            "vllm",
            "--max-model-len",
            str(self.serving.get("max_model_len", 32768)),
            "--gpu-memory-utilization",
            str(self.serving.get("gpu_memory_utilization", 0.9)),
            "--max-num-seqs",
            "1",
            "--disable-log-stats",
        ]
        if self.quantization != "none":
            args += ["--quantization", self.quantization, "--load-format", self.quantization]
        if self.adapter:
            args += [
                "--enable-lora",
                "--max-lora-rank",
                str(self.resolved["lora_rank"]),
                "--lora-modules",
                f"{self.resolved['repo']}={self.adapter}",
            ]
        path = self.folder / f"vllm-attempt-{self.attempt}.log"
        self.log = path.open("xb")
        self._log_paths.append(path)
        self.process = subprocess.Popen(
            args, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ModelFailure(
                    f"vLLM exited loading model; see vllm-attempt-{self.attempt}.log"
                )
            try:
                with urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except OSError:
                time.sleep(1)
        raise ModelFailure("vLLM model load exceeded 1800 seconds")

    def generate(self, prompt: str, settings: Generation) -> Completion:
        try:
            if self.process is None:
                self._start()
            return replace(
                VllmInference(str(self.resolved["repo"])).generate(prompt, settings),
                peak_vram_mib=self.peak_mib,
            )
        except (OSError, ValueError, ModelFailure) as error:
            self._stop_server()
            raise ModelFailure(str(error)) from error

    def _stop_server(self) -> None:
        if sys.platform == "win32":
            raise RuntimeError("vLLM serving runs only on A6000 Linux")
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            self.process = None
        if self.log:
            self.log.close()
            self.log = None

    def close(self) -> None:
        self._stop_server()
        self.stopped.set()
        self.monitor.join(timeout=6)
