"""Own only the vLLM process started for this model; never stop other GPU jobs."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import IO

from gx.adapters.baseline import VllmInference
from gx.adapters.owned_process import stop_owned_process
from gx.baseline.types import Completion, Generation, ModelFailure
from gx.gpu import GpuSnapshot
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
        before_load: Callable[[], GpuSnapshot] | None = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        self.resolved, self.base, self.adapter = resolved, base, adapter
        self.session_id = uuid.uuid4().hex
        self._log_paths: list[Path] = []
        self.folder, self.serving, self.quantization = folder, serving, quantization
        self.before_load = before_load
        self.host = host
        self.port = port
        self.env_overrides = dict(env_overrides) if env_overrides else {}
        self._protected_pids: set[int] = set()
        self._start_gpu_snapshot: GpuSnapshot | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.log: IO[bytes] | None = None
        self.peak_mib = 0.0
        self.attempt = 0
        self.stopped = threading.Event()
        self.monitor = threading.Thread(target=self._sample, daemon=True)
        self.monitor.start()

    @property
    def start_gpu_snapshot(self) -> GpuSnapshot | None:
        return self._start_gpu_snapshot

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
        process = self.process
        if process is None:
            return
        owned = subprocess.check_output(
            ["ps", "--sid", str(process.pid), "-o", "pid="], text=True, timeout=5
        )
        owned_pids = {int(pid) for pid in owned.split()}
        value = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        self.peak_mib = max(self.peak_mib, own_vram_mib(value, owned_pids))

    def _sample(self) -> None:
        while not self.stopped.is_set():
            try:
                self._sample_once()
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stopped.wait(0.2)

    def _assert_port_available(self) -> None:
        # An existing listener is a real infrastructure conflict, never something to kill.
        import socket

        with socket.socket() as probe:
            if probe.connect_ex((self.host, self.port)) == 0:
                raise RuntimeError(f"Port {self.port} is already occupied; refusing to reuse/stop it")

    def _record_before_load(self) -> None:
        if self.before_load is None:
            return
        snapshot = self.before_load()
        if self._start_gpu_snapshot is None:
            self._start_gpu_snapshot = snapshot
        self._protected_pids.update((*snapshot.compute_pids, *snapshot.watched_alive_pids))
        event = self.folder / f"gpu-load-attempt-{self.attempt}.json"
        event.write_text(
            json.dumps(
                {
                    "gpu_free_mib": snapshot.free_mib,
                    "existing_compute_pids": snapshot.compute_pids,
                }
            ),
            encoding="utf-8",
        )
        self._log_paths.append(event)

    def _build_vllm_args(self) -> list[str]:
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
            self.host,
            "--port",
            str(self.port),
            "--generation-config",
            "vllm",
            "--max-model-len",
            str(self.serving.get("max_model_len", 32768)),
            "--gpu-memory-utilization",
            str(self.serving.get("gpu_memory_utilization", 0.9)),
            "--max-num-seqs",
            str(self.serving.get("max_num_seqs", 1)),
            "--disable-log-stats",
        ]
        if self.quantization != "none":
            args += ["--quantization", self.quantization]
            if self.quantization == "bitsandbytes":
                args += ["--load-format", "bitsandbytes"]
        if self.adapter:
            args += [
                "--enable-lora",
                "--max-lora-rank",
                str(self.resolved["lora_rank"]),
                "--lora-modules",
                f"{self.resolved['repo']}={self.adapter}",
            ]
        return args

    def _start(self) -> None:
        self._assert_port_available()
        self.attempt += 1
        self._record_before_load()
        args = self._build_vllm_args()
        path = self.folder / f"vllm-attempt-{self.attempt}.log"
        self.log = path.open("xb")
        self._log_paths.append(path)
        self.process = subprocess.Popen(
            args,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=serving_process_env(self.serving, dict(os.environ), self.env_overrides),
        )
        try:
            self._wait_until_healthy(time.monotonic() + 1800)
        except BaseException:
            self._stop_server()
            raise

    def _wait_until_healthy(self, deadline: float) -> None:
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                kind = self.failure_kind()
                self._stop_server()
                raise ModelFailure(
                    f"{kind}: vLLM exited loading model; see vllm-attempt-{self.attempt}.log"
                )
            try:
                with urllib.request.urlopen(
                    f"http://{self.host}:{self.port}/health", timeout=2
                ) as response:
                    if response.status == 200:
                        return
            except OSError:
                time.sleep(1)
        self._stop_server()
        raise ModelFailure("vLLM model load exceeded 1800 seconds")

    def generate(self, prompt: str, settings: Generation) -> Completion:
        try:
            if self.process is None:
                self._start()
            return replace(
                VllmInference(str(self.resolved["repo"]), self.host, self.port).generate(
                    prompt, settings
                ),
                peak_vram_mib=self.peak_mib,
            )
        except (OSError, ValueError, ModelFailure) as error:
            kind = self.failure_kind()
            self._stop_server()
            message = str(error)
            raise ModelFailure(
                message if message.startswith(f"{kind}:") else f"{kind}: {message}"
            ) from error

    def failure_kind(self) -> str:
        logs = [path for path in self._log_paths if path.suffix == ".log"]
        if not logs:
            return "MODEL_FAILURE"
        if self.log:
            self.log.flush()
        with logs[-1].open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 65536))
            return classify_failure(stream.read().decode("utf-8", errors="replace"))

    def _stop_server(self) -> None:
        if self.process is not None:
            if sys.platform == "win32":
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            else:
                stop_owned_process(
                    self.process,
                    self._protected_pids,
                    lambda pid: os.killpg(pid, signal.SIGTERM),
                    lambda pid: os.killpg(pid, signal.SIGKILL),
                )
            self.process = None
        if self.log:
            self.log.close()
            self.log = None

    def start(self) -> None:
        if self.process is None:
            self._start()

    def stop(self) -> None:
        self._stop_server()

    def close(self) -> None:
        self.stop()
        self.stopped.set()
        self.monitor.join(timeout=6)


def own_vram_mib(output: str, owned_pids: set[int]) -> float:
    total = 0.0
    for line in output.splitlines():
        pid, memory = line.split(",")
        if int(pid.strip()) in owned_pids:
            total += float(memory.strip())
    return total


def classify_failure(log: str) -> str:
    message = log.lower()
    if "out of memory" in message or "outofmemoryerror" in message:
        return "GPU_OOM"
    if ("kv cache" in message or "cache blocks" in message) and any(
        term in message
        for term in [
            "insufficient",
            "not enough",
            "no available",
            "larger than",
            "cannot fit",
            "maximum number of tokens",
        ]
    ):
        return "KV_CACHE_INSUFFICIENT"
    return "MODEL_FAILURE"


def serving_process_env(
    serving: Json,
    inherited: dict[str, str],
    env_overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    child = dict(inherited)
    if env_overrides:
        child.update(env_overrides)
    if serving.get("sampler_backend") == "pytorch":
        child["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    return child
