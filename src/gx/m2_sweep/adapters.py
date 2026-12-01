import logging
import socket
import subprocess
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import httpx
from pydantic import Field, PositiveFloat

from gx.hintdata.teacher.adapters import ChatResponse
from gx.validation import StrictModel

from .plan import Candidate, Sampling
from .runner import Completion, ContextOverflow, Generator, GpuBusy, ModelFailure

logger = logging.getLogger(__name__)


class ServingConfig(StrictModel):
    host: str
    port: int = Field(ge=1, le=65535)
    executable: str
    environment_file: str
    startup_timeout_seconds: PositiveFloat
    request_timeout_seconds: PositiveFloat
    gpu_sample_seconds: PositiveFloat
    gpu_wait_seconds: PositiveFloat = 600
    allowed_compute_processes: list[str] = Field(
        default_factory=lambda: [
            "/usr/libexec/gnome-remote-desktop-daemon",
            "/mnt/thanhkhoi/catbreed-id/.venv/bin/python",
        ]
    )


class VllmSession:
    def __init__(
        self,
        candidate: Candidate,
        http: httpx.Client,
        startup: float,
        samples: list[int],
    ) -> None:
        self.candidate = candidate
        self.http = http
        self.load_seconds = startup
        self.samples = samples

    @property
    def peak_vram_mib(self) -> int:
        return max(self.samples)

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        sampling: Sampling,
        seed: int,
        limit: int,
    ) -> Completion:
        try:
            return self._complete(messages, sampling, seed, limit)
        except (httpx.HTTPError, ValueError) as exc:
            raise ModelFailure("generation", str(exc)) from exc

    def _complete(
        self,
        messages: Sequence[dict[str, str]],
        sampling: Sampling,
        seed: int,
        limit: int,
    ) -> Completion:
        start = time.monotonic()
        if self.candidate.dynamic_context_budget:
            response = self.http.post(
                "/tokenize",
                json={
                    "model": self.candidate.model_id,
                    "messages": list(messages),
                    "add_generation_prompt": True,
                    "chat_template_kwargs": self.candidate.chat_template_kwargs,
                },
            )
            response.raise_for_status()
            remaining = self.candidate.max_model_len - int(response.json()["count"]) - 16
            if remaining < 256:
                raise ContextOverflow("Fewer than 256 tokens available after context reserve")
            limit = min(limit, remaining)
        response = self.http.post(
            "/v1/chat/completions",
            json={
                "model": self.candidate.model_id,
                "messages": list(messages),
                **sampling.model_dump(),
                "seed": seed,
                "max_tokens": limit,
                "chat_template_kwargs": self.candidate.chat_template_kwargs,
            },
        )
        response.raise_for_status()
        reply = ChatResponse.model_validate_json(response.content, strict=True)
        if reply.model != self.candidate.model_id or len(reply.choices) != 1:
            raise ValueError("Unexpected vLLM model or number of choices")
        message = reply.choices[0].message
        return Completion(
            message.content or "",
            "",
            time.monotonic() - start,
            reply.usage.completion_tokens,
            reply.choices[0].finish_reason == "length",
        )


def gpu_memory_mib() -> int:
    value = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return int(value.strip())


def journal_tail(unit: str) -> str:
    result = subprocess.run(
        ["journalctl", "--user", "-u", unit, "-n", "24", "--no-pager", "-o", "cat"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout[-6000:]


def foreign_gpu(config: ServingConfig) -> list[str]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return [
        line
        for line in output.splitlines()
        if len(line.split(",")) == 3
        and line.split(",")[1].strip() not in config.allowed_compute_processes
    ]


class SystemdVllm:
    def __init__(self, config: ServingConfig, api_key: str) -> None:
        self.config = config
        self.api_key = api_key

    @contextmanager
    def open(self, candidate: Candidate) -> Iterator[Generator]:
        config = self.config
        unit = f"gx-m2-sweep-{uuid4().hex}.service"
        deadline = time.monotonic() + config.gpu_wait_seconds
        while blocked := foreign_gpu(config):
            if time.monotonic() >= deadline:
                message = "Foreign GPU compute processes still active: " + "; ".join(blocked)
                logger.warning(message)
                raise GpuBusy("gpu_preflight", message)
            time.sleep(min(5, max(0, deadline - time.monotonic())))
        env_file = Path(config.environment_file).expanduser().resolve(strict=True)
        try:
            with socket.socket() as port:
                port.bind((config.host, config.port))
        except OSError as exc:
            raise ModelFailure("bind", str(exc)) from exc
        samples = [gpu_memory_mib()]
        stop = Event()
        sample_errors: list[Exception] = []

        def sample() -> None:
            try:
                while not stop.wait(config.gpu_sample_seconds):
                    samples.append(gpu_memory_mib())
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                sample_errors.append(exc)

        monitor = Thread(target=sample)
        start = time.monotonic()
        try:
            subprocess.run(
                [
                    "systemd-run",
                    "--user",
                    "--collect",
                    f"--unit={unit}",
                    f"--property=EnvironmentFile={env_file}",
                    "--setenv=HF_HUB_OFFLINE=1",
                    config.executable,
                    "serve",
                    candidate.model_id,
                    "--revision",
                    candidate.revision,
                    "--served-model-name",
                    candidate.model_id,
                    "--host",
                    config.host,
                    "--port",
                    str(config.port),
                    "--generation-config",
                    "vllm",
                    "--max-model-len",
                    str(candidate.max_model_len),
                    "--dtype",
                    "bfloat16",
                    *(
                        ["--quantization", "fp8"]
                        if candidate.serving == "fp8-marlin"
                        else (
                            ["--quantization", "compressed-tensors"]
                            if candidate.serving == "fp8-compressed-tensors"
                            else []
                        )
                    ),
                    "--max-num-seqs",
                    "1",
                    "--gpu-memory-utilization",
                    str(candidate.gpu_memory_utilization),
                ],
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ModelFailure("unit_start", str(exc), journal_tail(unit)) from exc
        monitor.start()
        try:
            with httpx.Client(
                base_url=f"http://{config.host}:{config.port}",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=config.request_timeout_seconds,
                trust_env=False,
            ) as http:
                try:
                    self._wait(
                        unit, http, start + config.startup_timeout_seconds, candidate.model_id
                    )
                except (RuntimeError, OSError, httpx.HTTPError, ValueError) as exc:
                    raise ModelFailure("startup", str(exc), journal_tail(unit)) from exc
                try:
                    yield VllmSession(candidate, http, time.monotonic() - start, samples)
                except ModelFailure as exc:
                    raise ModelFailure(exc.stage, str(exc), journal_tail(unit)) from exc
        finally:
            stop.set()
            monitor.join()
            stopped = subprocess.run(
                ["systemctl", "--user", "stop", unit],
                check=False,
                capture_output=True,
                text=True,
            )
            if stopped.returncode not in (0, 5):
                logger.warning("Could not stop %s: %s", unit, stopped.stderr.strip())
        if sample_errors:
            raise ModelFailure(
                "telemetry", "Lost GPU memory telemetry", journal_tail(unit)
            ) from sample_errors[0]

    def _wait(self, unit: str, http: httpx.Client, deadline: float, model_id: str) -> None:
        while time.monotonic() < deadline:
            if subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", unit],
                check=False,
            ).returncode:
                raise RuntimeError(f"vLLM unit exited before readiness: {unit}")
            try:
                if http.get("/health", timeout=2).status_code == 200:
                    response = http.get("/v1/models", timeout=2)
                    response.raise_for_status()
                    if [item["id"] for item in response.json()["data"]] != [model_id]:
                        raise RuntimeError("vLLM readiness returned a different model")
                    return
            except httpx.RequestError:
                pass
            time.sleep(1)
        raise TimeoutError(f"vLLM readiness timed out: {unit}")
