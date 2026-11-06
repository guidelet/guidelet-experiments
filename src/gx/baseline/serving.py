"""Own one serving session; compatible adjacent runs can retain its process."""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from gx.baseline.types import Completion, Generation, Inference
from gx.data import canonical_hash
from gx.ports import Json


class ServingSession(Inference, Protocol):
    session_id: str

    @property
    def server_pid(self) -> int | None: ...
    @property
    def log_paths(self) -> tuple[Path, ...]: ...
    def begin_phase(self, folder: Path) -> None: ...
    def close(self) -> None: ...


def compatible_neighbors(current: Json, following: Json) -> bool:
    # Module, prompt/generation and presentation size do not change model loading.
    return all(
        current.get(key) == following.get(key)
        for key in ["vram_budget_gb", "gpu_shared", "wait_for_pids"]
    ) and all(
        current[key] == following[key] for key in ["repo", "backend", "quantization", "serving"]
    )


def session_key(entry: Json, resolved: Json) -> str:
    return canonical_hash(
        {
            "repo": resolved["repo"],
            "revision": resolved["revision"],
            "base_repo": resolved.get("base_repo"),
            "base_revision": resolved.get("base_revision"),
            **{key: entry[key] for key in ["backend", "quantization", "serving"]},
            "gpu": {
                key: entry.get(key) for key in ["vram_budget_gb", "gpu_shared", "wait_for_pids"]
            },
        }
    )


class ServingSessions:
    def __init__(self) -> None:
        self.session: ServingSession | None = None
        self.key: str | None = None

    def acquire(
        self, key: str, factory: Callable[[], ServingSession]
    ) -> tuple[ServingSession, bool]:
        if self.session is not None and self.key == key:
            return self.session, True
        self.close()
        self.session = factory()
        self.key = key
        return self.session, False

    def can_reuse(self, key: str) -> bool:
        return self.session is not None and self.key == key and self.session.server_pid is not None

    def release(self, keep: bool) -> None:
        if not keep:
            self.close()

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
        self.session = None
        self.key = None


class SmokeInference:
    """Use the first frozen example as smoke and consume its response exactly once."""

    def __init__(self, inference: Inference) -> None:
        self.inference = inference
        self.cached: tuple[str, Generation, Completion] | None = None

    def prime(self, prompt: str, settings: Generation) -> Completion:
        response = self.inference.generate(prompt, settings)
        self.cached = (prompt, settings.model_copy(deep=True), response)
        return response

    def generate(self, prompt: str, settings: Generation) -> Completion:
        cached, self.cached = self.cached, None
        if cached is not None:
            if (prompt, settings) != cached[:2]:
                raise RuntimeError("Smoke sample differs from first evaluation sample")
            return cached[2]
        return self.inference.generate(prompt, settings)
