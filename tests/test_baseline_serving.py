from pathlib import Path

import pytest
import yaml

from gx.baseline.queue import QueueConfig
from gx.baseline.serving import ServingSessions, compatible_neighbors, session_key
from gx.baseline.types import Completion, Generation
from gx.ports import Json


class FakeSession:
    def __init__(self, events: list[str], number: int) -> None:
        self.events, self.number = events, number
        self.session_id = f"session-{number}"
        self.closed = False
        self.phases: list[Path] = []
        self.events.append(f"load:{number}")

    @property
    def server_pid(self) -> int | None:
        return None if self.closed else 1000 + self.number

    @property
    def log_paths(self) -> tuple[Path, ...]:
        return ()

    def begin_phase(self, folder: Path) -> None:
        self.phases.append(folder)

    def generate(self, prompt: str, settings: Generation) -> Completion:
        assert not self.closed
        return Completion(prompt, 10, 0.5)

    def close(self) -> None:
        self.closed = True
        self.events.append(f"close:{self.number}")


def test_first_codegen_and_hint_share_one_process_and_close_before_next_model() -> None:
    config = QueueConfig.model_validate(
        yaml.safe_load(Path("configs/baseline/queue.yaml").read_text(encoding="utf-8"))
    )
    expected = [
        ("codegen", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        ("hint", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        ("codegen", "open-r1/OlympicCoder-7B"),
        ("hint", "Qwen/Qwen3.5-9B"),
        ("codegen", "nvidia/OpenCodeReasoning-Nemotron-1.1-14B"),
        ("codegen", "agentica-org/DeepCoder-14B-Preview"),
        ("hint", "AndreiSobo/pact-qwen-tutor"),
        ("hint", "google/gemma-4-E4B-it"),
        ("hint", "ebrahimzaher/qwen_adaptive_tutor"),
        ("codegen", "Qwen/Qwen3.5-9B"),
        ("codegen", "open-r1/OlympicCoder-32B"),
    ]
    assert [(entry.module, entry.repo) for entry in config.models] == expected
    events: list[str] = []
    made: list[FakeSession] = []

    def factory() -> FakeSession:
        session = FakeSession(events, len(made) + 1)
        made.append(session)
        return session

    pool = ServingSessions()
    observed: list[tuple[str, int | None, bool]] = []
    for i, entry in enumerate(config.models):
        resolved = {"repo": entry.repo, "revision": "a" * 40}
        session, reused = pool.acquire(session_key(entry.model_dump(), resolved), factory)
        session.begin_phase(Path(f"phase-{i + 1}"))
        observed.append((session.session_id, session.server_pid, reused))
        keep = i + 1 < len(config.models) and compatible_neighbors(
            entry.model_dump(), config.models[i + 1].model_dump()
        )
        pool.release(keep)
    pool.close()
    assert observed[0][:2] == observed[1][:2]
    assert observed[0][2] is False and observed[1][2] is True
    assert len(made) == 10
    assert made[0].phases == [Path("phase-1"), Path("phase-2")]
    assert all(session.closed for session in made)
    assert events == [event for n in range(1, 11) for event in [f"load:{n}", f"close:{n}"]]


@pytest.mark.parametrize(
    "change",
    [
        {"revision": "b" * 40},
        {"base_revision": "c" * 40},
    ],
)
def test_revision_change_prevents_reuse(change: Json) -> None:
    entry = {"backend": "vllm", "quantization": "none", "serving": {}}
    resolved = {"repo": "fake/model", "revision": "a" * 40}
    assert session_key(entry, resolved) != session_key(entry, {**resolved, **change})


def test_failed_run_closes_session_and_next_run_does_not_reuse_it() -> None:
    events: list[str] = []
    first = FakeSession(events, 1)
    second = FakeSession(events, 2)
    pool = ServingSessions()
    pool.acquire("same-model", lambda: first)
    pool.release(keep=False)
    current, reused = pool.acquire("same-model", lambda: second)
    assert current is second and not reused and first.closed
    pool.close()


@pytest.mark.parametrize(
    "change",
    [
        {"quantization": "bitsandbytes"},
        {"backend": "other"},
        {"serving": {"max_model_len": 16384}},
    ],
)
def test_serving_configuration_change_prevents_reuse(change: Json) -> None:
    entry = {"repo": "fake/model", "backend": "vllm", "quantization": "none", "serving": {}}
    resolved = {"repo": "fake/model", "revision": "a" * 40}
    assert not compatible_neighbors(entry, {**entry, **change})
    assert session_key(entry, resolved) != session_key({**entry, **change}, resolved)
