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
        ("hint", "google/gemma-4-E4B-it"),
        ("hint", "ebrahimzaher/qwen_adaptive_tutor"),
        ("hint", "AndreiSobo/pact-qwen-tutor"),
        ("codegen", "Qwen/Qwen3.5-9B"),
        ("codegen", "nvidia/OpenCodeReasoning-Nemotron-1.1-14B"),
        ("codegen", "agentica-org/DeepCoder-14B-Preview"),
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


def test_smoke_reuses_one_frozen_response_instead_of_adding_a_sample() -> None:
    from gx.baseline.serving import SmokeInference

    session = FakeSession([], 1)
    smoke = SmokeInference(session)
    settings = Generation(temperature=0.6, max_tokens=16384)
    first = smoke.prime("frozen-first", settings)
    session.close()
    assert smoke.generate("frozen-first", settings) is first
    with pytest.raises(AssertionError):
        smoke.generate("second", settings)


def test_smoke_refuses_a_different_evaluation_prompt() -> None:
    from gx.baseline.serving import SmokeInference

    smoke = SmokeInference(FakeSession([], 1))
    settings = Generation(temperature=0.6, max_tokens=16384)
    smoke.prime("first", settings)
    with pytest.raises(RuntimeError, match="differs"):
        smoke.generate("changed", settings)


def test_resume_preserves_frozen_revisions_and_rejects_changed_source() -> None:
    from gx.baseline.queue import resume_datasets

    config = QueueConfig.model_validate(
        yaml.safe_load(Path("configs/baseline/queue.yaml").read_text(encoding="utf-8"))
    )
    source = {
        "seed": 42,
        "problem_source": "open-r1/codeforces",
        "submission_source": "open-r1/codeforces-submissions",
        "problem_revision": config.source_revisions["open-r1/codeforces"],
        "submission_revision": config.source_revisions["open-r1/codeforces-submissions"],
    }
    previous: Json = {
        "datasets": {
            "source": source,
            "codegen": {"revision": "a" * 40},
            "hint": {"revision": "b" * 40},
        }
    }
    assert resume_datasets(previous, config) is previous["datasets"]
    config.source_revisions["open-r1/codeforces"] = "c" * 40
    with pytest.raises(ValueError, match="revision differs"):
        resume_datasets(previous, config)


def test_vllm_and_queue_config_defaults_preserved(tmp_path: Path) -> None:
    from gx.adapters.baseline import VllmInference
    from gx.adapters.baseline_serving import ManagedVllm
    from gx.ops import OpsConfig

    client = VllmInference("fake/model")
    assert (client.host, client.port) == ("127.0.0.1", 8765)
    custom_client = VllmInference("fake/model", host="127.0.0.2", port=9000)
    assert (custom_client.host, custom_client.port) == ("127.0.0.2", 9000)

    managed = ManagedVllm(
        {"repo": "fake/model", "revision": "a" * 40},
        tmp_path,
        None,
        tmp_path,
        {},
        "none",
    )
    try:
        assert (managed.host, managed.port) == ("127.0.0.1", 8765)
    finally:
        managed.stopped.set()
        managed.monitor.join(timeout=2)

    raw = yaml.safe_load(Path("configs/baseline/queue.yaml").read_text(encoding="utf-8"))
    parsed = QueueConfig.model_validate(raw)
    assert parsed.storage_root == "/mnt/thanhkhoi/gx-baseline"
    without_root = {k: v for k, v in raw.items() if k != "storage_root"}
    assert QueueConfig.model_validate(without_root).storage_root == "/mnt/thanhkhoi/gx-baseline"

    ops_cfg = OpsConfig()
    assert ops_cfg.mlflow_ui_uri == "http://127.0.0.1:5000"
    assert ops_cfg.hf_home == str(Path.home() / "gx/data/huggingface")
