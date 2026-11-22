import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from unittest.mock import patch

import httpx
import pytest
import yaml
from pydantic import ValidationError

from gx.hintdata.teacher.__main__ import load_config
from gx.hintdata.teacher.adapters import JsonlSink, JsonlSource, VllmClient
from gx.hintdata.teacher.generate import SampleGeneration
from gx.hintdata.teacher.job import TeacherJob
from gx.hintdata.teacher.models import AcceptedSample, FailingTest, TeacherConfig
from gx.hintdata.teacher.ports import Completion, ServerError
from gx.hintdata.teacher.prompt import TeacherPrompts

CONFIG = Path("configs/hintdata/teacher.yaml")
DIAGNOSIS = {
    "issue_id": "i1",
    "status": "supported",
    "requirement_at_risk": "range",
    "relevant_region": "line 1",
    "evidence_ids": ["E1"],
    "diagnostic_summary": "The boundary is wrong.",
}


class FakeClock:
    def __init__(self) -> None:
        self.current = datetime(2026, 11, 22, 8, tzinfo=UTC)
        self.on_sleep: Event = Event()

    def now(self) -> datetime:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)
        self.on_sleep.set()


class FakeCounter:
    def __init__(self, tokens: int) -> None:
        self.tokens = tokens

    def count(self, messages: list[dict[str, str]]) -> int:
        return self.tokens


def sample(index: int = 1) -> AcceptedSample:
    return AcceptedSample(
        sample_id=str(index),
        problem_id="1A",
        source="CODEFORCES",
        source_submission_id="42",
        language="GNU C++17",
        verdict_original="WA",
        verdict_regraded="WRONG_ANSWER",
        code="int main() {}",
        statement="Print the number.",
        failing_test=FailingTest(input="1", expected_output="2", actual_output="3"),
        references=[{"code": "private accepted solution"}],
        judge={},
        regraded_at="2026-11-22T08:00:00Z",
        selection={},
    )


class FakeLLM:
    def __init__(
        self, *, bad_level: str | None = None, on_call: Callable[[], None] | None = None
    ) -> None:
        self.bad_level = bad_level
        self.on_call = on_call
        self.calls: list[str] = []

    def complete(self, messages: list[dict[str, str]]) -> Completion:
        prompt = messages[-1]["content"]
        self.calls.append(prompt)
        assert "private accepted solution" not in json.dumps(messages)
        assert "actual_output:\n3" in prompt
        assert "GNU C++17" in messages[0]["content"]
        if self.on_call is not None:
            self.on_call()
        if "<requested_level>" not in prompt:
            return Completion(json.dumps(DIAGNOSIS), 40, 10, "stop")
        level = prompt.split("<requested_level>")[1][:2]
        content = json.dumps({"level": level, "status": "ok", "hint": "Xem lại giới hạn."})
        return Completion("bad json" if level == self.bad_level else content, 60, 10, "stop")


def test_tail_reads_only_complete_lines(tmp_path: Path) -> None:
    path = tmp_path / "accepted.jsonl"
    manifest = tmp_path / "data_manifest.json"
    source = JsonlSource(path, manifest)
    assert source.read(10) == []
    path.write_text(sample().model_dump_json(), encoding="utf-8")
    assert source.read(10) == []
    assert not source.finished()
    with path.open("a", encoding="utf-8") as file:
        file.write("\n" + sample(2).model_dump_json() + "\n")
    manifest.write_text('{"samples":', encoding="utf-8")
    assert not source.finished()
    manifest.write_text('{"status":"complete","samples":2}', encoding="utf-8")
    assert source.finished()
    assert [row.sample_id for row in source.read(10)] == ["1", "2"]
    assert source.read(10) == []


@pytest.mark.parametrize("payload", [{"status": "failed"}, {"samples": 1}])
def test_follow_waits_for_complete_manifest(tmp_path: Path, payload: dict[str, object]) -> None:
    path = tmp_path / "accepted.jsonl"
    manifest = tmp_path / "data_manifest.json"
    path.write_text(sample().model_dump_json() + "\n", encoding="utf-8")
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    source = JsonlSource(path, manifest)
    assert not source.finished()

    class ProducerClock(FakeClock):
        def sleep(self, seconds: float) -> None:
            assert not self.on_sleep.is_set()
            super().sleep(seconds)
            with path.open("a", encoding="utf-8") as file:
                file.write(sample(2).model_dump_json() + "\n")
            manifest.write_text('{"status":"complete","samples":2}', encoding="utf-8")

    config = load_config(CONFIG)
    prompts = TeacherPrompts(Path("prompts/m2_pilot"), config.prompt_version)
    clock = ProducerClock()
    sink = JsonlSink(tmp_path)
    generator = SampleGeneration(config, prompts, FakeLLM(), FakeCounter(10), clock)
    job = TeacherJob(config, generator, source, sink, clock, clock, lambda: False, "sha")
    assert job.run() == "complete"
    assert clock.on_sleep.is_set()
    assert list(sink.rows()) == ["1", "2"]


@pytest.mark.parametrize(
    ("bad_level", "tokens", "status", "calls"),
    [(None, 10, "ok", 5), ("L3", 10, "parse_error", 5), (None, 7169, "context_overflow", 0)],
    ids=["ok", "malformed-json", "overflow-without-llm"],
)
def test_gen_and_resume(
    tmp_path: Path,
    bad_level: str | None,
    tokens: int,
    status: str,
    calls: int,
) -> None:
    path = tmp_path / "accepted.jsonl"
    path.write_text(sample().model_dump_json() + "\n", encoding="utf-8")
    sink = JsonlSink(tmp_path)

    def assert_unpublished() -> None:
        assert sink.rows() == {}
        assert not sink.path.exists()

    llm = FakeLLM(bad_level=bad_level, on_call=assert_unpublished)
    config = load_config(CONFIG)
    prompts = TeacherPrompts(Path("prompts/m2_pilot"), config.prompt_version)
    clock = FakeClock()

    def run(target: JsonlSink) -> None:
        generation = SampleGeneration(config, prompts, llm, FakeCounter(tokens), clock)
        job = TeacherJob(
            config, generation, JsonlSource(path), target, clock, clock, lambda: False, "sha"
        )
        assert job.run() == "complete"

    run(sink)
    row = sink.rows()["1"]
    assert row.status == status
    assert (row.model_id, row.revision, row.serving_mode, row.prompt_version) == (
        config.model_id,
        config.revision,
        config.serving_mode,
        config.prompt_version,
    )
    assert len(row.raw) == calls
    if status == "parse_error":
        assert row.raw["L3"] == "bad json"
    run(JsonlSink(tmp_path))
    assert len(llm.calls) == calls


def test_config_required(tmp_path: Path) -> None:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    del data["revision"]
    with pytest.raises(ValidationError, match="revision"):
        TeacherConfig.model_validate(data)
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(missing)


def test_http_retries_and_stops_after_11_server_errors(tmp_path: Path) -> None:
    path = tmp_path / "accepted.jsonl"
    path.write_text(
        "\n".join(sample(i).model_dump_json() for i in range(15)) + "\n",
        encoding="utf-8",
    )
    config = load_config(CONFIG)
    prompts = TeacherPrompts(Path("prompts/m2_pilot"), config.prompt_version)
    clock = FakeClock()
    sink = JsonlSink(tmp_path)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.path == "/v1/chat/completions"
        assert request.url.port == config.serving.base_url.port
        data = json.loads(request.content)
        assert data["model"] == config.model_id
        assert data["chat_template_kwargs"] == {"enable_thinking": False}
        assert "response_format" not in data
        assert "private accepted solution" not in json.dumps(data["messages"])
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        llm = VllmClient(config, client, clock, lambda: False)
        generator = SampleGeneration(config, prompts, llm, FakeCounter(10), clock)
        job = TeacherJob(
            config, generator, JsonlSource(path), sink, clock, clock, lambda: False, "sha"
        )
        with pytest.raises(RuntimeError, match="11 consecutive"):
            job.run()
    assert len(sink.rows()) == 11
    assert len(requests) >= 11 * config.serving.attempts
    assert clock.on_sleep.is_set()
    manifest = json.loads((tmp_path / "teacher_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["status_counts"]["server_error"] == 11


def test_sink_appends_without_reopening_previous_rows(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    prompts = TeacherPrompts(Path("prompts/m2_pilot"), config.prompt_version)
    generator = SampleGeneration(config, prompts, FakeLLM(), FakeCounter(10), FakeClock())
    first, second = (generator.run(sample(index)) for index in (1, 2))
    sink = JsonlSink(tmp_path)
    sink.write(first)
    previous_lines = sink.path.read_bytes()
    sink = JsonlSink(tmp_path)

    with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
        sink.write(second)
        opened.assert_called_once_with(sink.path, "ab")

    expected = previous_lines + (second.model_dump_json() + "\n").encode("utf-8")
    assert sink.path.read_bytes() == expected
    with sink.path.open("ab") as file:
        file.write(b'{"sample_id":')
    assert JsonlSink(tmp_path).rows() == {"1": first, "2": second}
    assert sink.path.read_bytes() == expected


def test_server_retry_replaces_same_row(tmp_path: Path) -> None:
    path = tmp_path / "accepted.jsonl"
    path.write_text(sample().model_dump_json() + "\n", encoding="utf-8")
    config = load_config(CONFIG)
    prompts = TeacherPrompts(Path("prompts/m2_pilot"), config.prompt_version)
    clock = FakeClock()
    sink = JsonlSink(tmp_path)

    class WouldFail:
        def complete(self, messages: list[dict[str, str]]) -> Completion:
            raise ServerError("offline")

    def run(online: bool, retry: bool) -> None:
        llm = FakeLLM() if online else WouldFail()
        generator = SampleGeneration(config, prompts, llm, FakeCounter(10), clock)
        job = TeacherJob(
            config, generator, JsonlSource(path), sink, clock, clock, lambda: False, "sha"
        )
        assert job.run(retry_server_errors=retry) == "complete"

    run(online=False, retry=False)
    assert sink.rows()["1"].status == "server_error"
    generator = SampleGeneration(config, prompts, FakeLLM(), FakeCounter(10), clock)
    companion = generator.run(sample(2))
    sink.write(companion)
    run(online=True, retry=False)
    assert sink.rows()["1"].status == "server_error"
    run(online=True, retry=True)
    rows = sink.path.read_text(encoding="utf-8").splitlines()
    assert [(data["sample_id"], data["status"]) for data in map(json.loads, rows)] == [
        ("1", "ok"),
        ("2", "ok"),
    ]
    assert JsonlSink(tmp_path).rows()["2"] == companion


def test_interrupted_sample_remains_eligible_for_resume(tmp_path: Path) -> None:
    path = tmp_path / "accepted.jsonl"
    path.write_text(sample().model_dump_json() + "\n", encoding="utf-8")
    config = load_config(CONFIG)
    prompts = TeacherPrompts(Path("prompts/m2_pilot"), config.prompt_version)
    clock = FakeClock()
    sink = JsonlSink(tmp_path)
    interrupted = Event()

    class InterruptedLLM:
        def complete(self, messages: list[dict[str, str]]) -> Completion:
            interrupted.set()
            raise ServerError("timer stopped vLLM")

    generator = SampleGeneration(config, prompts, InterruptedLLM(), FakeCounter(10), clock)
    job = TeacherJob(
        config, generator, JsonlSource(path), sink, clock, clock, interrupted.is_set, "sha"
    )
    assert job.run() == "paused"
    assert not sink.path.exists()

    llm = FakeLLM()
    generator = SampleGeneration(config, prompts, llm, FakeCounter(10), clock)
    job = TeacherJob(config, generator, JsonlSource(path), sink, clock, clock, lambda: False, "sha")
    assert job.run() == "complete"
    assert len(llm.calls) == 5
