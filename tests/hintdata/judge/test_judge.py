import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, Lock

import httpx
import pytest
from pydantic import ValidationError

from gx.hintdata.judge.adapters import JsonlInput, JsonlVerdicts, OpenAICompatibleJudge
from gx.hintdata.judge.job import JudgeJob, ServerError, parse_rubric
from gx.hintdata.judge.models import load_config

CONFIG = Path("configs/hint/judge-lak.yaml")
RESULT = {
    "correct": True,
    "informative": True,
    "conceal": False,
    "comprehensible": True,
    "rationale": "Gợi ý nêu bản vá cụ thể.",
    "overall": True,
}


class Clock:
    def __init__(self) -> None:
        self.time = datetime(2026, 11, 23, tzinfo=UTC)

    def now(self) -> datetime:
        self.time += timedelta(seconds=1)
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += timedelta(seconds=seconds)


def source(root: Path, count: int) -> JsonlInput:
    path = root / "prefiltered.jsonl"
    with path.open("w", encoding="utf-8") as file:
        for index in range(count):
            data = {
                "item_id": f"{index}:L1",
                "sample_id": str(index),
                "level": "L1",
                "batch": 1,
                "hint": "Xem điều kiện biên.",
                "statement": "Find the sum.",
                "code": f"WRONG_CODE_{index}",
                "failing_test": {"input": "1 2", "expected_output": "3", "actual_output": "0"},
                "references": [
                    {
                        "source": "CODEFORCES",
                        "source_submission_id": str(i),
                        "language": "cpp",
                        "code": f"AC_{i}",
                    }
                    for i in (1, 2)
                ],
                "teacher": {"model_id": "gemma", "revision": "f" * 40, "prompt_version": "v1"},
            }
            file.write(json.dumps(data) + "\n")
    return JsonlInput(path)


@pytest.mark.parametrize(
    "content", ["{", '{"correct":true}', json.dumps({**RESULT, "correct": "true"})]
)
def test_invalid_rubric(content: str) -> None:
    with pytest.raises(ValueError):
        parse_rubric(content)


def test_missing_config(tmp_path: Path) -> None:
    broken = tmp_path / "bad.yaml"
    broken.write_text("temperature: 0", encoding="utf-8")
    with pytest.raises(ValidationError, match="Field required"):
        load_config(broken)


def test_http_schema_and_resume(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    inputs = source(tmp_path, 2)
    sink = JsonlVerdicts(tmp_path)
    clock = Clock()
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        calls.append(request.url.path)
        assert data["model"] == config.model_id
        evidence = json.loads(data["messages"][1]["content"])
        assert evidence["accepted_reference"]["code"] == "AC_1"
        assert "AC_2" not in request.content.decode()
        assert evidence["failing_test"]["actual_output"] == "0"
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 1000})
        assert request.url.path == "/v1/chat/completions"
        assert data["temperature"] == 0
        assert data["seed"] == config.seed
        assert data["max_tokens"] == config.max_tokens
        schema = data["structured_outputs"]["json"]
        assert set(schema["properties"]) == set(RESULT) - {"overall"}
        response = RESULT if len(calls) == 2 else "broken JSON"
        content = json.dumps(response) if isinstance(response, dict) else response
        return httpx.Response(
            200,
            json={
                "model": config.model_id,
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 20},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        backend = OpenAICompatibleJudge(config, http, clock)
        job = JudgeJob(config, "Rubric", inputs, backend, sink, clock)
        job.run("sha", "prompt", 1)
        with sink.path.open("ab") as tail:
            tail.write(b'{"item_id":"1:L1"')
        job.run("sha", "prompt", None)
        job.run("sha", "prompt", None)
    assert len(calls) == 4
    rows = list(map(json.loads, sink.path.read_text(encoding="utf-8").splitlines()))
    assert [row["status"] for row in rows] == ["ok", "parse_error"]
    assert rows[0]["overall"] is False
    assert rows[1]["overall"] is None
    for row in rows:
        assert [row[key] for key in ("model_id", "revision", "serving_mode", "prompt_version")] == [
            config.model_id,
            config.revision,
            config.serving_mode,
            config.prompt_version,
        ]
    manifest = json.loads((tmp_path / "judge_manifest.json").read_bytes())
    assert manifest["input_sha256"] == hashlib.sha256(inputs.path.read_bytes()).hexdigest()
    assert manifest["by_batch_level"]["1"]["L1"]["pass_rate"]["overall"] == 0
    source(tmp_path, 3)
    with pytest.raises(ValueError, match="identical input"):
        job.run("sha", "prompt", None)


def test_consecutive_server_error_threshold(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    inputs = source(tmp_path, config.max_consecutive_server_errors + 1)
    sink = JsonlVerdicts(tmp_path)
    clock = Clock()

    class Offline:
        def grade(self, messages: list[dict[str, str]]) -> str:
            raise ServerError("offline")

    with pytest.raises(ServerError, match="10 consecutive server errors"):
        JudgeJob(config, "rubric", inputs, Offline(), sink, clock).run("sha", "prompt", None)
    rows = list(map(json.loads, sink.path.read_text(encoding="utf-8").splitlines()))
    assert len(rows) == config.max_consecutive_server_errors
    assert all(
        row["status"] == "server_error" and row["revision"] == config.revision for row in rows
    )


def test_context_overflow_skips_generation(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    inputs = source(tmp_path, 1)
    sink = JsonlVerdicts(tmp_path)
    clock = Clock()

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/tokenize"
        return httpx.Response(200, json={"count": config.max_model_len})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        JudgeJob(config, "rubric", inputs, OpenAICompatibleJudge(config, http, clock), sink, clock).run(
            "sha", "prompt", None
        )
    assert json.loads(sink.path.read_bytes())["status"] == "context_overflow"


def test_parallel_grading_resumes_only_unwritten_items(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    width = config.max_concurrency
    barrier = Barrier(width)
    lock = Lock()
    calls: list[str] = []

    class ParallelBackend:
        def grade(self, messages: list[dict[str, str]]) -> str:
            evidence = json.loads(messages[1]["content"])
            with lock:
                calls.append(evidence["incorrect_code"])
            barrier.wait(timeout=5)
            return json.dumps(RESULT)

    sink = JsonlVerdicts(tmp_path)
    job = JudgeJob(config, "rubric", source(tmp_path, width * 2), ParallelBackend(), sink, Clock())
    job.run("sha", "prompt", width)
    assert len(calls) == width
    job.run("sha", "prompt", None)
    job.run("sha", "prompt", None)
    assert sorted(calls) == sorted(f"WRONG_CODE_{i}" for i in range(width * 2))
    rows = list(map(json.loads, sink.path.read_text(encoding="utf-8").splitlines()))
    assert {row["item_id"] for row in rows} == {f"{i}:L1" for i in range(width * 2)}
    assert len(rows) == width * 2


def test_openai_compatible_backend_retries_without_vllm_extensions() -> None:
    config = load_config(CONFIG).model_copy(update={"transport": "openai"})
    clock = Clock()
    before = clock.now()
    attempts = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert "chat_template_kwargs" not in body
        assert "structured_outputs" not in body
        assert body["response_format"]["type"] == "json_schema"
        if attempts < 3:
            return httpx.Response(429 if attempts == 1 else 503)
        return httpx.Response(
            200,
            json={
                "model": config.model_id,
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        assert OpenAICompatibleJudge(config, http, clock).grade([]).content == "{}"
    assert attempts == 3
    assert (clock.now() - before).total_seconds() == 7

def test_machine_verdict_schema_is_recorded_on_run_and_rows(tmp_path: Path) -> None:
    inputs = source(tmp_path, 1)
    item = json.loads(inputs.path.read_text(encoding="utf-8"))
    inputs.path.write_text(json.dumps({**item, "machine_verdict": "TLE"}) + "\n", encoding="utf-8")

    class FakeJudge:
        def grade(self, messages: list[dict[str, str]]) -> str:
            assert json.loads(messages[1]["content"])["machine_verdict"] == "TLE"
            return json.dumps(RESULT)

    sink = JsonlVerdicts(tmp_path)
    JudgeJob(load_config(CONFIG), "rubric", inputs, FakeJudge(), sink, Clock()).run("sha", "p", None)
    for name in ("judge_verdicts.jsonl", "judge_run.json", "judge_manifest.json"):
        row = json.loads((tmp_path / name).read_bytes())
        assert row["judge_input_schema"] == "machine-verdict-v1"
