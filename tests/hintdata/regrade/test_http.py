import json
from email.message import Message
from urllib.error import HTTPError
from urllib.request import Request

from gx.baseline.types import Judge, Problem
from gx.hintdata.regrade import http


def test_batch_order_first_failure_and_retry() -> None:
    requests: list[list[str]] = []
    pauses: list[float] = []

    def fake(request: Request, timeout: float) -> bytes:
        assert timeout == 5
        if request.get_method() == "GET":
            return b'[{"id":"python3"}]'
        assert isinstance(request.data, bytes)
        tests = json.loads(request.data)["tests"]
        requests.append([test["id"] for test in tests])
        if len(requests) == 1:
            raise HTTPError(request.full_url, 503, "Busy", Message(), None)
        results = [
            {
                "id": test["id"],
                "verdict": "WA" if test["id"] == "202" else "AC",
                "stdout": "wrong",
                "stderr": "",
                "elapsedMs": 1,
                "memoryKb": None,
            }
            for test in reversed(tests)
        ]
        return json.dumps(
            {
                "mode": "ONLINE_JUDGE",
                "contractVersion": "1.1",
                "verdict": "AC" if len(requests) == 2 else "WA",
                "results": results,
            }
        ).encode()

    config = http.HttpConfig.model_validate(
        {
            "url": "http://127.0.0.1:8010",
            "timeout": 5,
            "retries": 1,
            "commit": "a" * 40,
            "language_ids": {"python": "python3"},
        }
    )
    adapter = http.TestgenHttpJudge(config, "fake", fake, pauses.append)
    adapter.discover_languages()
    judge: Judge = adapter
    problem = Problem.model_validate(
        {
            "id": "1000/A",
            "contest_id": "1000",
            "contest_start": 0,
            "rating": 800,
            "statement": "",
            "time_limit": 1,
            "memory_limit": 128,
            "source_split": "train",
            "tests": [{"input": str(i), "output": str(i)} for i in range(410)],
        }
    )
    result = judge.evaluate(problem, "code", "python")
    assert result.failing_test == problem.tests[202]
    assert result.verdict == "WA" and result.actual == "wrong"
    assert [len(batch) for batch in requests] == [200, 200, 200]
    assert pauses == [2.0]


def test_normalize_input_crlf_enabled_by_default_and_configurable() -> None:
    sent_inputs: list[str] = []

    def fake(request: Request, timeout: float) -> bytes:
        assert timeout == 5
        if request.get_method() == "GET":
            return b'[{"id":"python3"}]'
        assert isinstance(request.data, bytes)
        tests = json.loads(request.data)["tests"]
        sent_inputs.extend(test["input_text"] for test in tests)
        return json.dumps(
            {
                "mode": "ONLINE_JUDGE",
                "contractVersion": "1.1",
                "verdict": "WA",
                "results": [
                    {
                        "id": "0",
                        "verdict": "WA",
                        "stdout": "bad\n",
                        "stderr": "",
                        "elapsedMs": 1,
                        "memoryKb": None,
                    }
                ],
            }
        ).encode()

    base = {
        "url": "http://127.0.0.1:8010",
        "timeout": 5,
        "retries": 0,
        "commit": "a" * 40,
        "language_ids": {"python": "python3"},
    }
    problem = Problem.model_validate(
        {
            "id": "432/D",
            "contest_id": "432",
            "contest_start": 0,
            "rating": 2000,
            "statement": "",
            "time_limit": 1,
            "memory_limit": 256,
            "source_split": "train",
            "tests": [{"input": "ABACABA\r\n", "output": "3\r\n1 4\r\n"}],
        }
    )

    default_cfg = http.HttpConfig.model_validate(base)
    assert default_cfg.normalize_input_crlf is True
    adapter = http.TestgenHttpJudge(default_cfg, "fake", fake)
    adapter.discover_languages()
    result = adapter.evaluate(problem, "code", "python")
    assert sent_inputs == ["ABACABA\n"]
    assert result.failing_test is not None
    assert result.failing_test.input == "ABACABA\n"
    assert result.failing_test.output == "3\r\n1 4\r\n"

    sent_inputs.clear()
    raw_cfg = http.HttpConfig.model_validate({**base, "normalize_input_crlf": False})
    raw_adapter = http.TestgenHttpJudge(raw_cfg, "fake", fake)
    raw_adapter.discover_languages()
    raw_result = raw_adapter.evaluate(problem, "code", "python")
    assert sent_inputs == ["ABACABA\r\n"]
    assert raw_result.failing_test is not None
    assert raw_result.failing_test.input == "ABACABA\r\n"


def test_sampling_configs_enable_crlf_normalization() -> None:
    from pathlib import Path

    import yaml

    from gx.hintdata.regrade.configuration import Config

    root = Path(__file__).resolve().parents[3]
    for name in ("sampling.yaml", "sampling-batch2.yaml"):
        cfg = Config.model_validate(yaml.safe_load((root / "configs/hintdata" / name).read_text()))
        assert cfg.judge.normalize_input_crlf is True
