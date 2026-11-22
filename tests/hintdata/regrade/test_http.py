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
