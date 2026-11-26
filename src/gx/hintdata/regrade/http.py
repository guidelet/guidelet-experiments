"""Testgen implementation of the baseline Judge port."""

import json
from collections.abc import Callable
from itertools import batched
from time import sleep
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import Field, HttpUrl, ValidationError

from gx.baseline.types import Judgment, Problem
from gx.hintdata.regrade import JudgeError, UnsupportedLanguage
from gx.validation import StrictModel


class HttpConfig(StrictModel):
    url: HttpUrl
    timeout: float = Field(gt=0)
    retries: int = Field(ge=0, le=5)
    language_ids: dict[str, str]
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    normalize_input_crlf: bool = True


CaseVerdict = Literal["AC", "WA", "CE", "RE", "TLE", "MLE", "OLE"]


class CaseResult(StrictModel):
    id: str
    verdict: CaseVerdict
    stdout: str
    stderr: str
    elapsedMs: int
    memoryKb: int | None


class Evaluation(StrictModel):
    mode: Literal["ONLINE_JUDGE"]
    contractVersion: Literal["1.1"]
    verdict: CaseVerdict
    results: list[CaseResult]
    compileError: str | None = None


def send(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        return bytes(response.read())


class TestgenHttpJudge:
    def __init__(
        self,
        config: HttpConfig,
        key: str,
        transport: Callable[[Request, float], bytes] = send,
        pause: Callable[[float], None] = sleep,
    ) -> None:
        self.config = config
        self.key = key
        self.transport = transport
        self.pause = pause
        self.image_id = config.commit
        self.supported: set[str] = set()

    def _request(self, path: str, payload: object = None) -> bytes:
        request = Request(
            str(self.config.url).rstrip("/") + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"X-API-Key": self.key, "Content-Type": "application/json"},
        )
        for attempt in range(self.config.retries + 1):
            try:
                return self.transport(request, self.config.timeout)
            except HTTPError as error:
                if (
                    error.code not in {408, 429, 500, 502, 503, 504}
                    or attempt == self.config.retries
                ):
                    raise JudgeError(f"Testgen HTTP {error.code} on {path}") from error
            except (URLError, OSError) as error:
                if attempt == self.config.retries:
                    raise JudgeError(f"Testgen connection failed on {path}") from error
            self.pause(2.0 ** (attempt + 1))
        raise AssertionError("Unreachable retry state")

    def discover_languages(self) -> None:
        try:
            rows = json.loads(self._request("/v1/judge/languages"))
            if not isinstance(rows, list) or not rows:
                raise ValueError("Expected a nonempty language list")
            self.supported = {str(row["id"]) for row in rows}
        except (ValueError, TypeError, KeyError) as error:
            raise JudgeError("Invalid Testgen language catalog") from error

    def evaluate(self, problem: Problem, code: str, language: str) -> Judgment:
        language_id = self.config.language_ids.get(language.lower())
        if language_id not in self.supported:
            raise UnsupportedLanguage(language)
        if problem.checker_type != "tokens" or not problem.judge_supported:
            raise JudgeError(f"Unsupported judge semantics for {problem.id}")
        for batch in batched(enumerate(problem.tests), 200):
            normalized = [
                (
                    index,
                    case.model_copy(update={"input": case.input.replace("\r\n", "\n")})
                    if self.config.normalize_input_crlf
                    else case,
                )
                for index, case in batch
            ]
            tests = [
                {"id": str(index), "input_text": case.input, "expected_output": case.output}
                for index, case in normalized
            ]
            raw = self._request(
                "/v1/judge/evaluate",
                {
                    "mode": "ONLINE_JUDGE",
                    "language": language_id,
                    "source": code,
                    "timeLimitMs": round(problem.time_limit * 1000),
                    "memoryLimitMb": problem.memory_limit,
                    "checkerType": "TOKEN",
                    "tests": tests,
                },
            )
            try:
                result = Evaluation.model_validate_json(raw)
            except ValidationError as error:
                raise JudgeError("Invalid Testgen evaluation response") from error
            if result.verdict == "CE":
                return Judgment("CE")
            by_id = {case.id: case for case in result.results}
            expected = {str(index) for index, _ in normalized}
            if len(by_id) != len(result.results) or not by_id.keys() <= expected:
                raise JudgeError("Unexpected or duplicate Testgen test IDs")
            for index, case in normalized:
                item = by_id.get(str(index))
                if item is None:
                    raise JudgeError(f"Missing Testgen test result {index}")
                if item.verdict in ("WA", "TLE", "RE"):
                    return Judgment(item.verdict, case, item.stdout)
                if item.verdict != "AC":
                    raise JudgeError(f"Unsupported Testgen verdict {item.verdict}")
            if result.verdict != "AC":
                raise JudgeError("Testgen reported failure without a failing test")
        return Judgment("AC")
