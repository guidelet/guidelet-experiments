from dataclasses import dataclass
from typing import Protocol

from gx.modules.m2_pilot.parsers import ChatMessage

from .models import AcceptedSample, HintRow


@dataclass(frozen=True)
class Completion:
    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


class ServerError(RuntimeError):
    """A bounded series of serving failures for one turn."""


class LLM(Protocol):
    def complete(self, messages: list[ChatMessage]) -> Completion: ...


class TokenCounter(Protocol):
    def count(self, messages: list[ChatMessage]) -> int: ...


class SampleSource(Protocol):
    def read(self, limit: int) -> list[AcceptedSample]: ...
    def finished(self) -> bool: ...


class ResultSink(Protocol):
    def rows(self) -> dict[str, HintRow]: ...
    def write(self, row: HintRow) -> None: ...
    def manifest(self, report: dict[str, object]) -> None: ...
