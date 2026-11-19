"""Ports (structural Protocols) for the judge domain; adapters implement these externally."""

from collections.abc import Sequence
from typing import Protocol

from gx.baseline.types import Completion, Generation
from gx.modules.judge.models import (
    ChatMessage,
    CriterionSpec,
    HumanLabelLoadResult,
    JudgeItem,
    JudgeOutputRecord,
    JudgeVerdict,
)
from gx.ports import Json


class Rubric(Protocol):
    """Strategy contract for building judge prompts and strictly parsing verdicts."""

    @property
    def rubric_id(self) -> str: ...

    @property
    def prompt_version(self) -> str: ...

    @property
    def criteria(self) -> tuple[CriterionSpec, ...]: ...

    def json_schema(self) -> Json | None: ...

    def prompt_hash(self) -> str: ...

    def build_messages(self, item: JudgeItem) -> list[ChatMessage]: ...

    def parse(self, raw: str, item: JudgeItem) -> JudgeVerdict: ...


class JudgeItemSource(Protocol):
    """Input port supplying validated submission items from a frozen bundle."""

    def load_items(
        self,
        *,
        eval_sets: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[JudgeItem]: ...


class HumanLabelSource(Protocol):
    """Input port loading human reference labels filtered to the active rubric."""

    def load_labels(self) -> HumanLabelLoadResult: ...


class JudgeModelClient(Protocol):
    """Lifecycle and chat completion port for the judge serving backend."""

    @property
    def server_pid(self) -> int | None: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...

    def judge_chat(
        self,
        messages: Sequence[ChatMessage],
        settings: Generation,
    ) -> Completion: ...


class JudgeResultSink(Protocol):
    """Append-only output sink for per-item judge verdict records."""

    def append(self, record: JudgeOutputRecord) -> None: ...

    def read_all(self) -> list[JudgeOutputRecord]: ...


class PauseSignal(Protocol):
    """Out-of-band stop flag checked at item boundaries."""

    def is_requested(self) -> bool: ...

    def request(self) -> None: ...

    def clear(self) -> None: ...


class VramVerifier(Protocol):
    """Read-only verification that an owned server PID no longer holds GPU memory."""

    def is_pid_using_vram(self, pid: int) -> bool: ...
