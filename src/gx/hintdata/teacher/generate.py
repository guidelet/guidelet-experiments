from abc import ABC, abstractmethod
from typing import final

from gx.modules.m2_pilot.parsers import (
    ChatMessage,
    HintPayload,
    parse_diagnostic_json,
    parse_hint_json,
)
from gx.ports import Clock

from .models import (
    LEVELS,
    AcceptedSample,
    HintRow,
    Level,
    Status,
    TeacherConfig,
    Turn,
    Usage,
)
from .ports import LLM, Completion, ServerError, TokenCounter
from .prompt import TeacherPrompts, diagnostic_json


class ContextOverflow(ValueError):
    """A rendered turn would exceed the generation context budget."""


class GenerationTemplate(ABC):
    """Own the order, token checks, and single result for each sample."""

    def __init__(
        self,
        config: TeacherConfig,
        prompts: TeacherPrompts,
        clock: Clock,
    ) -> None:
        self.config = config
        self.prompts = prompts
        self.clock = clock

    @abstractmethod
    def _complete(self, messages: list[ChatMessage]) -> Completion: ...

    @abstractmethod
    def _count(self, messages: list[ChatMessage]) -> int: ...

    @final
    def run(self, sample: AcceptedSample) -> HintRow:
        diagnosis = None
        hints: dict[Level, HintPayload | None] = dict.fromkeys(LEVELS)
        completed: dict[Turn, Completion] = {}
        status: Status = "ok"
        try:
            diagnosis_messages = self.prompts.build(sample, "diagnosis")
            self._check(diagnosis_messages)
            for level in LEVELS:
                self._check(self.prompts.build(sample, level))

            completed["diagnosis"] = self._complete(diagnosis_messages)
            diagnosis = parse_diagnostic_json(completed["diagnosis"].content)
            record = "null"
            issue = "null"
            if diagnosis is not None:
                record = diagnostic_json(diagnosis.model_dump())
                issue = f"{diagnosis.issue_id}: {diagnosis.relevant_region}"
            messages = {level: self.prompts.build(sample, level, record, issue) for level in LEVELS}
            for prompt in messages.values():
                self._check(prompt)
            for level in LEVELS:
                result = self._complete(messages[level])
                completed[level] = result
                hint = parse_hint_json(result.content, level)
                if (
                    hint is not None
                    and hint.status == "insufficient_evidence"
                    and hint.hint is not None
                ):
                    hint = None
                hints[level] = hint
            if diagnosis is None or any(hint is None for hint in hints.values()):
                status = "parse_error"
        except ContextOverflow:
            status = "context_overflow"
        except ServerError:
            status = "server_error"

        return HintRow(
            sample_id=sample.sample_id,
            problem_id=sample.problem_id,
            language=sample.language,
            diagnosis=diagnosis,
            hints=hints,
            raw={turn: result.content for turn, result in completed.items()},
            status=status,
            usage=Usage(
                prompt_tokens=sum(result.prompt_tokens for result in completed.values()),
                completion_tokens=sum(result.completion_tokens for result in completed.values()),
                finish_reason={turn: result.finish_reason for turn, result in completed.items()},
            ),
            model_id=self.config.model_id,
            revision=self.config.revision,
            serving_mode=self.config.serving_mode,
            prompt_version=self.config.prompt_version,
            generation_params=self.config.generation,
            seed=self.config.seed,
            generated_at=self.clock.now().isoformat(),
        )

    def _check(self, messages: list[ChatMessage]) -> None:
        limit = min(self.config.context_limit, self.config.serving.max_model_len)
        if self._count(messages) + self.config.generation.max_tokens > limit:
            raise ContextOverflow(f"Prompt and completion budget exceed {limit} tokens")


class SampleGeneration(GenerationTemplate):
    def __init__(
        self,
        config: TeacherConfig,
        prompts: TeacherPrompts,
        llm: LLM,
        counter: TokenCounter,
        clock: Clock,
    ) -> None:
        super().__init__(config, prompts, clock)
        self.llm = llm
        self.counter = counter

    def _complete(self, messages: list[ChatMessage]) -> Completion:
        return self.llm.complete(messages)

    def _count(self, messages: list[ChatMessage]) -> int:
        return self.counter.count(messages)
