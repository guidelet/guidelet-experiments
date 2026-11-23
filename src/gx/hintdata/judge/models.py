from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import Field, HttpUrl, PositiveFloat, PositiveInt, model_validator

from gx.validation import StrictModel

Level = Literal["L1", "L2", "L3", "L4"]
Status = Literal["ok", "parse_error", "context_overflow", "server_error"]


class Provenance(StrictModel):
    model_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    prompt_version: str = Field(pattern=r"^[A-Za-z0-9_-]+$")


class FailingTest(StrictModel):
    input: str
    expected_output: str | None
    actual_output: str | None


class Reference(StrictModel):
    source: str
    source_submission_id: str
    language: str
    code: str = Field(min_length=1)


class JudgeItem(StrictModel):
    item_id: str
    sample_id: str = Field(min_length=1)
    batch: int
    level: Level
    hint: str = Field(min_length=1)
    statement: str
    code: str
    failing_test: FailingTest
    references: list[Reference] = Field(min_length=1)
    teacher: Provenance

    @model_validator(mode="after")
    def validate_key(self) -> Self:
        if self.item_id != f"{self.sample_id}:{self.level}":
            raise ValueError("item_id must be sample_id:level")
        return self


class JudgeConfig(Provenance):
    serving_mode: str = Field(min_length=1)
    base_url: HttpUrl
    max_model_len: PositiveInt
    max_num_seqs: PositiveInt
    gpu_memory_utilization: float = Field(gt=0, le=1)
    temperature: Literal[0]
    seed: int
    max_tokens: PositiveInt
    enable_thinking: Literal[False]
    timeout_seconds: PositiveFloat
    attempts: PositiveInt
    retry_delay_seconds: PositiveFloat
    max_consecutive_server_errors: PositiveInt

    @model_validator(mode="after")
    def validate_context(self) -> Self:
        if self.max_tokens >= self.max_model_len:
            raise ValueError("max_tokens must be smaller than max_model_len")
        url = self.base_url
        if (url.path or "").rstrip("/") != "/v1" or any(
            (url.username, url.password, url.query, url.fragment)
        ):
            raise ValueError("base_url must be a /v1 endpoint without credentials or parameters")
        return self


def load_config(path: Path) -> JudgeConfig:
    return JudgeConfig.model_validate(yaml.safe_load(path.read_bytes()), strict=True)


class Rubric(StrictModel):
    correct: bool
    informative: bool
    conceal: bool
    comprehensible: bool
    rationale: str = Field(min_length=1)


class Verdict(Provenance):
    item_id: str
    correct: bool | None
    informative: bool | None
    conceal: bool | None
    comprehensible: bool | None
    overall: bool | None
    rationale: str | None
    status: Status
    serving_mode: str
    generated_at: str
