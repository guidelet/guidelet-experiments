from typing import Literal

from pydantic import Field, HttpUrl, PositiveFloat, PositiveInt

from gx.modules.m2_pilot.parsers import DiagnosticRecord, HintPayload
from gx.validation import StrictModel

Level = Literal["L1", "L2", "L3", "L4"]
Turn = Literal["diagnosis", "L1", "L2", "L3", "L4"]
Status = Literal["ok", "parse_error", "context_overflow", "server_error"]
STATUSES: tuple[Status, ...] = ("ok", "parse_error", "context_overflow", "server_error")
LEVELS: tuple[Level, ...] = ("L1", "L2", "L3", "L4")


class FailingTest(StrictModel):
    input: str
    expected_output: str | None
    actual_output: str | None


class AcceptedSample(StrictModel):
    sample_id: str = Field(min_length=1)
    problem_id: str
    source: Literal["CODEFORCES"]
    source_submission_id: str
    language: str = Field(min_length=1)
    verdict_original: str
    verdict_regraded: str
    code: str
    statement: str
    failing_test: FailingTest
    references: list[object]
    judge: dict[str, object]
    regraded_at: str
    selection: dict[str, object]


class Generation(StrictModel):
    temperature: float = Field(ge=0, le=2)
    top_p: float = Field(gt=0, le=1)
    top_k: PositiveInt
    repetition_penalty: PositiveFloat
    max_tokens: PositiveInt
    enable_thinking: Literal[False]


class Serving(StrictModel):
    base_url: HttpUrl
    max_model_len: PositiveInt
    max_num_seqs: int = Field(ge=1, le=8)
    kv_tokens: PositiveInt | None
    timeout_seconds: PositiveFloat
    attempts: PositiveInt
    retry_delay_seconds: PositiveFloat


class TeacherConfig(StrictModel):
    model_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    serving_mode: str = Field(min_length=1)
    prompt_version: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    seed: int
    generation: Generation
    serving: Serving
    context_limit: Literal[8192]
    poll_seconds: PositiveFloat


class Usage(StrictModel):
    prompt_tokens: int
    completion_tokens: int
    finish_reason: dict[Turn, str]


class HintRow(StrictModel):
    sample_id: str
    problem_id: str
    language: str
    diagnosis: DiagnosticRecord | None
    hints: dict[Level, HintPayload | None]
    raw: dict[Turn, str]
    status: Status
    usage: Usage
    model_id: str
    revision: str
    serving_mode: str
    prompt_version: str
    generation_params: Generation
    seed: int
    generated_at: str
