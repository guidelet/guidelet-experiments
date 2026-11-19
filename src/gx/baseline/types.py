from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Self, runtime_checkable

from pydantic import Field, model_validator

from gx.registry import Registry
from gx.validation import SHA, StrictModel

Language = Literal["cpp", "python"]
Verdict = Literal["AC", "WA", "TLE", "RE", "CE"]


class TestCase(StrictModel):
    input: str
    output: str


class Problem(StrictModel):
    id: str
    contest_id: str
    contest_start: int
    rating: int
    statement: str
    time_limit: float = Field(gt=0, le=60)
    memory_limit: int = Field(ge=16, le=4096)
    tests: list[TestCase] = Field(min_length=1)
    source_split: str
    accepted_code: str = ""
    incorrect_code: str = ""
    language: Language = "cpp"
    submission_id: str = ""
    source_verdict: str = ""
    verdict: Verdict | None = None
    failing_test: TestCase | None = None
    checker_type: Literal["tokens", "unsupported"] = "tokens"
    judge_supported: bool = True
    judge_reason: str = ""
    official_tests_complete: bool = True


class Generation(StrictModel):
    temperature: float
    top_p: float = 0.95
    max_tokens: int
    seed: int = 42
    top_k: int | None = None
    repetition_penalty: float | None = None
    chat_template_kwargs: dict[str, bool | str | int | float] | None = None
    messages: list[dict[str, str]] | None = None
    response_format: dict[str, Any] | None = None


class JudgeConfig(StrictModel):
    image: str = "guidelet-judge:v1"
    cpp_standard: Literal["c++17"] = "c++17"
    online_judge_macro: Literal[True] = True
    cpus: float = Field(default=1, gt=0, le=4)
    compile_memory_mb: int = Field(default=2048, ge=1024)
    compile_seconds: int = Field(default=60, ge=1)
    output_bytes: int = Field(default=1048576, ge=1024)
    output_policy: Literal["max-floor-or-twice-expected-plus-4096"] = (
        "max-floor-or-twice-expected-plus-4096"
    )


class BaselineSettings(StrictModel):
    backend: str = "vllm"
    quantization: Literal["none", "bitsandbytes", "fp8"] = "none"
    size: str
    language: Language = "cpp"
    generation: Generation
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    # Model/base/adapter revisions all live in the immutable run config.
    base_repo: str | None = None
    base_revision: str | None = None
    license_record: dict[str, str] = Field(default_factory=dict)
    serving: dict[str, str | int | float | bool] = Field(default_factory=dict)
    serving_session_id: str | None = None
    server_reused: bool = False
    server_pid_at_phase_start: int | None = None
    gpu_shared: bool = True
    gpu_free_at_start_mib: float = 0
    gpu_compute_pids_at_start: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def base_pinned(self) -> Self:
        if self.base_repo and (not self.base_revision or not SHA.fullmatch(self.base_revision)):
            raise ValueError("Adapter base requires a full revision SHA")
        if self.base_revision and not self.base_repo:
            raise ValueError("base_revision requires base_repo")
        return self


@dataclass(frozen=True)
class Completion:
    text: str
    tokens: int
    seconds: float
    reasoning: str = ""
    peak_vram_mib: float = 0.0
    finish_reason: str = ""
    prompt_tokens: int = 0


@dataclass(frozen=True)
class Judgment:
    verdict: Verdict
    failing_test: TestCase | None = None
    actual: str = ""


class Judge(Protocol):
    @property
    def image_id(self) -> str: ...
    def evaluate(self, problem: Problem, code: str, language: Language) -> Judgment: ...


@runtime_checkable
class Inference(Protocol):
    def generate(self, prompt: str, settings: Generation) -> Completion: ...


class LanguageDetector(Protocol):
    def vietnamese(self, text: str) -> bool: ...


class BackendRegistry(Registry[Callable[[str], Inference]]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate backend: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown backend: {name}"),
        )

    @property
    def factories(self) -> dict[str, Callable[[str], Inference]]:
        return self.entries

    def register_instance(self, name: str, inference: Inference) -> None:
        self.register(name, lambda _: inference)

    def create(self, name: str, model: str) -> Inference:
        return self.get(name)(model)


class ModelFailure(RuntimeError):
    """A load/generation failure eligible for exactly one retry."""


class LicenseBlocked(RuntimeError):
    """Model access or license terms have not been accepted on Hugging Face."""


def parse_strict_generation(
    raw: Mapping[str, int | float | str | bool | None],
    context: str = "spec.generation",
) -> Generation:
    """Validate and construct a `Generation` config with no hidden defaults."""
    required = ("temperature", "top_p", "top_k", "repetition_penalty", "max_tokens", "seed")
    parsed: dict[str, int | float] = {}
    for key in required:
        val = raw.get(key)
        if val is None or isinstance(val, bool) or val == "" or str(val).strip() == "<chưa chốt>":
            raise ValueError(
                f"Missing or undecided generation parameter {key!r} in {context}: {dict(raw)}"
            )
        if isinstance(val, str):
            try:
                parsed[key] = float(val) if key in {"temperature", "top_p", "repetition_penalty"} else int(val)
            except ValueError as err:
                raise ValueError(f"Invalid generation parameter {key!r} in {context}: {val!r}") from err
        else:
            parsed[key] = val
    return Generation(
        temperature=float(parsed["temperature"]),
        top_p=float(parsed["top_p"]),
        top_k=int(parsed["top_k"]),
        repetition_penalty=float(parsed["repetition_penalty"]),
        max_tokens=int(parsed["max_tokens"]),
        seed=int(parsed["seed"]),
    )
