from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from gx.hintdata.sampling.ids import codeforces_id
from gx.hintdata.sft.config import Rules
from gx.registry import Registry
from gx.validation import StrictModel

ConditionName = Literal["c1", "c2", "c3"]


class Sampling(StrictModel):
    temperature: float = Field(ge=0, le=2)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(ge=-1)
    repetition_penalty: PositiveFloat
    presence_penalty: float = Field(default=0, ge=-2, le=2)


class Candidate(StrictModel):
    id: str = Field(min_length=1)
    enabled: bool
    serving: Literal["bf16", "fp8-marlin", "fp8-compressed-tensors"]
    model_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    card: str = Field(min_length=1)
    card_sampling: Sampling
    thinking_control: str = Field(min_length=1)
    chat_template_kwargs: dict[str, bool]
    output_parser: Literal["plain", "think_tag", "gemma_channel"]
    system_role_mode: Literal["system", "merge_user"]
    max_model_len: PositiveInt
    dynamic_context_budget: bool = False
    gpu_memory_utilization: float = Field(gt=0, le=1)


class Candidates(StrictModel):
    candidates: list[Candidate] = Field(min_length=9, max_length=9)

    def registry(self) -> Registry[Candidate]:
        registry = Registry[Candidate]()
        for candidate in self.candidates:
            registry.register(candidate.model_id, candidate)
        return registry


class Condition(StrictModel):
    name: ConditionName
    include_failing_test: bool
    sampling: Sampling | None


class SweepConfig(StrictModel):
    prompt_version: Literal["m2-pilot-v1"]
    level: Literal["L2"]
    diagnosis_passes: Literal[2]
    smoke_max_tokens: PositiveInt
    max_tokens: PositiveInt | None
    primary_seed: Literal[42]
    replication_seed: Literal[1234]
    dev_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    conditions: list[Condition]

    @model_validator(mode="after")
    def check_conditions(self) -> Self:
        if [row.name for row in self.conditions] != ["c1", "c2", "c3"]:
            raise ValueError("Expected c1, c2 and c3 in order")
        c1, c2, c3 = self.conditions
        if c1.include_failing_test or not c2.include_failing_test or not c3.include_failing_test:
            raise ValueError("Only c2 and c3 include the failing test")
        if c1.sampling is None or c1.sampling.temperature != 0.2 or c1.sampling != c2.sampling:
            raise ValueError("c1 and c2 share sampling with temperature 0.2")
        if c3.sampling is not None:
            raise ValueError("c3 takes sampling from each pinned candidate card")
        return self


class Gates(StrictModel):
    language_and_code_rules: Rules
    max_code_leak_rate: float = Field(ge=0, le=1)
    max_non_vietnamese_rate: float = Field(ge=0, le=1)
    max_invalid_rate: float = Field(ge=0, le=1)


@dataclass(frozen=True)
class SweepUnit:
    model_id: str
    condition: ConditionName
    problem_id: str
    seed: int


def schedule(
    models: Candidates,
    config: SweepConfig,
    problem_ids: list[str],
    selected: ConditionName | None = None,
) -> Iterator[SweepUnit]:
    canonical = [codeforces_id(problem) for problem in problem_ids]
    if len(canonical) != 40 or len(set(canonical)) != 40:
        raise ValueError("Sweep requires 40 distinct canonical dev problem IDs")
    for model_id, candidate in models.registry().entries.items():
        if not candidate.enabled:
            continue
        for condition in config.conditions:
            if selected is not None and condition.name != selected:
                continue
            for problem_id in canonical:
                seed = config.primary_seed if selected is None else config.replication_seed
                yield SweepUnit(model_id, condition.name, problem_id, seed)


def estimated_gpu_hours(
    load_seconds: list[float], per_item_seconds: list[float], dev_count: int = 40
) -> dict[str, float]:
    if not load_seconds or len(load_seconds) != len(per_item_seconds):
        raise ValueError("Estimates require one loading and generation estimate per candidate")
    if any(seconds <= 0 for seconds in (*load_seconds, *per_item_seconds)) or dev_count <= 0:
        raise ValueError("Estimates and dev count must be positive")
    return {
        "loading_hours": 2 * sum(load_seconds) / 3600,
        "generation_hours": sum(per_item_seconds) * (3 + 1) * dev_count / 3600,
    }
