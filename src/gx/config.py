"""Validated experiment configs; mutable dataset references are forbidden."""

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

SHA = re.compile(r"^[0-9a-f]{40}$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Dataset(StrictModel):
    source: Literal["synthetic", "local", "hf"]
    repo: str | None = None
    revision: str | None = None
    path: str | None = None
    manifest: str | None = None

    @model_validator(mode="after")
    def immutable_reference(self):
        if self.source == "hf" and (
            not self.repo or not self.revision or not SHA.fullmatch(self.revision)
        ):
            raise ValueError("HF datasets require repo and a full 40-character revision SHA")
        if self.source == "local" and (not self.path or not self.manifest):
            raise ValueError("Local datasets require path and manifest")
        return self


class Model(StrictModel):
    repo: str
    revision: str

    @model_validator(mode="after")
    def immutable_reference(self):
        if not SHA.fullmatch(self.revision):
            raise ValueError("Base model revision must be a full SHA")
        return self


class Hub(StrictModel):
    publish: bool = False
    repo: str | None = None


class HintEffects(StrictModel):
    # Assumptions, not learned effects: CodeNet has no hint assignment/outcomes.
    ac_logit: list[float] = Field(default_factory=lambda: [0, 0.15, 0.35, 0.6, 0.9])
    meaningful_rate: list[float] = Field(default_factory=lambda: [1, 1.05, 1.1, 1.15, 1.2])
    sensitivity_scales: list[float] = Field(default_factory=lambda: [0, 0.5, 1, 2])

    @model_validator(mode="after")
    def valid_effects(self):
        if len(self.ac_logit) != 5 or len(self.meaningful_rate) != 5:
            raise ValueError("Exactly five hint effects required")
        import math

        if not all(math.isfinite(v) for v in self.ac_logit + self.meaningful_rate):
            raise ValueError("Effects must be finite")
        if self.ac_logit[0] != 0 or self.meaningful_rate[0] != 1:
            raise ValueError("NONE effects must be zero logit and unit rate")
        if any(v <= 0 for v in self.meaningful_rate):
            raise ValueError("Meaningful rates must be positive")
        if len(self.sensitivity_scales) < 2 or any(
            not math.isfinite(v) or v < 0 or v > 3 for v in self.sensitivity_scales
        ):
            raise ValueError("Provide >=2 finite sensitivity scales in [0,3]")
        if any(1 + s * (v - 1) <= 0 for s in self.sensitivity_scales for v in self.meaningful_rate):
            raise ValueError("Sensitivity produces a nonpositive Poisson rate")
        return self


class RL1(StrictModel):
    actions: list[str] = Field(default_factory=lambda: ["NONE", "WHY", "HOW", "WHERE", "WHAT"])
    seeds: list[int] = Field(default_factory=lambda: [11, 22, 33])
    heuristic_k: int = Field(default=2, ge=1)
    problems_per_episode: int = Field(default=6, ge=1, le=100)
    max_meaningful_failures: int = Field(default=10, ge=1, le=100)
    max_decisions_per_problem: int = Field(default=15, ge=1, le=100)
    attempts_file: str = "attempts.parquet"
    problems_file: str = "problems.parquet"
    hints: HintEffects = Field(default_factory=HintEffects)

    @model_validator(mode="after")
    def valid_actions_seeds(self):
        if self.actions != ["NONE", "WHY", "HOW", "WHERE", "WHAT"]:
            raise ValueError("Provisional action ordering must be NONE/WHY/HOW/WHERE/WHAT")
        if (
            len(set(self.seeds)) < 3
            or len(set(self.seeds)) != len(self.seeds)
            or any(v < 0 for v in self.seeds)
        ):
            raise ValueError("Evaluation requires at least three distinct nonnegative seeds")
        for name in [self.attempts_file, self.problems_file]:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Snapshot file paths must be relative without traversal")
        return self


class ExperimentConfig(StrictModel):
    module: Literal["codegen", "hint", "rl1"]
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    kind: Literal["smoke", "rl1"]
    seed: int = Field(default=42, ge=0)
    dataset: Dataset
    model: Model | None = None
    hub: Hub = Field(default_factory=Hub)
    rl1: RL1 | None = None

    @model_validator(mode="after")
    def rl1_config(self):
        if self.kind == "rl1":
            if self.module != "rl1" or self.rl1 is None:
                raise ValueError("RL1 kind requires module rl1 and rl1 settings")
            if self.dataset.source == "local":
                raise ValueError("RL1 production data must come from a pinned HF snapshot")
        return self


def load_config(path):
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(value)
