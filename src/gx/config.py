"""Validated experiment configs; mutable dataset references are forbidden."""

import re
from pathlib import Path
from typing import Literal, Self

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
    def immutable_reference(self) -> Self:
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
    def immutable_reference(self) -> Self:
        if not SHA.fullmatch(self.revision):
            raise ValueError("Base model revision must be a full SHA")
        return self


class Hub(StrictModel):
    publish: bool = False
    repo: str | None = None


class TrackingConfig(StrictModel):
    publish: bool = True


class ExperimentConfig(StrictModel):
    module: Literal["codegen", "hint", "rl1"]
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    kind: Literal["smoke", "rl1"]
    parent_run: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    seed: int = Field(default=42, ge=0)
    dataset: Dataset
    model: Model | None = None
    hub: Hub = Field(default_factory=Hub)


def load_config(path: str | Path) -> ExperimentConfig:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(value)
