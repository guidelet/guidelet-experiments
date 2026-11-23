from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from gx.validation import StrictModel


class Batch(StrictModel):
    batch: Literal[1, 2]
    hints: Path
    accepted: Path
    manifest: Path


class Rules(StrictModel):
    fence_pattern: str
    code_line_pattern: str
    consecutive_code_lines: int = Field(gt=0)
    token_pattern: str
    overlap_tokens: int = Field(gt=0)
    backtick_pattern: str
    identifier_pattern: str
    vietnamese_confidence: float = Field(ge=0, le=1)


class Evaluation(StrictModel):
    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    collection: str
    id_field: str


class Split(StrictModel):
    seed: int
    validation_fraction: float = Field(gt=0, lt=1)


class Config(StrictModel):
    batches: tuple[Batch, Batch]
    rules: Rules
    evaluation: dict[str, Evaluation]
    split: Split
    prompts: Path
    output: Path
    verdicts: Path

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        if {batch.batch for batch in self.batches} != {1, 2}:
            raise ValueError("Expected one source for each batch")
        if set(self.evaluation) != {"eval-hint-v1", "eval-codegen-v1", "eval-50"}:
            raise ValueError("Expected all three evaluation datasets")
        for batch in self.batches:
            for path in (batch.hints, batch.accepted, batch.manifest):
                if path.resolve().is_relative_to(self.output.resolve()):
                    raise ValueError("Output directory must be separate from source data")
        return self
