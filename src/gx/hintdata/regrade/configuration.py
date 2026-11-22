"""Validated configuration for M2 regrading."""

from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from gx.hintdata.regrade.http import HttpConfig
from gx.hintdata.sampling import Selection
from gx.validation import StrictModel


class EvaluationFiles(StrictModel):
    hint: Path
    codegen: Path
    eval_50: Path


class Config(StrictModel):
    selection: Selection
    input: Path
    input_manifest: Path
    output: Path
    storage_root: Path
    eval_files: EvaluationFiles
    open_r1_revision: Literal["fbe3f6e903ee854eec2e69e9d96d0306cde59baf"]
    judge_strategy: str
    judge: HttpConfig
    concurrency: Literal[1, 2, 4]
    batch: Literal[2] | None = None
    exclude_result_dirs: tuple[Path, ...] = ()

    @model_validator(mode="after")
    def validate_exclusion_dirs(self) -> Self:
        if self.batch == 2 and not self.exclude_result_dirs:
            raise ValueError("Batch 2 requires an exclusion result directory")
        output = self.output.resolve()
        if any(path.resolve() == output for path in self.exclude_result_dirs):
            raise ValueError("Output cannot be an excluded result directory")
        return self
