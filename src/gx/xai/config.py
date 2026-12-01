"""Validated, frozen configuration for M2 attribution."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, field_validator, model_validator

from gx.hintdata.teacher.models import AcceptedSample
from gx.validation import StrictModel

from .prompt import group_registry

PINNED_DATASET_REPO = "guidelet/eval-hint-v1"
PINNED_DATASET_LIMITS: dict[str, tuple[int, int]] = {
    "7c93f211f800fd2e977dc5d9465a1660099a8ddd": (3, 40),
    "71e7e7fb008439351a322fdcfbef957c1539dffd": (36, 36),
}


class ModelConfig(StrictModel):
    """One pinned runtime shared by generation and both attribution methods."""

    model_id: str = Field(min_length=1, pattern=r"\S")
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    serving_mode: Literal["transformers", "cpu_fixture"]
    device: Literal["cpu", "cuda"]
    dtype: Literal["float32", "bfloat16"]
    quantization: Literal["none", "nf4"]
    adapter: Path | None
    local_files_only: bool

    @field_validator("adapter", mode="before")
    @classmethod
    def check_adapter_path(cls, value: object) -> object:
        """Reject blank paths before Pydantic converts them to the current directory."""
        if isinstance(value, str) and not value.strip():
            raise ValueError("Fill model.adapter with the accepted model adapter path")
        return value

    @model_validator(mode="after")
    def check_runtime(self) -> Self:
        """Require a trained adapter and CUDA quantization where applicable."""
        if self.serving_mode == "transformers" and self.adapter is None:
            raise ValueError("Fill model.adapter with the accepted model adapter path")
        if self.device == "cpu" and self.quantization != "none":
            raise ValueError("NF4 requires CUDA")
        if self.serving_mode == "cpu_fixture" and (
            self.device != "cpu" or self.adapter is not None or self.dtype != "float32"
        ):
            raise ValueError("Invalid fixture runtime")
        return self


class ProposalConfig(StrictModel):
    """Threshold and line budget for human-review suggestions."""

    similarity_threshold: float = Field(default=0.6, ge=0, le=1)
    max_lines: PositiveInt = Field(default=5, le=5)


class ProposalInputConfig(StrictModel):
    """Model-independent source and output for line proposals."""

    items: Path
    items_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    expected_items: PositiveInt
    output: Path
    proposal: ProposalConfig = ProposalConfig()


class PrepareManifest(StrictModel):
    """Prepared population provenance carried from prepare into run manifests."""

    problems_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    items_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    count: PositiveInt
    exclude_ac: bool
    excluded_ac: tuple[str, ...]
    verdict_mismatches: int = Field(ge=0)


class RunConfig(ProposalInputConfig):
    """Predeclared paths, interventions, metrics and runtime bounds."""

    model: ModelConfig
    dataset_repo: str
    dataset_revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    prepare_manifest: Path | None = None
    original_hints: Path | None
    labels: Path | None
    prompt_root: Path
    prompt_version: Literal["m2-pilot-v1"]
    smoke_manifest: Path | None
    mode: Literal["smoke", "full"]
    groups: tuple[str, ...] = Field(min_length=2)
    placeholder: str = Field(min_length=1)
    line_comments: dict[str, str]
    code_unit_limit: PositiveInt = Field(le=24)
    code_random_sets: PositiveInt
    seed: int
    bootstrap_repeats: PositiveInt
    max_new_tokens: PositiveInt
    parity_tolerance: PositiveFloat
    max_context: PositiveInt
    gpu_hours: PositiveFloat = Field(le=3.5)

    @model_validator(mode="after")
    def check_design(self) -> Self:
        """Reject unknown groups and changes to the frozen evaluation population."""
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("Duplicate groups")
        for name in self.groups:
            group_registry().get(name)
        if self.model.serving_mode == "transformers":
            bounds = PINNED_DATASET_LIMITS.get(self.dataset_revision)
            if self.dataset_repo != PINNED_DATASET_REPO or bounds is None:
                raise ValueError("XAI requires a whitelisted guidelet/eval-hint-v1 revision")
            low, high = bounds
            if not (low <= self.expected_items <= high):
                raise ValueError(
                    f"XAI expected_items must be between {low} and {high} "
                    f"for eval-hint-v1@{self.dataset_revision[:8]}"
                )
            if (
                self.mode == "full" or self.expected_items != high
            ) and self.prepare_manifest is None:
                raise ValueError(
                    "Official full runs and filtered populations require prepare_manifest"
                )
        if self.mode == "full" and self.model.device == "cuda" and self.smoke_manifest is None:
            raise ValueError("The full GPU run requires a smoke manifest")
        return self


class Item(StrictModel):
    """A pinned evaluation item with verified failing evidence and reference."""

    item_id: str = Field(min_length=1)
    sample: AcceptedSample
    reference_code: str = Field(min_length=1)


class DiagnosisCapture(StrictModel):
    """Original diagnosis token IDs, persisted before starting L2 generation."""

    ids: tuple[int, ...] = Field(min_length=1)
    truncated: bool


class Originals(StrictModel):
    """Original turn token IDs and the exact L2 prompt hash."""

    item_id: str
    diagnosis_ids: tuple[int, ...] = Field(min_length=1)
    hint_ids: tuple[int, ...] = Field(min_length=1)
    prompt_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    runtime_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    diagnosis_truncated: bool
    hint_truncated: bool


class BugLabel(StrictModel):
    """Independently reviewed source-line locations."""

    item_id: str
    lines: list[PositiveInt]
    status: Literal["confirmed", "unlocatable"]

    @model_validator(mode="after")
    def check_lines(self) -> Self:
        """Require unique lines for confirmed items and none for exclusions."""
        if (self.status == "confirmed") != bool(self.lines) or len(self.lines) != len(
            set(self.lines)
        ):
            raise ValueError("Invalid reviewed line list")
        return self


class Telemetry(StrictModel):
    """Measured elapsed seconds, forward calls and peak allocated VRAM."""

    seconds: float
    forwards: int
    peak_vram_bytes: int


class SmokePlan(StrictModel):
    """Measured cutoff decision bound to all experiment inputs."""

    fingerprint: str
    group_hours: float
    total_hours: float
    run_code: bool
    samples: dict[str, tuple[Telemetry, Telemetry]]
