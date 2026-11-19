"""Pure domain models and value helpers for the LLM code-quality judge module."""

import re
from typing import Any, Literal, Self

from pydantic import Field, StrictInt, StrictStr, field_validator, model_validator

from gx.validation import StrictModel

ItemSourceSlug = Literal["CODENET", "OPENR1"]
HumanSourceSlug = Literal["CODENET", "OPENR1", "CODEFORCES"]
ItemLanguage = Literal["CPP", "JAVA", "PYTHON"]

_ALLOWED_NA_REASON = "NOT_APPLICABLE_BY_RUBRIC"
_RANGE_RE = re.compile(r"^(\d+)(?:\.\.(\d+))?$")


class JudgeParseError(ValueError):
    """Raised when raw LLM output violates the rubric JSON schema or domain rules."""

    def __init__(
        self,
        reason: str,
        *,
        raw_output: str,
        item_key: tuple[str, str] | None = None,
    ) -> None:
        self.reason = reason
        self.raw_output = raw_output
        self.item_key = item_key
        prefix = f"[{item_key[0]}:{item_key[1]}] " if item_key is not None else ""
        super().__init__(f"{prefix}{reason}")


class DuplicateItemKeyError(ValueError):
    """Raised when an input bundle contains duplicate `(source, source_submission_id)` keys."""


class ConfigMismatchError(ValueError):
    """Raised when `gx-judge resume` is invoked with a modified configuration hash."""


class TemplateCandidate(StrictModel):
    """1-based inclusive line interval flagged as a template candidate."""

    start: StrictInt = Field(ge=1)
    end: StrictInt = Field(ge=1)
    reason: StrictStr = Field(min_length=1)

    @model_validator(mode="after")
    def valid_bounds(self) -> Self:
        if self.end < self.start:
            raise ValueError(
                f"Template candidate end ({self.end}) must be >= start ({self.start})"
            )
        return self


def _coerce_empty_statement(value: object) -> object:
    return "" if value is None else value


class JudgeItem(StrictModel):
    """Canonical submission bundle item shared with PR export."""

    bundle_version: StrictStr = Field(min_length=1)
    source: ItemSourceSlug
    source_submission_id: StrictStr = Field(min_length=1)
    problem_id: StrictStr = Field(min_length=1)
    language: ItemLanguage
    code: StrictStr
    code_hash: StrictStr = Field(min_length=1)
    statement: StrictStr = ""
    template_candidates: list[TemplateCandidate] = Field(default_factory=list)
    eval_sets: list[StrictStr] = Field(default_factory=list)

    @field_validator("statement", mode="before")
    @classmethod
    def allow_null_statement(cls, value: object) -> object:
        return _coerce_empty_statement(value)

    @model_validator(mode="after")
    def candidates_within_code_lines(self) -> Self:
        total_lines = self.line_count
        if total_lines == 0 and self.template_candidates:
            raise ValueError("Empty code cannot have template_candidates")
        for candidate in self.template_candidates:
            if candidate.end > total_lines:
                raise ValueError(
                    f"Template candidate {candidate.start}..{candidate.end} exceeds code line count {total_lines}"
                )
        return self

    @property
    def natural_key(self) -> tuple[str, str]:
        return (self.source, self.source_submission_id)

    @property
    def unit_id(self) -> str:
        return f"{self.source}:{self.source_submission_id}"

    @property
    def line_count(self) -> int:
        return len(self.code.splitlines())

    @property
    def candidate_lines(self) -> frozenset[int]:
        lines: set[int] = set()
        for candidate in self.template_candidates:
            lines.update(range(candidate.start, candidate.end + 1))
        return frozenset(lines)


class ChatMessage(StrictModel):
    """Role-tagged chat message sent to a judge model endpoint."""

    role: Literal["system", "user", "assistant"]
    content: StrictStr

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class CriterionSpec(StrictModel):
    """Static definition of one rubric criterion and its allowed levels."""

    criterion_id: str = Field(min_length=1)
    valid_levels: tuple[int, ...] = Field(min_length=1)
    nullable: bool = False
    na_reasons: tuple[str, ...] = ()
    evidence_required_levels: tuple[int, ...] = ()


class CriterionVerdict(StrictModel):
    """Parsed judge decision for a single criterion."""

    level: StrictInt | None
    na_reason: StrictStr | None = None
    evidence_lines: list[StrictInt] = Field(default_factory=list)
    rationale: StrictStr


class JudgeVerdict(StrictModel):
    """Validated structured verdict returned by a `Rubric.parse` strategy."""

    rubric_id: str = Field(min_length=1)
    criteria: dict[str, CriterionVerdict]
    template_lines_ignored: list[StrictInt] = Field(default_factory=list)
    questions: list[StrictStr] = Field(default_factory=list)


class HumanLabelRecord(StrictModel):
    """Validated human scoring row parsed from data-system CSV export."""

    source: HumanSourceSlug
    source_submission_id: str = Field(min_length=1)
    eval_set: str = Field(min_length=1)
    rater_id: str = Field(min_length=1)
    rubric_version: str = Field(min_length=1)
    b1_level: int | None
    b1_na_reason: str | None = None
    b2_level: int = Field(ge=1, le=4)
    b3_level: int = Field(ge=1, le=4)
    b1_evidence: list[int] = Field(default_factory=list)
    b2_evidence: list[int] = Field(default_factory=list)
    b3_evidence: list[int] = Field(default_factory=list)
    round: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_b1_na(self) -> Self:
        if self.b1_level is None:
            if self.b1_na_reason != _ALLOWED_NA_REASON:
                raise ValueError(
                    f"Human B1 null level requires naReason={_ALLOWED_NA_REASON!r}, got {self.b1_na_reason!r}"
                )
        else:
            if self.b1_level not in (1, 2, 3, 4):
                raise ValueError(f"Human B1 level must be in 1..4, got {self.b1_level!r}")
            if self.b1_na_reason is not None:
                raise ValueError("Human B1 scored row must not set naReason")
        return self

    @property
    def canonical_source(self) -> ItemSourceSlug:
        return "OPENR1" if self.source == "CODEFORCES" else self.source

    @property
    def natural_key(self) -> tuple[str, str]:
        return (self.canonical_source, self.source_submission_id)


class HumanLabelLoadResult(StrictModel):
    """Result of loading human export CSV filtered to rubric v1.4."""

    records: list[HumanLabelRecord]
    skipped_other_rubric_count: int = Field(ge=0)
    skipped_rubric_versions: dict[str, int] = Field(default_factory=dict)


class JudgeOutputRecord(StrictModel):
    """Append-only JSONL record capturing full judge provenance and verdict."""

    source: ItemSourceSlug
    source_submission_id: str = Field(min_length=1)
    problem_id: str = Field(min_length=1)
    language: ItemLanguage
    eval_sets: list[str] = Field(default_factory=list)
    scorer_id: str = Field(min_length=1)
    rubric_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    serving_mode: str = Field(min_length=1)
    generation_params: dict[str, Any] = Field(default_factory=dict)
    seed: int
    structured_output: bool
    run_id: str = Field(min_length=1)
    bundle_version: str = Field(min_length=1)
    code_hash: str = Field(min_length=1)
    status: Literal["ok", "failed"]
    verdict: JudgeVerdict | None = None
    raw_output: str = ""
    error: str | None = None
    attempts: int = Field(ge=1)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    latency_seconds: float = Field(ge=0.0)
    judged_at: str = Field(min_length=1)

    @property
    def natural_key(self) -> tuple[str, str]:
        return (self.source, self.source_submission_id)


def make_scorer_id(model_id: str, revision: str) -> str:
    """Format canonical LLM judge identifier `llm:<model_id>@<revision>`."""
    return f"llm:{model_id}@{revision}"


def parse_compact_evidence(raw: str) -> list[int]:
    """Expand `app/scoring/export.py::compact_evidence` strings (`'1..3,7'`) into sorted lines."""
    stripped = raw.strip()
    if not stripped:
        return []
    lines: list[int] = []
    for token in stripped.split(","):
        part = token.strip()
        match = _RANGE_RE.fullmatch(part)
        if match is None:
            raise ValueError(f"Invalid compact evidence range token: {part!r}")
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        if start < 1 or end < start:
            raise ValueError(f"Invalid evidence range bounds: {part!r}")
        lines.extend(range(start, end + 1))
    return sorted(set(lines))
