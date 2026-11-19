"""Rubric Strategy + Registry and strict Barem v1.4 prompt/parser implementation."""

import hashlib
import json
import re
from collections.abc import Sequence

from pydantic import StrictInt, StrictStr, ValidationError

from gx.modules.judge.models import (
    ChatMessage,
    CriterionSpec,
    CriterionVerdict,
    JudgeItem,
    JudgeParseError,
    JudgeVerdict,
    TemplateCandidate,
)
from gx.modules.judge.ports import Rubric
from gx.ports import Json
from gx.registry import Registry
from gx.validation import StrictModel

_PLACEHOLDER_RE = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")
_ALLOWED_LEVELS = (1, 2, 3, 4)
_NA_REASON_RUBRIC = "NOT_APPLICABLE_BY_RUBRIC"
_REQUIRED_BAREM_MARKERS = (
    "## Template thi đấu",
    "## B1.",
    "## B2.",
    "## B3.",
    "## Bảng tra ký hiệu đề",
)

_B1_SPEC = CriterionSpec(
    criterion_id="B1",
    valid_levels=_ALLOWED_LEVELS,
    nullable=True,
    na_reasons=(_NA_REASON_RUBRIC,),
    evidence_required_levels=(1, 2),
)
_B2_SPEC = CriterionSpec(
    criterion_id="B2",
    valid_levels=_ALLOWED_LEVELS,
    nullable=False,
    na_reasons=(),
    evidence_required_levels=(1, 2),
)
_B3_SPEC = CriterionSpec(
    criterion_id="B3",
    valid_levels=_ALLOWED_LEVELS,
    nullable=False,
    na_reasons=(),
    evidence_required_levels=(1, 2),
)


class _RawB1Criterion(StrictModel):
    level: StrictInt | None
    na_reason: StrictStr | None
    evidence_lines: list[StrictInt]
    rationale: StrictStr


class _RawScoredCriterion(StrictModel):
    level: StrictInt
    evidence_lines: list[StrictInt]
    rationale: StrictStr


class _RawBaremV14Payload(StrictModel):
    B1: _RawB1Criterion
    B2: _RawScoredCriterion
    B3: _RawScoredCriterion
    template_lines_ignored: list[StrictInt]
    questions: list[StrictStr]


class RubricRegistry(Registry[Rubric]):
    """Strategy registry mapping `rubric_id` to `Rubric` implementations."""

    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda rubric_id: ValueError(f"Duplicate rubric_id: {rubric_id}"),
            unknown_error=lambda rubric_id: ValueError(f"Unknown rubric_id: {rubric_id}"),
        )

    def register_rubric(self, rubric: Rubric) -> None:
        self.register(rubric.rubric_id, rubric)


def format_numbered_code(code: str) -> str:
    """Prefix every line of `code` with 1-based line numbers."""
    if not code:
        return ""
    return "\n".join(f"{idx}: {line}" for idx, line in enumerate(code.splitlines(), start=1))


def format_template_candidates(candidates: Sequence[TemplateCandidate]) -> str:
    """Render candidate template spans explicitly labeled `candidate`."""
    if not candidates:
        return "- (Không có vùng candidate nào)"
    return "\n".join(
        f"- [candidate] dòng {c.start}..{c.end}: {c.reason}" for c in candidates
    )


def render_prompt_template(template: str, variables: dict[str, str]) -> str:
    """Substitute `{{key}}` placeholders without escaping code braces."""

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in variables:
            raise KeyError(f"Missing prompt variable: {key!r}")
        return variables[key]

    return _PLACEHOLDER_RE.sub(_replace, template)


def extract_barem_v14_sections(rubric_markdown: str) -> str:
    """Extract Template, B1, B2, B3, and symbol-lookup sections while excluding B4."""
    start_marker = "## Template thi đấu"
    end_marker = "## Thay đổi so với v1.2"
    if start_marker not in rubric_markdown:
        raise ValueError(f"Rubric markdown missing expected section {start_marker!r}")
    start_idx = rubric_markdown.index(start_marker)
    end_idx = (
        rubric_markdown.index(end_marker) if end_marker in rubric_markdown else len(rubric_markdown)
    )
    sections = rubric_markdown[start_idx:end_idx].strip()
    for marker in _REQUIRED_BAREM_MARKERS:
        if marker not in sections:
            raise ValueError(f"Extracted barem v1.4 sections missing {marker!r}")
    if "B4" in sections or "NO_TEST_DATA" in sections:
        raise ValueError("Extracted barem v1.4 sections must not contain B4 or NO_TEST_DATA")
    return sections


def _decode_raw_payload(raw: str, item: JudgeItem) -> _RawBaremV14Payload:
    stripped = raw.strip()
    if not stripped:
        raise JudgeParseError("Empty judge output", raw_output=raw, item_key=item.natural_key)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as error:
        raise JudgeParseError(
            f"Invalid JSON output: {error.msg}", raw_output=raw, item_key=item.natural_key
        ) from error
    if not isinstance(parsed, dict):
        raise JudgeParseError(
            f"Expected JSON object, got {type(parsed).__name__}",
            raw_output=raw,
            item_key=item.natural_key,
        )
    try:
        return _RawBaremV14Payload.model_validate(parsed)
    except ValidationError as error:
        raise JudgeParseError(
            f"Schema validation error: {error.errors()[0]['msg']}",
            raw_output=raw,
            item_key=item.natural_key,
        ) from error


def _validate_criterion_evidence(
    name: str,
    level: int | None,
    evidence_lines: Sequence[int],
    raw: str,
    item: JudgeItem,
) -> None:
    if level in (1, 2) and not evidence_lines:
        raise JudgeParseError(
            f"{name} level {level} requires non-empty evidence_lines",
            raw_output=raw,
            item_key=item.natural_key,
        )


def _validate_criteria_semantics(
    payload: _RawBaremV14Payload, raw: str, item: JudgeItem
) -> None:
    b1 = payload.B1
    if b1.level is None:
        if b1.na_reason != _NA_REASON_RUBRIC:
            raise JudgeParseError(
                f"B1 null level requires na_reason={_NA_REASON_RUBRIC!r}",
                raw_output=raw,
                item_key=item.natural_key,
            )
    else:
        if b1.level not in _ALLOWED_LEVELS:
            raise JudgeParseError(
                f"B1 level must be in 1..4, got {b1.level!r}",
                raw_output=raw,
                item_key=item.natural_key,
            )
        if b1.na_reason is not None:
            raise JudgeParseError(
                f"B1 scored level {b1.level} must have na_reason=null",
                raw_output=raw,
                item_key=item.natural_key,
            )
    for cname, crit in (("B2", payload.B2), ("B3", payload.B3)):
        if crit.level not in _ALLOWED_LEVELS:
            raise JudgeParseError(
                f"{cname} level must be in 1..4, got {crit.level!r}",
                raw_output=raw,
                item_key=item.natural_key,
            )
    _validate_criterion_evidence("B1", b1.level, b1.evidence_lines, raw, item)
    _validate_criterion_evidence("B2", payload.B2.level, payload.B2.evidence_lines, raw, item)
    _validate_criterion_evidence("B3", payload.B3.level, payload.B3.evidence_lines, raw, item)


def _validate_line_references(payload: _RawBaremV14Payload, raw: str, item: JudgeItem) -> None:
    line_count = item.line_count
    candidate_lines = item.candidate_lines
    for line in payload.template_lines_ignored:
        if line < 1 or line > line_count:
            raise JudgeParseError(
                f"template_lines_ignored line {line} out of range [1, {line_count}]",
                raw_output=raw,
                item_key=item.natural_key,
            )
        if line not in candidate_lines:
            raise JudgeParseError(
                f"template_lines_ignored line {line} is outside template_candidates",
                raw_output=raw,
                item_key=item.natural_key,
            )
    ignored_set = set(payload.template_lines_ignored)
    for cname, evidence in (
        ("B1", payload.B1.evidence_lines),
        ("B2", payload.B2.evidence_lines),
        ("B3", payload.B3.evidence_lines),
    ):
        for line in evidence:
            if line < 1 or line > line_count:
                raise JudgeParseError(
                    f"{cname} evidence line {line} out of range [1, {line_count}]",
                    raw_output=raw,
                    item_key=item.natural_key,
                )
            if line in ignored_set:
                raise JudgeParseError(
                    f"{cname} evidence line {line} falls inside template_lines_ignored",
                    raw_output=raw,
                    item_key=item.natural_key,
                )


class BaremV14Rubric:
    """`Rubric` strategy implementing Barem v1.4 (Template, B1, B2, B3; no B4)."""

    rubric_id: str = "barem-v1.4"
    criteria: tuple[CriterionSpec, ...] = (_B1_SPEC, _B2_SPEC, _B3_SPEC)

    def __init__(
        self,
        rubric_markdown: str,
        system_instructions: str,
        user_template: str,
        *,
        prompt_version: str = "barem-v1.4",
    ) -> None:
        if not prompt_version.strip():
            raise ValueError("prompt_version must be non-empty")
        self._prompt_version = prompt_version
        rubric_sections = extract_barem_v14_sections(rubric_markdown)
        self._system_prompt = render_prompt_template(
            system_instructions, {"rubric_sections": rubric_sections}
        )
        if "B4" in self._system_prompt or "NO_TEST_DATA" in self._system_prompt:
            raise ValueError("Judge system prompt must not contain B4 or NO_TEST_DATA")
        self._user_template = user_template

    @property
    def prompt_version(self) -> str:
        return self._prompt_version

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def prompt_hash(self) -> str:
        canonical = json.dumps(
            {
                "rubric_id": self.rubric_id,
                "prompt_version": self._prompt_version,
                "system_prompt": self._system_prompt,
                "user_template": self._user_template,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def json_schema(self) -> Json:
        scored_schema: Json = {
            "type": "object",
            "additionalProperties": False,
            "required": ["level", "evidence_lines", "rationale"],
            "properties": {
                "level": {"type": "integer", "enum": [1, 2, 3, 4]},
                "evidence_lines": {"type": "array", "items": {"type": "integer"}},
                "rationale": {"type": "string"},
            },
        }
        b1_schema: Json = {
            "type": "object",
            "additionalProperties": False,
            "required": ["level", "na_reason", "evidence_lines", "rationale"],
            "properties": {
                "level": {"anyOf": [{"type": "integer", "enum": [1, 2, 3, 4]}, {"type": "null"}]},
                "na_reason": {
                    "anyOf": [{"type": "string", "enum": [_NA_REASON_RUBRIC]}, {"type": "null"}]
                },
                "evidence_lines": {"type": "array", "items": {"type": "integer"}},
                "rationale": {"type": "string"},
            },
        }
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["B1", "B2", "B3", "template_lines_ignored", "questions"],
            "properties": {
                "B1": b1_schema,
                "B2": scored_schema,
                "B3": scored_schema,
                "template_lines_ignored": {"type": "array", "items": {"type": "integer"}},
                "questions": {"type": "array", "items": {"type": "string"}},
            },
        }

    def build_messages(self, item: JudgeItem) -> list[ChatMessage]:
        variables = {
            "source": item.source,
            "source_submission_id": item.source_submission_id,
            "problem_id": item.problem_id,
            "language": item.language,
            "line_count": str(item.line_count),
            "statement": item.statement.strip() if item.statement.strip() else "(Đề bài trống)",
            "template_candidates": format_template_candidates(item.template_candidates),
            "numbered_code": format_numbered_code(item.code),
        }
        user_content = render_prompt_template(self._user_template, variables)
        return [
            ChatMessage(role="system", content=self._system_prompt),
            ChatMessage(role="user", content=user_content),
        ]

    def parse(self, raw: str, item: JudgeItem) -> JudgeVerdict:
        payload = _decode_raw_payload(raw, item)
        _validate_criteria_semantics(payload, raw, item)
        _validate_line_references(payload, raw, item)
        return JudgeVerdict(
            rubric_id=self.rubric_id,
            criteria={
                "B1": CriterionVerdict(
                    level=payload.B1.level,
                    na_reason=payload.B1.na_reason,
                    evidence_lines=list(payload.B1.evidence_lines),
                    rationale=payload.B1.rationale,
                ),
                "B2": CriterionVerdict(
                    level=payload.B2.level,
                    na_reason=None,
                    evidence_lines=list(payload.B2.evidence_lines),
                    rationale=payload.B2.rationale,
                ),
                "B3": CriterionVerdict(
                    level=payload.B3.level,
                    na_reason=None,
                    evidence_lines=list(payload.B3.evidence_lines),
                    rationale=payload.B3.rationale,
                ),
            },
            template_lines_ignored=list(payload.template_lines_ignored),
            questions=list(payload.questions),
        )
