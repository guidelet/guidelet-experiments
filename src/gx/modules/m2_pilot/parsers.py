"""Output parsing, system-role formatting, and JSON payload validators for MOD-M2-pilot."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from gx.baseline.scoring import parse_code
from gx.baseline.types import Language
from gx.registry import Registry
from gx.validation import StrictModel

__all__ = [
    "ChatMessage",
    "DiagnosticRecord",
    "GemmaChannelOutputParser",
    "HintPayload",
    "MergeUserRoleStrategy",
    "OutputParserRegistry",
    "OutputParserStrategy",
    "ParsedOutput",
    "PlainOutputParser",
    "SystemAndUserRoleStrategy",
    "SystemRoleRegistry",
    "SystemRoleStrategy",
    "ThinkTagOutputParser",
    "contains_code_block",
    "default_output_parser_registry",
    "default_system_role_registry",
    "extract_student_code",
    "parse_diagnostic_json",
    "parse_hint_json",
    "require_bool",
    "require_field",
    "require_float",
    "require_int",
    "require_str",
    "row_unit_label",
]


def row_unit_label(row: Mapping[str, object], context: str = "") -> str:
    """Return human-readable unit identifier for error messages."""
    raw_uid = row.get("unit_id")
    if isinstance(raw_uid, str) and raw_uid.strip():
        return raw_uid
    parts = [f"{k}={row[k]!r}" for k in ("phase", "model_id", "problem_id", "level", "condition") if k in row]
    if parts:
        return f"({', '.join(parts)})"
    return context or "<unknown unit>"


def require_field(row: Mapping[str, object], key: str, *, context: str = "") -> object:
    """Return required key from a row/artifact dict or raise ValueError naming key and unit."""
    if key not in row:
        raise ValueError(f"Missing required key {key!r} in unit {row_unit_label(row, context)}")
    val = row[key]
    if val is None:
        raise ValueError(f"Null value for required key {key!r} in unit {row_unit_label(row, context)}")
    return val


def require_str(row: Mapping[str, object], key: str, *, non_empty: bool = False, context: str = "") -> str:
    """Extract a required string field without fallback defaults."""
    val = require_field(row, key, context=context)
    if not isinstance(val, str):
        raise TypeError(f"Expected str for key {key!r} in unit {row_unit_label(row, context)}, got {type(val).__name__}")
    if non_empty and not val.strip():
        raise ValueError(f"Empty value for required key {key!r} in unit {row_unit_label(row, context)}")
    return val


def require_int(row: Mapping[str, object], key: str, *, context: str = "") -> int:
    """Extract a required strict integer field without fallback defaults."""
    val = require_field(row, key, context=context)
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"Expected int for key {key!r} in unit {row_unit_label(row, context)}, got {val!r}")
    return val


def require_float(row: Mapping[str, object], key: str, *, context: str = "") -> float:
    """Extract a required numeric field as float without fallback defaults."""
    val = require_field(row, key, context=context)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"Expected number for key {key!r} in unit {row_unit_label(row, context)}, got {val!r}")
    return float(val)


def require_bool(row: Mapping[str, object], key: str, *, context: str = "") -> bool:
    """Extract a required strict boolean field without fallback defaults."""
    val = require_field(row, key, context=context)
    if not isinstance(val, bool):
        raise TypeError(f"Expected bool for key {key!r} in unit {row_unit_label(row, context)}, got {val!r}")
    return val

ChatMessage = dict[str, str]

_FENCE_RE = re.compile(
    r"```(?:cpp|c\+\+|c\+\+17|python|py)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought\n(.*?)<channel\|>", re.DOTALL)


@dataclass(frozen=True)
class ParsedOutput:
    content: str
    reasoning: str
    valid: bool


class DiagnosticRecord(StrictModel):
    issue_id: str
    status: Literal["supported", "uncertain"]
    requirement_at_risk: str
    relevant_region: str
    evidence_ids: list[str]
    diagnostic_summary: str


class HintPayload(StrictModel):
    status: Literal["ok", "insufficient_evidence"]
    level: Literal["L1", "L2", "L3", "L4"]
    hint: str | None


class OutputParserStrategy(Protocol):
    @property
    def name(self) -> str: ...
    def parse(self, raw_text: str, api_reasoning: str = "") -> ParsedOutput: ...


class PlainOutputParser:
    name = "plain"

    def parse(self, raw_text: str, api_reasoning: str = "") -> ParsedOutput:
        return ParsedOutput(
            content=raw_text.strip(),
            reasoning=api_reasoning.strip(),
            valid=True,
        )


def _merge_reasoning(api_reasoning: str, extracted: list[str]) -> str:
    parts = [p.strip() for p in [api_reasoning, *extracted] if p.strip()]
    return "\n".join(parts)


class ThinkTagOutputParser:
    name = "think_tag"

    def parse(self, raw_text: str, api_reasoning: str = "") -> ParsedOutput:
        thoughts = [str(m) for m in _THINK_BLOCK_RE.findall(raw_text)]
        stripped = raw_text.rsplit("</think>", 1)[-1].strip() if "</think>" in raw_text else raw_text.strip()
        if "<think>" in stripped:
            return ParsedOutput(content="", reasoning=_merge_reasoning(api_reasoning, thoughts), valid=False)
        return ParsedOutput(
            content=stripped,
            reasoning=_merge_reasoning(api_reasoning, thoughts),
            valid=True,
        )


class GemmaChannelOutputParser:
    name = "gemma_channel"

    def parse(self, raw_text: str, api_reasoning: str = "") -> ParsedOutput:
        thoughts = [str(m) for m in _GEMMA_THOUGHT_RE.findall(raw_text)]
        cleaned = _GEMMA_THOUGHT_RE.sub("", raw_text).strip()
        if "<|channel>thought" in cleaned:
            return ParsedOutput(content="", reasoning=_merge_reasoning(api_reasoning, thoughts), valid=False)
        return ParsedOutput(
            content=cleaned,
            reasoning=_merge_reasoning(api_reasoning, thoughts),
            valid=True,
        )


class OutputParserRegistry(Registry[OutputParserStrategy]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate output parser: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown output parser: {name}"),
        )

    def register_strategy(self, strategy: OutputParserStrategy) -> None:
        self.register(strategy.name, strategy)


def default_output_parser_registry() -> OutputParserRegistry:
    registry = OutputParserRegistry()
    registry.register_strategy(PlainOutputParser())
    registry.register_strategy(ThinkTagOutputParser())
    registry.register_strategy(GemmaChannelOutputParser())
    return registry


class SystemRoleStrategy(Protocol):
    @property
    def name(self) -> str: ...
    def build_messages(self, system: str, user: str) -> tuple[str, list[ChatMessage]]: ...


class SystemAndUserRoleStrategy:
    name = "system"

    def build_messages(self, system: str, user: str) -> tuple[str, list[ChatMessage]]:
        msgs: list[ChatMessage] = []
        if system.strip():
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        prompt_view = f"{system}\n\n{user}" if system.strip() else user
        return prompt_view, msgs


class MergeUserRoleStrategy:
    name = "merge_user"

    def build_messages(self, system: str, user: str) -> tuple[str, list[ChatMessage]]:
        merged = f"{system}\n\n{user}" if system.strip() else user
        return merged, [{"role": "user", "content": merged}]


class SystemRoleRegistry(Registry[SystemRoleStrategy]):
    def __init__(self) -> None:
        super().__init__(
            duplicate_error=lambda name: ValueError(f"Duplicate system role mode: {name}"),
            unknown_error=lambda name: ValueError(f"Unknown system role mode: {name}"),
        )

    def register_strategy(self, strategy: SystemRoleStrategy) -> None:
        self.register(strategy.name, strategy)


def default_system_role_registry() -> SystemRoleRegistry:
    registry = SystemRoleRegistry()
    registry.register_strategy(SystemAndUserRoleStrategy())
    registry.register_strategy(MergeUserRoleStrategy())
    return registry


def _strip_json_fence(text: str) -> str:
    match = _JSON_FENCE_RE.match(text.strip())
    return match.group(1).strip() if match is not None else text.strip()


def parse_diagnostic_json(content: str) -> DiagnosticRecord | None:
    """Validate compact diagnostic JSON object; return `None` when malformed."""
    try:
        raw = json.loads(_strip_json_fence(content))
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        record = DiagnosticRecord.model_validate(raw)
    except ValueError:
        return None
    return record if record.issue_id.strip() else None


def parse_hint_json(content: str, expected_level: str) -> HintPayload | None:
    """Validate structured hint JSON matching requested level; return `None` when invalid."""
    try:
        raw = json.loads(_strip_json_fence(content))
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        payload = HintPayload.model_validate(raw)
    except ValueError:
        return None
    if payload.level != expected_level:
        return None
    if payload.status == "ok" and (payload.hint is None or not payload.hint.strip()):
        return None
    return payload


def extract_student_code(content: str, language: Language) -> str | None:
    """Extract code from already-parsed output supporting fenced and unfenced source code."""
    stripped = content.strip()
    if not stripped:
        return None
    parsed = parse_code(stripped, language)
    if parsed is not None:
        return parsed
    blocks: list[str] = _FENCE_RE.findall(stripped)
    for block in reversed(blocks):
        candidate = block.strip()
        if candidate:
            return str(candidate)
    if "```" in stripped:
        return None
    return stripped


def contains_code_block(text: str) -> bool:
    return "```" in text or "~~~" in text

