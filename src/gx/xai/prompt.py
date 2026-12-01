"""Canonical prompt construction and content-only interventions."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from gx.hintdata.teacher.models import AcceptedSample
from gx.hintdata.teacher.prompt import TeacherPrompts
from gx.modules.m2_pilot.parsers import ChatMessage
from gx.registry import Registry

CODE = "numbered_student_code"
TARGET_ISSUE = "issue_id_and_relevant_region_without_a_repair"
DIAGNOSIS = "validated_diagnostic_record"
GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("statement", ("problem_statement_including_constraints_and_samples",)),
    ("code", (CODE,)),
    ("test", ("verdict_or_null", "evidence_or_null")),
    ("level", ("level",)),
    ("diagnosis", (TARGET_ISSUE, DIAGNOSIS)),
)
_EVIDENCE = re.compile(
    r"\Aevidence_id: E1\nverdict: (.*?)\ninput:\n(.*?)"
    r"\nexpected_output:\n(.*?)\nactual_output:\n(.*)\Z",
    re.DOTALL,
)
_CODE_LINE = re.compile(r"(?m)^\d+: ([^\n]*)")
_MARK = re.compile(r"\ue000(\w+)\ue001(.*?)\ue002", re.DOTALL)


class ChatRenderer(Protocol):
    """Render model-specific message tokens as canonical prompt text."""

    def render(self, messages: Sequence[ChatMessage]) -> str: ...


class PromptPerturbation(Protocol):
    """Replace the contents of an identified prompt field."""

    def replace(self, field: str, original: str) -> str: ...


@dataclass(frozen=True)
class Empty:
    """Blank field contents."""

    def replace(self, field: str, original: str) -> str:
        """Return empty content."""
        return ""


@dataclass(frozen=True)
class Placeholder:
    """Use a fixed replacement for each field."""

    text: str

    def replace(self, field: str, original: str) -> str:
        """Return the configured neutral content."""
        return self.text


def group_registry() -> Registry[tuple[str, ...]]:
    """Register selectable prompt groups."""
    registry = Registry[tuple[str, ...]]()
    for name, fields in GROUPS:
        registry.register(name, fields)
    return registry


def perturbation_registry(placeholder: str) -> Registry[PromptPerturbation]:
    """Register group intervention strategies."""
    registry = Registry[PromptPerturbation]()
    registry.register("placeholder", Placeholder(placeholder))
    registry.register("empty", Empty())
    return registry


def evidence_content(original: str, transform: Callable[[str], str]) -> str:
    """Replace values while retaining labels, including the nested verdict label."""
    match = _EVIDENCE.fullmatch(original)
    if match is None:
        raise ValueError("Unexpected M2 evidence layout")
    pieces: list[str] = []
    cursor = 0
    for index in range(1, 5):
        start, end = match.span(index)
        pieces.extend((original[cursor:start], transform(original[start:end])))
        cursor = end
    return "".join(pieces) + original[cursor:]


@dataclass(frozen=True)
class Region:
    """Character interval associated with a group and optional source line."""

    group: str
    start: int
    end: int
    line: int | None = None


@dataclass(frozen=True)
class Rendered:
    """Unmodified prompt text and attribution regions after chat templating."""

    text: str
    regions: tuple[Region, ...]


def line_units(code: str, limit: int) -> tuple[tuple[int, ...], ...]:
    """Partition original line numbers into consecutive nearly equal units."""
    lines = len(code.splitlines())
    count = min(lines, limit)
    return tuple(
        tuple(range(i * lines // count + 1, (i + 1) * lines // count + 1)) for i in range(count)
    )


@dataclass(frozen=True)
class Prompt:
    """Immutable L2 input with a diagnosis from the original model turn."""

    prompts: TeacherPrompts
    renderer: ChatRenderer
    sample: AcceptedSample
    diagnosis: str
    issue: str
    groups: Mapping[str, tuple[str, ...]]

    def render(self, transform: Callable[[dict[str, str]], dict[str, str]] | None = None) -> str:
        """Render canonical L2 messages with an optional field intervention."""
        return self.renderer.render(
            self.prompts.build(self.sample, "L2", self.diagnosis, self.issue, transform)
        )

    def intervene(self, names: Sequence[str], strategy: PromptPerturbation) -> str:
        """Hide selected content while retaining template and evidence labels."""
        fields = {field for name in names for field in self.groups[name]}

        def transform(values: dict[str, str]) -> dict[str, str]:
            for field in fields:
                if field == "evidence_or_null":
                    values[field] = evidence_content(
                        values[field], lambda part: strategy.replace("evidence_or_null", part)
                    )
                else:
                    values[field] = strategy.replace(field, values[field])
            return values

        return self.render(transform)

    def hide_lines(self, numbers: Sequence[int], replacement: str) -> str:
        """Replace source text while retaining numbered lines and fixed diagnosis."""
        selected = set(numbers)

        def transform(values: dict[str, str]) -> dict[str, str]:
            lines = values[CODE].split("\n")
            for number in selected:
                prefix, _, _ = lines[number - 1].partition(": ")
                lines[number - 1] = f"{prefix}: {replacement}"
            values[CODE] = "\n".join(lines)
            return values

        return self.render(transform)

    def regions(self) -> Rendered:
        """Map prompt content to groups and original line numbers."""
        original = self.render()
        if any(marker in original for marker in ("\ue000", "\ue001", "\ue002")):
            raise ValueError("Prompt contains reserved attribution markers")
        fields = {field: name for name, keys in self.groups.items() for field in keys}

        def transform(values: dict[str, str]) -> dict[str, str]:
            for field in fields:
                values[field] = f"\ue000{field}\ue001{values[field]}\ue002"
            return values

        tagged = self.render(transform)
        regions: list[Region] = []
        parts: list[str] = []
        cursor = removed = 0
        seen: set[str] = set()
        for match in _MARK.finditer(tagged):
            field, value = match.groups()
            seen.add(field)
            start = match.start() - removed
            parts.extend((tagged[cursor : match.start()], value))
            regions.extend(_regions(fields[field], field, value, start))
            cursor = match.end()
            removed += len(match[0]) - len(value)
        parts.append(tagged[cursor:])
        if seen != set(fields) or "".join(parts) != original:
            raise ValueError("Chat template did not preserve tagged prompt content")
        return Rendered(original, tuple(regions))


def _regions(group: str, field: str, value: str, start: int) -> list[Region]:
    if field == CODE:
        return [
            Region(group, start + match.start(1), start + match.end(1), line)
            for line, match in enumerate(_CODE_LINE.finditer(value), 1)
        ]
    if field == "evidence_or_null":
        match = _EVIDENCE.fullmatch(value)
        if match is None:
            raise ValueError("Unexpected M2 evidence layout")
        return [Region(group, start + match.start(i), start + match.end(i)) for i in range(1, 5)]
    return [Region(group, start, start + len(value))]
