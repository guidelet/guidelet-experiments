import re
from collections.abc import Iterable, Iterator
from typing import Literal, Protocol

from .config import Rules

Decision = Literal["kept", "code_block", "reference_overlap", "not_vietnamese"]


class LanguageDetector(Protocol):
    def vietnamese(self, text: str, threshold: float) -> bool: ...


class HintFilter:
    def __init__(self, rules: Rules, language: LanguageDetector) -> None:
        self.rules = rules
        self.language = language
        self.fence = re.compile(rules.fence_pattern)
        self.code_line = re.compile(rules.code_line_pattern)
        self.tokens = re.compile(rules.token_pattern)
        self.backtick = re.compile(rules.backtick_pattern)
        self.identifiers = re.compile(rules.identifier_pattern)
        if self.tokens.match(""):
            raise ValueError("Token pattern must not match the empty string")

    def _code_block(self, hint: str) -> bool:
        if self.fence.search(hint):
            return True
        consecutive = 0
        for line in hint.splitlines():
            consecutive = consecutive + 1 if self.code_line.fullmatch(line) else 0
            if consecutive >= self.rules.consecutive_code_lines:
                return True
        return False

    def _windows(self, text: str) -> Iterator[tuple[str, ...]]:
        tokens = [match[0] for match in self.tokens.finditer(text)]
        width = self.rules.overlap_tokens
        for start in range(len(tokens) - width + 1):
            yield tuple(tokens[start : start + width])

    def _overlap(self, hint: str, code: str, references: Iterable[str]) -> bool:
        new_windows = set(self._windows(hint)).difference(self._windows(code))
        return bool(new_windows) and any(
            window in new_windows for reference in references for window in self._windows(reference)
        )

    def _language_text(self, hint: str, code: str) -> str:
        text = self.backtick.sub(" ", hint)
        code_words = set(re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", code))
        text = re.sub(
            r"\b[A-Za-z_][A-Za-z_0-9]*\b",
            lambda word: " " if word[0] in code_words else word[0],
            text,
        )
        return self.identifiers.sub(" ", text).strip()

    def has_code_leak(self, hint: str, code: str, references: Iterable[str]) -> bool:
        return self._code_block(hint) or self._overlap(hint, code, references)

    def is_vietnamese(self, hint: str, code: str) -> bool:
        text = self._language_text(hint, code)
        return bool(text) and self.language.vietnamese(text, self.rules.vietnamese_confidence)

    def evaluate(self, hint: str, code: str, references: Iterable[str]) -> Decision:
        if self._code_block(hint):
            return "code_block"
        if self._overlap(hint, code, references):
            return "reference_overlap"
        if not self.is_vietnamese(hint, code):
            return "not_vietnamese"
        return "kept"
