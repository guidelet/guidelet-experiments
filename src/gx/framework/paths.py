"""Safe filesystem path helpers shared across experiment modules."""

import hashlib
import re

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_DOT_RUNS = re.compile(r"\.{2,}")
_MAX_READABLE_STEM_LEN = 100


def safe_filename_component(raw: str) -> str:
    """Convert a unit or problem ID into a readable, collision-free filename component."""
    if not raw or not raw.strip():
        raise ValueError("Identifier for filename component must not be empty or whitespace")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    sanitized = _UNSAFE_FILENAME_CHARS.sub("_", raw)
    sanitized = _DOT_RUNS.sub("_", sanitized).lstrip(".")
    if not sanitized or not sanitized.strip("_"):
        sanitized = "unit"
    stem = sanitized[:_MAX_READABLE_STEM_LEN]
    return f"{stem}-{digest}"
