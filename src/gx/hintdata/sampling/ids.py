"""Normalize contest/index IDs for joining Codeforces sources."""

import re

_CODEFORCES_ID = re.compile(r"(?:codeforces-)?([0-9]+)/?([A-Z][A-Z0-9]*)", re.IGNORECASE)


def codeforces_id(value: str) -> str:
    match = _CODEFORCES_ID.fullmatch(value)
    if match is None:
        return value
    contest, index = match.groups()
    return f"{contest}/{index.upper()}"
