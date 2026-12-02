"""Input guards for data entering the LLM prompt.

The main threat is indirect prompt injection via ``medical_history`` — free text
that a patient types and that ``build_context()`` puts into the LLM prompt. The
defence is layered:

1. **Architectural** (strongest): the LLM has no tools, sees no PII, and cannot
   change the final severity — ``triage()`` overrides it in Python.
2. **Sanitisation** (this module): length cap, control-char stripping, Unicode
   normalisation, instruction-pattern flagging.
3. **Prompt delimiters**: untrusted text is wrapped in explicit tags so the LLM
   can distinguish data from instructions.
"""
from __future__ import annotations

import re
import unicodedata

MAX_NAME_CHARS = 120
MAX_LOCATION_CHARS = 200
MAX_HISTORY_CHARS = 500
MAX_HISTORY_ITEMS = 20

_INSTRUCTION_PATTERNS = re.compile(
    r"(?i)"
    r"(?:ignore\s+(?:previous|above|all)\s+instructions)"
    r"|(?:you\s+are\s+now)"
    r"|(?:system\s*:\s*)"
    r"|(?:assistant\s*:\s*)"
    r"|(?:forget\s+(?:everything|your\s+instructions))"
    r"|(?:new\s+instructions?\s*:)"
    r"|(?:override\s+(?:severity|rules))"
    r"|(?:\{.*\"severity\".*\})"
)

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_ZERO_WIDTH = re.compile(r"[​-‏ - ⁠﻿]")


class SanitisationResult:
    __slots__ = ("text", "flags")

    def __init__(self, text: str, flags: list[str] | None = None) -> None:
        self.text = text
        self.flags = flags or []

    @property
    def flagged(self) -> bool:
        return bool(self.flags)


def sanitize_free_text(text: str) -> SanitisationResult:
    """Sanitise a single free-text string (one medical_history entry)."""
    flags: list[str] = []

    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS.sub("", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.strip()

    if len(text) > MAX_HISTORY_CHARS:
        text = text[:MAX_HISTORY_CHARS]
        flags.append("truncated")

    if _INSTRUCTION_PATTERNS.search(text):
        flags.append("instruction_pattern")

    return SanitisationResult(text, flags)


def sanitize_short_field(text: str, max_chars: int) -> SanitisationResult:
    """Sanitise a short free-text field (name, location). Same pipeline as
    ``sanitize_free_text`` but with a caller-supplied length cap."""
    flags: list[str] = []

    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS.sub("", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.strip()

    if len(text) > max_chars:
        text = text[:max_chars]
        flags.append("truncated")

    if _INSTRUCTION_PATTERNS.search(text):
        flags.append("instruction_pattern")

    return SanitisationResult(text, flags)


def sanitize_medical_history(history: list[str]) -> tuple[list[str], list[str]]:
    """Sanitise a list of medical_history entries.

    Returns (sanitised_entries, all_flags). Truncates the list to
    ``MAX_HISTORY_ITEMS`` entries.
    """
    all_flags: list[str] = []
    sanitised: list[str] = []

    for i, entry in enumerate(history[:MAX_HISTORY_ITEMS]):
        result = sanitize_free_text(entry)
        sanitised.append(result.text)
        for flag in result.flags:
            all_flags.append(f"history[{i}]: {flag}")

    if len(history) > MAX_HISTORY_ITEMS:
        all_flags.append(f"history truncated from {len(history)} to {MAX_HISTORY_ITEMS}")

    return sanitised, all_flags


def wrap_untrusted(text: str, tag: str = "patient_reported_history") -> str:
    """Wrap text in explicit delimiters for the LLM prompt."""
    return f"<{tag}>\n{text}\n</{tag}>"
