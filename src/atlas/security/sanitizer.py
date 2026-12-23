"""Sanitizer — input sanitization for user queries.

Sits at the API boundary (before the query reaches the agent). Unlike
redaction, sanitization is fail-OPEN: we strip hostile or malformed
bytes but preserve the user's words. A maintenance engineer typing a
weird part number should never have their query rejected.

What it strips / normalizes:
1. Control characters (except \\n and \\t, which carry meaning) and null
   bytes — these can confuse LLM tokenizers and log viewers.
2. Zero-width and bidi-override Unicode — a classic vector for hiding
   injection text inside a seemingly innocent query ("Trojan Source").
3. Excessive whitespace (6+ consecutive newlines collapse to 3).
4. Fake <evidence> tags in the USER query: the only legitimate place
   <evidence> content is assembled is inside the synthesizer/critic
   prompts. A user (or an attacker) closing the tag early is how
   delimiter-breaking injections smuggle text into the prompt. The tag
   is neutralized to a visible &lt;evidence&gt; form so the agent can
   still quote it as data if relevant.

What it does NOT do:
- No keyword blocking ("ignore previous instructions" is still a legal
  English question about injection attacks). Detection of injection
  INTENT is the scanner's job; the sanitizer only removes the ability
  to break out of the prompt's data regions.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Control chars except \n (\x0a) and \t (\x09)
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# Zero-width chars + bidi overrides + other invisible format chars.
# Cleared via unicodedata category "Cf" (format) which covers:
#   U+200B..200F (zero-width, LRM/RLM), U+202A..202E (bidi overrides),
#   U+2066..2069 (isolates), U+FEFF (BOM).
_FAKE_EVIDENCE_TAG = re.compile(r"<\s*/?\s*evidence\s*>", re.IGNORECASE)

_EXCESS_NEWLINES = re.compile(r"\n{6,}")


@dataclass
class SanitizeResult:
    """Outcome of sanitizing a user query.

    Attributes:
        text:        The sanitized text (always valid, possibly empty).
        modified:    True if anything was stripped or normalized.
        removed:     Human-readable description of what was removed
                     (safe for logs; never contains the removed bytes).
    """

    text: str
    modified: bool
    removed: str = ""


class Sanitizer:
    """Sanitizes user queries before they reach the agent."""

    def sanitize(self, text: str) -> SanitizeResult:
        """Sanitize a user query.

        Args:
            text: The raw user input.

        Returns:
            SanitizeResult with the cleaned text and a description of
            what was removed. Never raises.
        """
        removed: list[str] = []
        result = text

        if not text:
            return SanitizeResult(text="", modified=False)

        # 1. Control characters and null bytes
        cleaned = _CONTROL_CHARS.sub("", result)
        if cleaned != result:
            removed.append("control characters")
        result = cleaned

        # 2. Invisible / bidi format characters (Trojan Source defense)
        cleaned = "".join(
            ch for ch in result
            if unicodedata.category(ch) != "Cf"
        )
        if cleaned != result:
            removed.append("invisible unicode")
        result = cleaned

        # 3. Fake <evidence> tags (delimiter-breaking defense)
        cleaned = _FAKE_EVIDENCE_TAG.sub("[evidence-tag]", result)
        if cleaned != result:
            removed.append("evidence tag")
        result = cleaned

        # 4. Excessive newlines
        cleaned = _EXCESS_NEWLINES.sub("\n\n\n", result)
        if cleaned != result:
            removed.append("excessive whitespace")
        result = cleaned

        # 5. Normalize to NFC so visually identical strings compare equal
        #    downstream (retrieval caches, dedup, tracing).
        cleaned = unicodedata.normalize("NFC", result)
        if cleaned != result:
            removed.append("unicode normalization")
        result = cleaned

        return SanitizeResult(
            text=result,
            modified=len(removed) > 0,
            removed=", ".join(removed),
        )
