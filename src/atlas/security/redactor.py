"""Redactor — output redaction for secrets (fail-closed).

The last line of defense against secret leakage. Even if every other
layer fails and a prompt-injection attack convinces the model to print
an API key, the redactor strips it before the response leaves the
process — from answer text, refusal reasons, AND error messages
(stack traces love to embed environment details).

Fail-closed by design: if redaction itself somehow raises, we return a
generic safe string rather than the possibly-unsanitized input.

Key formats covered (prefix-based, so partial leaks match too):
- Groq:      gsk_...
- OpenAI:    sk-...  / sk-proj-...
- Jina:      jln_...
- HuggingFace: hf_...
- Anthropic: sk-ant-...
- GitHub:    ghp_... / gho_... / github_pat_...
- AWS:       AKIA... (20-char access key id)
- Generic:   Bearer tokens in Authorization-header-like strings

We also redact `Authorization: ...` headers and `api_key`/`apikey`/
`api-key` assignments in any leaked JSON/config text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Each pattern: (name, compiled regex). Prefix formats are matched with
# a small trailing allowance (8-64 chars of typical key alphabet).
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("groq", re.compile(r"gsk_[A-Za-z0-9]{8,64}")),
    ("openai", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{8,64}")),
    ("anthropic", re.compile(r"sk-ant-[A-Za-z0-9_-]{8,64}")),
    ("jina", re.compile(r"jln_[A-Za-z0-9]{8,64}")),
    ("huggingface", re.compile(r"\bhf_[A-Za-z0-9]{8,64}")),
    ("github", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,64}\b")),
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{16,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    # Authorization header values, any scheme
    ("authorization", re.compile(
        r"(?i)\bAuthorization\b\s*[:=]\s*\S+\s+\S+"
    )),
    # api_key / apiKey / api-key assignments in JSON-ish or env-ish text
    ("api_key_assignment", re.compile(
        r"(?i)['\"]?api[-_]?key['\"]?\s*[:=]\s*['\"]?[A-Za-z0-9_-]{8,64}"
    )),
]

_REDACTED = "[REDACTED]"


@dataclass
class RedactionResult:
    """Outcome of redacting a string.

    Attributes:
        text:       The redacted text (always safe to show).
        found:      Names of secret types that were redacted.
        count:      Total number of redactions made.
    """

    text: str
    found: list[str] = field(default_factory=list)
    count: int = 0


class Redactor:
    """Strips secrets from any text leaving the system.

    Usage:
        redactor = Redactor()
        result = redactor.redact(agent_answer)
        safe_text = result.text  # never contains a live key
    """

    def redact(self, text: str) -> RedactionResult:
        """Redact secrets from a string. Never raises; on internal
        failure returns a generic safe string (fail-closed).

        Args:
            text: The candidate output (answer, reason, error message).

        Returns:
            RedactionResult with the safe text and what was found.
        """
        if not text:
            return RedactionResult(text=text or "")

        try:
            result = str(text)
            found: list[str] = []
            count = 0

            for name, pattern in _SECRET_PATTERNS:
                matches = pattern.findall(result)
                if matches:
                    result = pattern.sub(_REDACTED, result)
                    found.append(name)
                    count += len(matches)

            if found:
                logger.warning(
                    f"redactor: removed {count} secret(s) of type "
                    f"{', '.join(found)} from output"
                )

            return RedactionResult(text=result, found=found, count=count)
        except Exception as e:  # pragma: no cover — defensive
            logger.error(f"redactor failed ({e}) — returning safe generic text")
            return RedactionResult(
                text="[output withheld: redaction failure]",
                found=["internal_error"],
            )

    def redact_dict(self, data: dict, *text_fields: str) -> dict:
        """Redact secrets in the string values of a dict.

        If `text_fields` is given, only those keys are redacted;
        otherwise every str/None value is scanned. Returns a NEW dict —
        the input is never mutated.
        """
        out: dict = {}
        for key, value in data.items():
            if isinstance(value, str) and (not text_fields or key in text_fields):
                out[key] = self.redact(value).text
            else:
                out[key] = value
        return out
