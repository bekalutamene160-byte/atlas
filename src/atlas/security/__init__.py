"""Security primitives for ATLAS — Phase 3.

This package provides the defense-in-depth layers that sit between the
public HTTP API and the agent core:

1. `sanitizer`  — input sanitization for user queries (control chars,
                  null bytes, prompt-injection probes).
2. `redactor`   — output redaction so a prompt-injection attack can never
                  echo an API key back to the client.
3. `ratelimit`  — per-client sliding-window rate limiting protecting the
                  Groq TPD quota from a single abusive client.
4. `scanner`    — pattern-based detection of injection attempts in
                  retrieved evidence, for tracing and refusal decisions.

Design principles:
- Pure functions / small classes with NO framework dependencies — usable
  from the agent loop, the API layer, and tests alike.
- Fail-closed for redaction (over-redact rather than leak), fail-open
  for sanitization (strip weird bytes, keep the user's words).
- Everything is deterministic and unit-testable offline.
"""

from atlas.security.redactor import Redactor, RedactionResult
from atlas.security.sanitizer import Sanitizer, SanitizeResult
from atlas.security.scanner import InjectionScanner, ScanResult
from atlas.security.ratelimit import RateLimiter, RateLimitResult

__all__ = [
    "Redactor",
    "RedactionResult",
    "Sanitizer",
    "SanitizeResult",
    "InjectionScanner",
    "ScanResult",
    "RateLimiter",
    "RateLimitResult",
]
