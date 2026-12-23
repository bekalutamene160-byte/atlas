"""RateLimiter — per-client sliding-window rate limiting.

Why: the agent burns real Groq quota (~10-18k tokens per query). A
single client looping `POST /chat` in a script — or a scraper hitting
the public Render URL — can exhaust the 200k TPD free-tier quota in a
dozen requests, which is exactly the "many timeout / rate-limit
errors" class of incident from earlier phases. The limiter protects
the quota AND every other user's latency.

Algorithm: sliding window per client key (IP from the request, or any
caller-supplied key). Fixed-size deque of timestamps — no external
service, no lock files, portable like the rest of ATLAS.

Values chosen for a public demo deployment: 5 requests per 60s window
per client, with a burst allowance via the limiter's `limit` parameter.
Configurable via env (ATLAS_RATE_LIMIT_PER_MINUTE) so operators can
tune without code changes; 0 disables limiting entirely.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

_CLEANUP_EVERY = 512  # prune dead client windows every N checks


@dataclass
class RateLimitResult:
    """Outcome of one rate-limit check.

    Attributes:
        allowed:   Whether the request may proceed.
        remaining: Requests remaining in the current window.
        retry_after_seconds: If blocked, how long until the window
                             frees a slot (for the Retry-After header).
    """

    allowed: bool
    remaining: int = 0
    retry_after_seconds: float = 0.0


class RateLimiter:
    """In-memory sliding-window rate limiter."""

    def __init__(self, limit: int = 5, window_seconds: float = 60.0):
        """
        Args:
            limit:          Max requests per client per window. 0 disables.
            window_seconds: Window length in seconds.
        """
        self.limit = max(0, int(limit))
        self.window_seconds = float(window_seconds)
        self._hits: dict[str, deque[float]] = {}
        self._checks_since_cleanup = 0

    def check(self, key: str, now: Optional[float] = None) -> RateLimitResult:
        """Check (and count) one request for a client key.

        This is check-and-consume: an allowed call uses a slot. Call
        only when a real request is being admitted, not for OPTIONS.

        Args:
            key: Client identity (e.g. request.client.host).
            now: Override for testability (epoch seconds).

        Returns:
            RateLimitResult with allowed/remaining/retry-after.
        """
        if self.limit == 0:
            return RateLimitResult(allowed=True, remaining=-1)

        current = now if now is not None else time.monotonic()
        cutoff = current - self.window_seconds

        window = self._hits.setdefault(key, deque())
        while window and window[0] <= cutoff:
            window.popleft()

        if len(window) >= self.limit:
            oldest = window[0]
            retry_after = max(0.0, oldest + self.window_seconds - current)
            self._maybe_cleanup()
            return RateLimitResult(
                allowed=False,
                remaining=0,
                retry_after_seconds=retry_after,
            )

        window.append(current)
        self._maybe_cleanup()
        return RateLimitResult(
            allowed=True,
            remaining=self.limit - len(window),
        )

    def _maybe_cleanup(self) -> None:
        """Occasionally drop stale client windows to bound memory."""
        self._checks_since_cleanup += 1
        if self._checks_since_cleanup < _CLEANUP_EVERY:
            return
        self._checks_since_cleanup = 0
        cutoff = time.monotonic() - self.window_seconds
        stale = [
            k for k, w in self._hits.items()
            if not w or w[-1] <= cutoff
        ]
        for k in stale:
            del self._hits[k]
