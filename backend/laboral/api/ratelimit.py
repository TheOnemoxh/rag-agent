"""In-memory sliding-window rate limits per client.

One API process serves the demo, so memory is enough; behind several replicas this
would move to Redis or PostgreSQL.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class RateLimiter:
    per_minute: int
    per_day: int
    _hits: dict[str, deque[float]] = field(default_factory=lambda: defaultdict(deque))
    _last_purge: float = 0.0

    def check(self, key: str, now: float | None = None) -> float | None:
        """Record a hit and return None, or return the seconds to wait if over a limit."""
        now = time.monotonic() if now is None else now
        if now - self._last_purge >= 3600:
            self.purge(now)
        hits = self._hits[key]
        while hits and now - hits[0] >= 86_400:
            hits.popleft()
        last_minute = sum(1 for t in hits if now - t < 60)
        if last_minute >= self.per_minute:
            oldest = next(t for t in hits if now - t < 60)
            return 60 - (now - oldest)
        if len(hits) >= self.per_day:
            return 86_400 - (now - hits[0])
        hits.append(now)
        return None

    def purge(self, now: float | None = None) -> None:
        """Forget clients with no hit in the last day, so memory follows active clients."""
        now = time.monotonic() if now is None else now
        self._last_purge = now
        for key in [k for k, hits in self._hits.items() if not hits or now - hits[-1] >= 86_400]:
            del self._hits[key]

    def reset(self) -> None:
        self._hits.clear()
