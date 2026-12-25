"""What one person may ask for. Anyone can write to the bot, so every number here has a ceiling."""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque

JOB_SECONDS = int(os.environ.get("BOT_JOB_SECONDS", 120))        # wall-clock time of one job
JOB_MEMORY_MB = int(os.environ.get("BOT_JOB_MEMORY_MB", 1500))   # memory of one job
JOB_THREADS = os.environ.get("BOT_JOB_THREADS", "2")               # processor threads of one job
JOBS_AT_ONCE = int(os.environ.get("BOT_JOBS_AT_ONCE", 1))        # jobs that run side by side
QUEUE = int(os.environ.get("BOT_QUEUE", 30))                     # jobs that wait, of everybody together
PER_PERSON = 2                                                   # jobs of one person that wait or run
PER_HOUR = int(os.environ.get("BOT_JOBS_PER_HOUR", 20))          # jobs of one person in an hour
MESSAGES_PER_MINUTE = 40                                         # messages of one person that get an answer


class Rate:
    """At most ``n`` events per ``seconds`` for each key."""

    def __init__(self, n: int, seconds: float, clock=time.monotonic):
        self.n, self.seconds, self._clock = n, seconds, clock
        self._seen, self._lock = defaultdict(deque), threading.Lock()

    def _recent(self, key):
        q, now = self._seen[key], self._clock()
        while q and now - q[0] >= self.seconds:
            q.popleft()
        return q

    def allow(self, key) -> bool:
        with self._lock:
            if len(self._seen) > 10_000:                          # forget people who are gone
                for k in list(self._seen):
                    if not self._recent(k):
                        del self._seen[k]
            q = self._recent(key)
            if len(q) >= self.n:
                return False
            q.append(self._clock())
            return True

    def wait(self, key) -> float:
        """Seconds until the next event is allowed."""
        with self._lock:
            q = self._recent(key)
            return 0.0 if len(q) < self.n else max(0.0, self.seconds - (self._clock() - q[0]))
