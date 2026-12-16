"""Monitoring for the app: one JSON log line per request, recent error rate and an alert.

Plate texts are never logged, because a plate can identify a person.
"""

import json
import logging
from collections import deque

import numpy as np

log = logging.getLogger("monitor")


class Monitor:
    def __init__(self, window: int = 100, max_error_rate: float = 0.1, min_requests: int = 10):
        self.requests = deque(maxlen=window)  # only the most recent requests count
        self.max_error_rate = max_error_rate
        self.min_requests = min_requests  # one early error must not raise an alert

    def record(self, seconds: float, scores: list[float] | None = None, error: str | None = None) -> None:
        """scores: reading confidence of each plate. error: name of the exception if the request failed."""
        entry = {
            "seconds": round(seconds, 3),
            "plates": len(scores or []),
            "mean_score": round(float(np.mean(scores)), 3) if scores else None,
            "error": error,
        }
        self.requests.append(entry)
        log.info(json.dumps(entry))
        if self.alert:
            log.warning("ALERT: error rate %.0f%%", 100 * self.error_rate)

    @property
    def error_rate(self) -> float:
        return sum(r["error"] is not None for r in self.requests) / max(1, len(self.requests))

    @property
    def alert(self) -> bool:
        return len(self.requests) >= self.min_requests and self.error_rate > self.max_error_rate

    def summary(self) -> str:
        """Markdown line for the app."""
        done = [r for r in self.requests if r["error"] is None]
        if not done:
            return "No successful requests yet."
        empty = sum(r["plates"] == 0 for r in done) / len(done)
        status = "⚠️ **High error rate**" if self.alert else "✅ OK"
        return (
            f"{status} · last {len(self.requests)} requests · errors {self.error_rate:.0%} · "
            f"median time {np.median([r['seconds'] for r in done]):.2f} s · no plate found {empty:.0%}"
        )
