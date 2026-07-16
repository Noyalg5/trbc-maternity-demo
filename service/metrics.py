"""In-memory request count/latency tracking, exposed at GET /metrics.

Demo scale: a plain in-process store is enough here. Swapping to a real
metrics backend (Prometheus, etc.) means replacing MetricsStore's internals
behind the same record()/snapshot() interface — the middleware and /metrics
route don't need to change.
"""

from __future__ import annotations

import time
from collections import defaultdict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request


class MetricsStore:
    def __init__(self) -> None:
        self._latencies_ms: dict[str, list[float]] = defaultdict(list)

    def record(self, path: str, latency_ms: float) -> None:
        self._latencies_ms[path].append(latency_ms)

    def snapshot(self) -> dict:
        snapshot = {}
        for path, latencies in self._latencies_ms.items():
            sorted_latencies = sorted(latencies)
            n = len(sorted_latencies)
            p95_idx = min(n - 1, int(round(0.95 * (n - 1))))
            snapshot[path] = {
                "count": n,
                "avg_latency_ms": round(sum(sorted_latencies) / n, 2),
                "p95_latency_ms": round(sorted_latencies[p95_idx], 2),
            }
        return snapshot


metrics_store = MetricsStore()


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = (time.perf_counter() - start) * 1000
        metrics_store.record(request.url.path, latency_ms)
        return response
