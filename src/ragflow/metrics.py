"""Lightweight thread-safe in-process metrics registry with Prometheus & JSON rendering."""
from __future__ import annotations

import threading
from typing import Any, Dict


class MetricsRegistry:
    """Collects operational counters and timings without external dependencies."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, int] = {
            "http_requests_total": 0,
            "http_errors_4xx_total": 0,
            "http_errors_5xx_total": 0,
            "rag_queries_total": 0,
            "rag_cache_hits_total": 0,
            "rag_cache_misses_total": 0,
            "rag_evidence_rejections_total": 0,
            "rag_overview_queries_total": 0,
            "ingest_commits_total": 0,
            "ingest_failures_total": 0,
            "auth_logins_success_total": 0,
            "auth_logins_failed_total": 0,
        }
        self._http_duration_ms_sum: float = 0.0

    def inc(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + value

    def observe_http(self, status_code: int, duration_ms: float) -> None:
        with self._lock:
            self._counters["http_requests_total"] = self._counters.get("http_requests_total", 0) + 1
            if 400 <= status_code < 500:
                self._counters["http_errors_4xx_total"] = (
                    self._counters.get("http_errors_4xx_total", 0) + 1
                )
            elif status_code >= 500:
                self._counters["http_errors_5xx_total"] = (
                    self._counters.get("http_errors_5xx_total", 0) + 1
                )
            self._http_duration_ms_sum += max(0.0, float(duration_ms))

    def snapshot(self, *, degraded: bool = False, indexed_chunks: int = 0) -> Dict[str, Any]:
        with self._lock:
            data: Dict[str, Any] = dict(self._counters)
            reqs = data.get("http_requests_total", 0)
            data["http_avg_duration_ms"] = round(
                (self._http_duration_ms_sum / reqs) if reqs > 0 else 0.0,
                2,
            )
            hits = data.get("rag_cache_hits_total", 0)
            misses = data.get("rag_cache_misses_total", 0)
            lookups = hits + misses
            data["rag_cache_hit_rate"] = round((hits / lookups) if lookups > 0 else 0.0, 4)
        data["runtime_degraded"] = int(bool(degraded))
        data["indexed_chunks"] = int(indexed_chunks)
        return data

    def to_prometheus(self, *, degraded: bool = False, indexed_chunks: int = 0) -> str:
        snap = self.snapshot(degraded=degraded, indexed_chunks=indexed_chunks)
        lines = []
        for key, val in sorted(snap.items()):
            metric_type = "gauge" if key in {"runtime_degraded", "indexed_chunks", "rag_cache_hit_rate", "http_avg_duration_ms"} else "counter"
            lines.append(f"# TYPE ragflow_{key} {metric_type}")
            lines.append(f"ragflow_{key} {val}")
        return "\n".join(lines) + "\n"
