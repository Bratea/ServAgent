from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Callable, Dict, List, Optional


@dataclass
class MetricSnapshot:
    name: str
    value: float
    labels: Dict[str, str] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class MetricsCollector:
    """Thread-safe in-memory metrics collector with Prometheus-style counters and histograms."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = defaultdict(float)
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._snapshots: List[MetricSnapshot] = []
        self._start_time = time.time()

    # -- Counters --
    def increment(self, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            key = self._make_key(name, labels)
            self._counters[key] += value

    def get_counter(self, name: str, labels: Optional[Dict[str, str]] = None) -> float:
        with self._lock:
            return self._counters[self._make_key(name, labels)]

    # -- Gauges --
    def set_gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            self._gauges[self._make_key(name, labels)] = value

    def get_gauge(self, name: str, labels: Optional[Dict[str, str]] = None) -> float:
        with self._lock:
            return self._gauges.get(self._make_key(name, labels), 0.0)

    # -- Histograms --
    def observe(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            self._histograms[self._make_key(name, labels)].append(value)
            self._snapshots.append(MetricSnapshot(name=name, value=value, labels=labels or {}))

    def get_histogram_stats(self, name: str, labels: Optional[Dict[str, str]] = None) -> Dict[str, float]:
        with self._lock:
            values = self._histograms.get(self._make_key(name, labels), [])
            if not values:
                return {"count": 0, "sum": 0, "avg": 0, "min": 0, "max": 0}
            return {
                "count": len(values),
                "sum": sum(values),
                "avg": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
            }

    # -- Tracking helpers --
    def track_ticket_processed(self, status: str, processing_time_ms: float, tokens_used: int = 0) -> None:
        self.increment("tickets_total", labels={"status": status})
        self.observe("ticket_processing_time_ms", processing_time_ms, labels={"status": status})
        if tokens_used > 0:
            self.increment("tokens_consumed_total", float(tokens_used))

    def track_emotion(self, emotion: str) -> None:
        self.increment("emotion_detected_total", labels={"emotion": emotion})

    def track_classification(self, problem_type: str) -> None:
        self.increment("problem_type_total", labels={"type": problem_type})

    def track_escalation(self, priority: str) -> None:
        self.increment("escalations_total", labels={"priority": priority})

    def track_auto_reply(self, template_id: str = "custom") -> None:
        self.increment("auto_replies_total", labels={"template": template_id})

    # -- Snapshot for dashboard --
    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            uptime = time.time() - self._start_time
            total_tickets = sum(
                v for k, v in self._counters.items() if k.startswith("tickets_total")
            )
            total_tokens = self._counters.get(self._make_key("tokens_consumed_total"), 0.0)
            auto_replies = sum(
                v for k, v in self._counters.items() if k.startswith("auto_replies_total")
            )
            escalations = sum(
                v for k, v in self._counters.items() if k.startswith("escalations_total")
            )
            return {
                "uptime_seconds": uptime,
                "total_tickets_processed": int(total_tickets),
                "total_tokens_consumed": int(total_tokens),
                "auto_reply_count": int(auto_replies),
                "escalation_count": int(escalations),
                "auto_reply_rate": (
                    auto_replies / max(total_tickets, 1)
                ),
                "avg_processing_time_ms": self.get_histogram_stats("ticket_processing_time_ms")["avg"],
            }

    # -- Helpers --
    @staticmethod
    def _make_key(name: str, labels: Optional[Dict[str, str]] = None) -> str:
        if not labels:
            return name
        sorted_labels = "|".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}[{sorted_labels}]"

    def latency_tracker(self, metric_name: str) -> Callable[[], Callable[[], float]]:
        """Context-manager style: with collector.latency_tracker('x')() as done: ... done()"""
        def _track() -> Callable[[], float]:
            t0 = time.time()
            return lambda: (lambda elapsed: (
                self.observe(metric_name, elapsed * 1000),
                elapsed * 1000,
            )[-1])(time.time() - t0)
        return _track


_metrics: Optional[MetricsCollector] = None


def get_metrics() -> MetricsCollector:
    global _metrics
    if _metrics is None:
        _metrics = MetricsCollector()
    return _metrics
