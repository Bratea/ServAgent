"""Unit tests for utilities (no LLM required)."""

from utils.metrics import MetricsCollector


class TestMetricsCollector:
    def test_counter_increment(self):
        m = MetricsCollector()
        m.increment("test_counter", value=5)
        assert m.get_counter("test_counter") == 5
        m.increment("test_counter")
        assert m.get_counter("test_counter") == 6

    def test_counter_with_labels(self):
        m = MetricsCollector()
        m.increment("tickets", labels={"status": "auto_replied"})
        m.increment("tickets", labels={"status": "escalated"})
        assert m.get_counter("tickets", labels={"status": "auto_replied"}) == 1
        assert m.get_counter("tickets", labels={"status": "escalated"}) == 1

    def test_gauge_set_get(self):
        m = MetricsCollector()
        m.set_gauge("active_tickets", 42)
        assert m.get_gauge("active_tickets") == 42

    def test_histogram_stats(self):
        m = MetricsCollector()
        for v in [100, 200, 300, 400, 500]:
            m.observe("latency_ms", v)
        stats = m.get_histogram_stats("latency_ms")
        assert stats["count"] == 5
        assert stats["sum"] == 1500
        assert stats["avg"] == 300.0
        assert stats["min"] == 100.0
        assert stats["max"] == 500.0

    def test_histogram_empty(self):
        m = MetricsCollector()
        stats = m.get_histogram_stats("nonexistent")
        assert stats["count"] == 0
        assert stats["avg"] == 0

    def test_track_ticket_processed(self):
        m = MetricsCollector()
        m.track_ticket_processed("auto_replied", 250.0, tokens_used=1500)
        assert m.get_counter("tickets_total", {"status": "auto_replied"}) == 1
        assert m.get_histogram_stats("ticket_processing_time_ms", {"status": "auto_replied"})["avg"] == 250.0
        assert m.get_counter("tokens_consumed_total") == 1500

    def test_track_emotion(self):
        m = MetricsCollector()
        m.track_emotion("angry")
        m.track_emotion("angry")
        m.track_emotion("calm")
        assert m.get_counter("emotion_detected_total", {"emotion": "angry"}) == 2
        assert m.get_counter("emotion_detected_total", {"emotion": "calm"}) == 1

    def test_track_escalation(self):
        m = MetricsCollector()
        m.track_escalation("critical")
        m.track_escalation("high")
        assert m.get_counter("escalations_total", {"priority": "critical"}) == 1
        assert m.get_counter("escalations_total", {"priority": "high"}) == 1

    def test_get_summary(self):
        m = MetricsCollector()
        m.increment("tickets_total")
        m.increment("auto_replies_total")
        m.increment("tokens_consumed_total", 2000)
        summary = m.get_summary()
        assert summary["total_tickets_processed"] == 1
        assert summary["total_tokens_consumed"] == 2000
        assert summary["auto_reply_count"] == 1
        assert summary["escalation_count"] == 0
        assert "uptime_seconds" in summary
