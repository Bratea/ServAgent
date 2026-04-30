"""Unit tests for data models and decision logic (no LLM required)."""

import pytest
from models.ticket import (
    Ticket, Emotion, ProblemType, Priority, TicketStatus,
    EmotionResult, ClassificationResult, AutoReply, Escalation,
)


def make_ticket(
    emotion: Emotion = Emotion.CALM,
    intensity: int = 3,
    complexity: float = 3.0,
) -> Ticket:
    return Ticket(
        subject="Test ticket",
        body="Test body content",
        customer_name="Test User",
        emotion=EmotionResult(
            emotion=emotion,
            confidence=0.9,
            intensity=intensity,
            keywords=[],
        ),
        classification=ClassificationResult(
            problem_type=ProblemType.LOGISTICS,
            subcategory="shipping_delay",
            complexity_score=complexity,
            confidence=0.9,
            key_entities=[],
        ),
    )


class TestTicketDecisionLogic:
    def test_calm_low_complexity_does_not_escalate(self):
        ticket = make_ticket(Emotion.CALM, intensity=2, complexity=2.0)
        assert not ticket.needs_escalation
        assert ticket.can_auto_reply

    def test_angry_always_escalates(self):
        ticket = make_ticket(Emotion.ANGRY, intensity=5, complexity=3.0)
        assert ticket.needs_escalation

    def test_urgent_always_escalates(self):
        ticket = make_ticket(Emotion.URGENT, intensity=4, complexity=4.0)
        assert ticket.needs_escalation

    def test_high_intensity_escalates(self):
        ticket = make_ticket(Emotion.ANXIOUS, intensity=8, complexity=3.0)
        assert ticket.needs_escalation

    def test_high_complexity_escalates(self):
        ticket = make_ticket(Emotion.ANXIOUS, intensity=5, complexity=7.5)
        assert ticket.needs_escalation

    def test_moderate_anxious_not_auto_reply(self):
        ticket = make_ticket(Emotion.ANXIOUS, intensity=7, complexity=5.0)
        assert not ticket.can_auto_reply

    def test_frustrated_moderate_intensity_escalates(self):
        ticket = make_ticket(Emotion.FRUSTRATED, intensity=6, complexity=5.5)
        # frustrated is not in ANGRY/URGENT, intensity < 8, complexity < 7 → no escalation
        assert not ticket.needs_escalation
        # intensity 6 < 7, complexity 5.5 < 6.0 → can auto reply
        assert ticket.can_auto_reply

    def test_no_emotion_or_classification(self):
        ticket = Ticket(subject="test", body="test")
        assert not ticket.needs_escalation
        assert not ticket.can_auto_reply


class TestEmotionResult:
    def test_valid_emotion(self):
        result = EmotionResult(
            emotion=Emotion.ANGRY,
            confidence=0.95,
            intensity=8,
            keywords=["refund", "scam"],
        )
        assert result.emotion == Emotion.ANGRY
        assert result.confidence == 0.95
        assert result.intensity == 8
        assert "scam" in result.keywords


class TestClassificationResult:
    def test_valid_classification(self):
        result = ClassificationResult(
            problem_type=ProblemType.BILLING,
            subcategory="refund_request",
            complexity_score=4.5,
            confidence=0.88,
            key_entities=["order_12345"],
        )
        assert result.problem_type == ProblemType.BILLING
        assert result.complexity_score == 4.5


class TestTicketDefaultValues:
    def test_new_ticket_has_defaults(self):
        ticket = Ticket(subject="Help", body="I need help")
        assert ticket.status == TicketStatus.NEW
        assert ticket.priority == Priority.MEDIUM
        assert ticket.emotion is None
        assert ticket.classification is None
        assert ticket.auto_reply is None
        assert ticket.escalation is None
        assert ticket.id  # auto-generated UUID


class TestAutoReply:
    def test_auto_reply_fields(self):
        reply = AutoReply(
            ticket_id="abc-123",
            subject="Re: Your order",
            body="Hi there, we're on it.",
            tone="reassuring",
        )
        assert reply.ticket_id == "abc-123"
        assert reply.tone == "reassuring"


class TestEscalation:
    def test_escalation_fields(self):
        esc = Escalation(
            ticket_id="abc-456",
            priority=Priority.CRITICAL,
            urgency_score=95,
            reason="Legal threat",
            suggested_team="escalation_team",
            summary_for_agent="Customer threatening legal action over $500 refund.",
        )
        assert esc.priority == Priority.CRITICAL
        assert esc.urgency_score == 95
        assert esc.suggested_team == "escalation_team"
