from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional


class Emotion(str, Enum):
    ANGRY = "angry"
    ANXIOUS = "anxious"
    CALM = "calm"
    FRUSTRATED = "frustrated"
    URGENT = "urgent"


class ProblemType(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    LOGISTICS = "logistics"
    ACCOUNT = "account"
    PRODUCT = "product"
    OTHER = "other"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TicketStatus(str, Enum):
    NEW = "new"
    ANALYZING = "analyzing"
    AUTO_REPLIED = "auto_replied"
    ESCALATED = "escalated"
    PENDING_HUMAN = "pending_human"
    RESOLVED = "resolved"
    CLOSED = "closed"


@dataclass
class EmotionResult:
    emotion: Emotion
    confidence: float
    intensity: int
    keywords: list[str] = field(default_factory=list)
    raw_response: str = ""


@dataclass
class ClassificationResult:
    problem_type: ProblemType
    subcategory: str
    complexity_score: float
    confidence: float
    key_entities: list[str] = field(default_factory=list)
    raw_response: str = ""


@dataclass
class AutoReply:
    ticket_id: str
    subject: str
    body: str
    tone: str
    template_id: Optional[str] = None
    generated_at: datetime = field(default_factory=datetime.now)


@dataclass
class Escalation:
    ticket_id: str
    priority: Priority
    urgency_score: float
    reason: str
    suggested_team: str
    summary_for_agent: str
    escalated_at: datetime = field(default_factory=datetime.now)


@dataclass
class Ticket:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    external_id: str = ""
    customer_name: str = ""
    customer_email: str = ""
    subject: str = ""
    body: str = ""
    status: TicketStatus = TicketStatus.NEW
    priority: Priority = Priority.MEDIUM
    emotion: Optional[EmotionResult] = None
    classification: Optional[ClassificationResult] = None
    auto_reply: Optional[AutoReply] = None
    escalation: Optional[Escalation] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    @property
    def needs_escalation(self) -> bool:
        if self.emotion is None or self.classification is None:
            return False
        if self.emotion.emotion in (Emotion.ANGRY, Emotion.URGENT):
            return True
        if self.emotion.intensity >= 8:
            return True
        if self.classification.complexity_score >= 7.0:
            return True
        return False

    @property
    def can_auto_reply(self) -> bool:
        if self.emotion is None or self.classification is None:
            return False
        if self.emotion.intensity >= 7:
            return False
        if self.classification.complexity_score >= 6.0:
            return False
        return True
