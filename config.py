from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class LLMConfig:
    model: str = os.getenv("LLM_MODEL", "gpt-4o")
    api_key: str = os.getenv("OPENAI_API_KEY", "")
    base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout: int = 60


@dataclass
class AgentConfig:
    name: str
    system_message: str
    llm: LLMConfig = field(default_factory=LLMConfig)
    max_turns: int = 3


@dataclass
class TicketSystemConfig:
    api_base_url: str = os.getenv("TICKET_API_URL", "http://localhost:8080/api")
    api_key: str = os.getenv("TICKET_API_KEY", "")
    webhook_secret: str = os.getenv("WEBHOOK_SECRET", "")
    poll_interval_seconds: int = 30
    batch_size: int = 10


@dataclass
class NotificationConfig:
    slack_webhook: str = os.getenv("SLACK_WEBHOOK_URL", "")
    email_smtp_host: str = os.getenv("SMTP_HOST", "smtp.example.com")
    email_smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
    email_from: str = os.getenv("EMAIL_FROM", "support@example.com")


@dataclass
class ThresholdConfig:
    max_emotion_intensity_for_auto_reply: int = 6
    max_complexity_for_auto_reply: float = 6.0
    min_confidence_for_auto_send: float = 0.85
    escalation_cooldown_minutes: int = 5


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    ticket_system: TicketSystemConfig = field(default_factory=TicketSystemConfig)
    notification: NotificationConfig = field(default_factory=NotificationConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    metrics_port: int = int(os.getenv("METRICS_PORT", "9090"))
    max_concurrent_tickets: int = 20

    @property
    def llm_config_list(self) -> List[Dict[str, Any]]:
        return [{
            "model": self.llm.model,
            "api_key": self.llm.api_key,
            "base_url": self.llm.base_url,
            "temperature": self.llm.temperature,
            "max_tokens": self.llm.max_tokens,
            "timeout": self.llm.timeout,
        }]


_default_config: Config | None = None


def get_config() -> Config:
    global _default_config
    if _default_config is None:
        _default_config = Config()
    return _default_config
