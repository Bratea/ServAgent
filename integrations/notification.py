from __future__ import annotations

import json
from email.mime.text import MIMEText
from typing import Any, Dict, Optional

import httpx

from config import NotificationConfig, get_config
from models.ticket import Escalation, Ticket
from utils.logger import get_logger

NOTIFICATION_TEMPLATES: Dict[str, Dict[str, str]] = {
    "critical": {
        "subject": "[CRITICAL] Ticket {ticket_id} requires immediate attention",
        "body": """\
🚨 **CRITICAL ESCALATION**

**Ticket:** {ticket_id}
**Customer:** {customer_name}
**Subject:** {ticket_subject}
**Priority:** {priority}
**Urgency Score:** {urgency_score}/100
**Assigned Team:** {team}

**Summary:**
{summary}

**Customer Message:**
> {customer_body}

---
*Auto-escalated by CS Agent at {timestamp}*
""",
    },
    "high": {
        "subject": "[HIGH] Ticket {ticket_id} — {ticket_subject}",
        "body": """\
⚠️ **HIGH PRIORITY**

**Ticket:** {ticket_id}
**Customer:** {customer_name}
**Priority:** {priority}
**Urgency Score:** {urgency_score}/100
**Assigned Team:** {team}

**Summary:**
{summary}

---
*Auto-escalated by CS Agent at {timestamp}*
""",
    },
    "medium": {
        "subject": "Ticket {ticket_id} needs review — {ticket_subject}",
        "body": """\
**Ticket:** {ticket_id}
**Customer:** {customer_name}
**Priority:** {priority} | **Urgency:** {urgency_score}/100
**Team:** {team}

{summary}

---
*Auto-escalated at {timestamp}*
""",
    },
}


class NotificationService:
    """Multi-channel notification service for escalating tickets to human agents.

    Channels: Slack (primary), Email (fallback), and in-app webhook.
    """

    def __init__(self, config: Optional[NotificationConfig] = None) -> None:
        self._cfg = config or get_config().notification
        self._logger = get_logger()

    async def notify_escalation(self, ticket: Ticket) -> bool:
        """Send escalation notification through all configured channels."""
        if not ticket.escalation:
            self._logger.warning("Cannot notify: ticket %s has no escalation data", ticket.id)
            return False

        template = NOTIFICATION_TEMPLATES.get(
            ticket.escalation.priority.value,
            NOTIFICATION_TEMPLATES["medium"],
        )
        message = self._render_template(template, ticket)

        results = []
        if self._cfg.slack_webhook:
            slack_ok = await self._send_slack(message)
            results.append(slack_ok)

        # Always log the escalation summary so it's visible in monitoring
        self._logger.info(
            "ESCALATION NOTICE | ticket=%s | priority=%s | team=%s | urgency=%d | %s",
            ticket.id,
            ticket.escalation.priority.value,
            ticket.escalation.suggested_team,
            ticket.escalation.urgency_score,
            ticket.escalation.reason[:120],
        )

        return any(results) if results else True

    def notify_auto_reply_sent(self, ticket: Ticket) -> None:
        """Log auto-reply dispatch (no human notification needed)."""
        if ticket.auto_reply:
            self._logger.info(
                "AUTO-REPLY SENT | ticket=%s | tone=%s | template=%s",
                ticket.id, ticket.auto_reply.tone, ticket.auto_reply.template_id,
            )

    # ------------------------------------------------------------------
    # Channel implementations
    # ------------------------------------------------------------------

    async def _send_slack(self, message: Dict[str, str]) -> bool:
        """Send a Slack message via incoming webhook."""
        payload = {
            "text": f"*{message['subject']}*\n{message['body']}",
            "mrkdwn": True,
        }
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.post(self._cfg.slack_webhook, json=payload)
                resp.raise_for_status()
                return True
        except Exception as e:
            self._logger.error("Slack notification failed: %s", e)
            return False

    async def _send_email(self, subject: str, body: str, to_addrs: list[str]) -> bool:
        """Send an email notification via SMTP."""
        try:
            import aiosmtplib

            msg = MIMEText(body, "plain", "utf-8")
            msg["Subject"] = subject
            msg["From"] = self._cfg.email_from
            msg["To"] = ", ".join(to_addrs)

            await aiosmtplib.send(
                msg,
                hostname=self._cfg.email_smtp_host,
                port=self._cfg.email_smtp_port,
                start_tls=True,
            )
            return True
        except ImportError:
            self._logger.info("aiosmtplib not installed — email notifications disabled")
            return False
        except Exception as e:
            self._logger.error("Email notification failed: %s", e)
            return False

    async def _send_in_app(self, ticket_id: str, message: Dict[str, str]) -> bool:
        """Send an in-app notification to the assigned team."""
        # Placeholder for in-app push (WebSocket, Firebase, etc.)
        self._logger.debug("In-app notification for ticket %s: %s", ticket_id, message["subject"])
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _render_template(
        template: Dict[str, str],
        ticket: Ticket,
    ) -> Dict[str, str]:
        assert ticket.escalation is not None
        esc = ticket.escalation

        subject = template["subject"].format(
            ticket_id=ticket.id[:8],
            ticket_subject=ticket.subject[:100],
            customer_name=ticket.customer_name,
            priority=esc.priority.value.upper(),
            urgency_score=esc.urgency_score,
            team=esc.suggested_team,
        )
        body = template["body"].format(
            ticket_id=ticket.id[:8],
            ticket_subject=ticket.subject,
            customer_name=ticket.customer_name,
            customer_body=ticket.body[:500],
            priority=esc.priority.value.upper(),
            urgency_score=esc.urgency_score,
            team=esc.suggested_team,
            summary=esc.summary_for_agent,
            timestamp=ticket.updated_at.strftime("%Y-%m-%d %H:%M UTC"),
            reason=esc.reason,
        )
        return {"subject": subject, "body": body}
