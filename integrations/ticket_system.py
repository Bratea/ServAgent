from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from config import TicketSystemConfig, get_config
from models.ticket import Ticket, TicketStatus
from utils.logger import get_logger


class TicketSystemClient:
    """HTTP client for the enterprise ticket system REST API.

    Supports common ticket operations: fetch, update, close, and webhook verification.
    Designed to work with Zendesk, Freshdesk, Jira Service Management, or custom systems.
    """

    def __init__(self, config: Optional[TicketSystemConfig] = None) -> None:
        cfg = config or get_config().ticket_system
        self._base_url = cfg.api_base_url.rstrip("/")
        self._api_key = cfg.api_key
        self._webhook_secret = cfg.webhook_secret
        self._logger = get_logger()

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            timeout=30.0,
        )

    # ------------------------------------------------------------------
    # Ticket CRUD
    # ------------------------------------------------------------------

    async def fetch_ticket(self, ticket_id: str) -> Optional[Ticket]:
        """Fetch a single ticket by ID from the external system."""
        try:
            resp = await self._client.get(f"/tickets/{ticket_id}")
            resp.raise_for_status()
            data = resp.json()
            return self._deserialize_ticket(data)
        except httpx.HTTPStatusError as e:
            self._logger.error("Failed to fetch ticket %s: %s", ticket_id, e)
            return None

    async def fetch_new_tickets(self, limit: int = 50) -> List[Ticket]:
        """Fetch all tickets with status 'new' that need processing."""
        try:
            resp = await self._client.get("/tickets", params={"status": "new", "limit": limit})
            resp.raise_for_status()
            tickets_data = resp.json()
            items = tickets_data if isinstance(tickets_data, list) else tickets_data.get("tickets", [])
            return [self._deserialize_ticket(t) for t in items]
        except Exception as e:
            self._logger.error("Failed to fetch new tickets: %s", e)
            return []

    async def update_ticket(self, ticket: Ticket) -> bool:
        """Push the processed ticket state back to the external system."""
        payload = {
            "status": ticket.status.value,
            "priority": ticket.priority.value,
            "updated_at": ticket.updated_at.isoformat(),
        }
        if ticket.emotion:
            payload["emotion"] = {
                "type": ticket.emotion.emotion.value,
                "intensity": ticket.emotion.intensity,
                "confidence": ticket.emotion.confidence,
            }
        if ticket.classification:
            payload["classification"] = {
                "type": ticket.classification.problem_type.value,
                "subcategory": ticket.classification.subcategory,
                "complexity": ticket.classification.complexity_score,
            }
        if ticket.auto_reply:
            payload["auto_reply"] = {
                "subject": ticket.auto_reply.subject,
                "body": ticket.auto_reply.body,
                "tone": ticket.auto_reply.tone,
                "sent_at": ticket.auto_reply.generated_at.isoformat(),
            }
        if ticket.escalation:
            payload["escalation"] = {
                "priority": ticket.escalation.priority.value,
                "urgency_score": ticket.escalation.urgency_score,
                "suggested_team": ticket.escalation.suggested_team,
                "summary": ticket.escalation.summary_for_agent,
            }
        try:
            resp = await self._client.patch(
                f"/tickets/{ticket.external_id or ticket.id}",
                json=payload,
            )
            resp.raise_for_status()
            self._logger.info("Ticket %s updated in external system", ticket.id)
            return True
        except httpx.HTTPStatusError as e:
            self._logger.error("Failed to update ticket %s: %s", ticket.id, e)
            return False

    async def close_ticket(self, ticket_id: str) -> bool:
        """Mark a ticket as resolved/closed in the external system."""
        try:
            resp = await self._client.patch(
                f"/tickets/{ticket_id}",
                json={"status": "closed", "closed_at": datetime.now(timezone.utc).isoformat()},
            )
            resp.raise_for_status()
            return True
        except httpx.HTTPStatusError as e:
            self._logger.error("Failed to close ticket %s: %s", ticket_id, e)
            return False

    # ------------------------------------------------------------------
    # Webhook
    # ------------------------------------------------------------------

    def verify_webhook(self, signature: str, body: str) -> bool:
        """Verify webhook signature using HMAC-SHA256."""
        import hashlib
        import hmac

        if not self._webhook_secret:
            self._logger.warning("Webhook secret not configured, skipping verification")
            return True

        expected = hmac.new(
            self._webhook_secret.encode(), body.encode(), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(expected, signature)

    def parse_webhook_payload(self, payload: Dict[str, Any]) -> Optional[Ticket]:
        """Parse a webhook payload into a Ticket object."""
        try:
            ticket_data = payload.get("ticket", payload)
            return self._deserialize_ticket(ticket_data)
        except Exception as e:
            self._logger.error("Failed to parse webhook payload: %s", e)
            return None

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------

    async def poll_loop(
        self,
        callback,
        interval_seconds: int = 30,
        batch_size: int = 10,
    ) -> None:
        """Continuously poll for new tickets and pass them to callback."""
        self._logger.info("Starting poll loop (interval=%ds, batch=%d)", interval_seconds, batch_size)
        while True:
            try:
                tickets = await self.fetch_new_tickets(limit=batch_size)
                if tickets:
                    self._logger.info("Polled %d new tickets", len(tickets))
                    for ticket in tickets:
                        await callback(ticket)
            except Exception as e:
                self._logger.error("Poll loop error: %s", e)
            await asyncio.sleep(interval_seconds)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _deserialize_ticket(self, data: Dict[str, Any]) -> Ticket:
        return Ticket(
            external_id=str(data.get("id", "")),
            customer_name=str(data.get("customer_name") or data.get("requester_name", "")),
            customer_email=str(data.get("customer_email") or data.get("requester_email", "")),
            subject=str(data.get("subject", "")),
            body=str(data.get("body") or data.get("description", "")),
            metadata={
                "order_id": data.get("order_id", ""),
                "order_value": data.get("order_value", 0),
                "customer_tier": data.get("customer_tier", "standard"),
                "previous_tickets": data.get("previous_tickets", 0),
                "account_status": data.get("account_status", "active"),
                "source": data.get("source", "web"),
                "locale": data.get("locale", "en"),
            },
        )

    async def close(self) -> None:
        await self._client.aclose()
