from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Optional

from config import get_config, ThresholdConfig
from models.ticket import Ticket, TicketStatus
from utils.logger import get_logger
from utils.metrics import get_metrics

from .classifier import ClassifierAgent
from .emotion_detector import EmotionDetectorAgent
from .escalation import EscalationAgent
from .response_generator import ResponseGeneratorAgent


class Orchestrator:
    """Central orchestrator that coordinates the multi-agent ticket processing pipeline.

    Pipeline flow:
    1. Ticket intake → status: ANALYZING
    2. Emotion detection (EmotionDetectorAgent)
    3. Problem classification (ClassifierAgent)
    4. Decision gate:
       - needs_escalation → EscalationAgent → status: ESCALATED
       - can_auto_reply → ResponseGeneratorAgent → status: AUTO_REPLIED
       - borderline → status: PENDING_HUMAN (flagged for review)
    5. Result dispatched to ticket system
    """

    def __init__(self) -> None:
        config = get_config()
        self._logger = get_logger()
        self._metrics = get_metrics()
        self._thresholds = config.thresholds
        self._max_concurrent = config.max_concurrent_tickets

        self._emotion_detector = EmotionDetectorAgent()
        self._classifier = ClassifierAgent()
        self._response_generator = ResponseGeneratorAgent()
        self._escalation = EscalationAgent()

    async def process_ticket(self, ticket: Ticket) -> Ticket:
        """Process a single ticket through the full pipeline."""
        t_start = time.time()
        self._logger.info("Processing ticket %s: %s", ticket.id, ticket.subject[:80])

        try:
            ticket.status = TicketStatus.ANALYZING
            ticket.updated_at = datetime.now(timezone.utc)

            # Stage 1: Emotion detection
            ticket.emotion = self._emotion_detector.analyze(ticket)
            ticket.updated_at = datetime.now(timezone.utc)

            # Stage 2: Problem classification
            ticket.classification = self._classifier.classify(ticket)
            ticket.updated_at = datetime.now(timezone.utc)

            # Stage 3: Decision gate
            if ticket.needs_escalation:
                ticket = await self._handle_escalation(ticket)
                final_status = "escalated"
            elif ticket.can_auto_reply:
                ticket = await self._handle_auto_reply(ticket)
                final_status = "auto_replied"
            else:
                ticket.status = TicketStatus.PENDING_HUMAN
                ticket.updated_at = datetime.now(timezone.utc)
                final_status = "pending_human"
                self._logger.info(
                    "Ticket %s flagged for human review (borderline: intensity=%d, complexity=%.1f)",
                    ticket.id,
                    ticket.emotion.intensity if ticket.emotion else 0,
                    ticket.classification.complexity_score if ticket.classification else 0,
                )

            elapsed_ms = (time.time() - t_start) * 1000
            self._metrics.track_ticket_processed(final_status, elapsed_ms)
            self._logger.info(
                "Ticket %s processed in %.0fms → %s", ticket.id, elapsed_ms, final_status,
            )

        except Exception as e:
            self._logger.exception("Failed to process ticket %s: %s", ticket.id, e)
            ticket.status = TicketStatus.PENDING_HUMAN
            ticket.updated_at = datetime.now(timezone.utc)

        return ticket

    async def process_batch(self, tickets: list[Ticket]) -> list[Ticket]:
        """Process multiple tickets concurrently."""
        import asyncio

        semaphore = asyncio.Semaphore(self._max_concurrent)

        async def _process_one(ticket: Ticket) -> Ticket:
            async with semaphore:
                return await self.process_ticket(ticket)

        tasks = [_process_one(t) for t in tickets]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        processed: list[Ticket] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self._logger.error("Batch processing error for ticket %s: %s", tickets[i].id, result)
                tickets[i].status = TicketStatus.PENDING_HUMAN
                processed.append(tickets[i])
            else:
                processed.append(result)

        return processed

    async def _handle_escalation(self, ticket: Ticket) -> Ticket:
        """Route ticket to escalation agent and update status."""
        ticket.escalation = self._escalation.escalate(ticket)
        ticket.priority = ticket.escalation.priority
        ticket.status = TicketStatus.ESCALATED
        ticket.updated_at = datetime.now(timezone.utc)

        self._logger.info(
            "Ticket %s escalated: priority=%s, team=%s, urgency=%d",
            ticket.id, ticket.escalation.priority.value,
            ticket.escalation.suggested_team, ticket.escalation.urgency_score,
        )
        return ticket

    async def _handle_auto_reply(self, ticket: Ticket) -> Ticket:
        """Generate auto-reply and mark ticket as auto-replied."""
        # Try template-based first for known patterns (faster, cheaper, deterministic)
        template_reply = self._response_generator.get_template_reply(ticket)
        if template_reply and ticket.classification and ticket.classification.confidence >= 0.9:
            ticket.auto_reply = template_reply
            self._logger.info("Used template reply for ticket %s", ticket.id)
        else:
            ticket.auto_reply = self._response_generator.generate(ticket)

        # Quality gate: if the LLM flagged it for review, send to pending instead
        if ticket.auto_reply and ticket.auto_reply.template_id == "fallback":
            ticket.status = TicketStatus.PENDING_HUMAN
            ticket.updated_at = datetime.now(timezone.utc)
            return ticket

        ticket.status = TicketStatus.AUTO_REPLIED
        ticket.updated_at = datetime.now(timezone.utc)
        return ticket

    def get_pipeline_stats(self) -> dict:
        """Return current pipeline statistics."""
        return self._metrics.get_summary()
