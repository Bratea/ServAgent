from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from autogen import AssistantAgent, ConversableAgent

from config import get_config
from models.ticket import Emotion, Escalation, Priority, ProblemType, Ticket
from utils.logger import get_logger
from utils.metrics import get_metrics

ESCALATION_SYSTEM_PROMPT = """\
You are an expert escalation manager for a customer service team at an e-commerce company. Your role is to prioritize high-conflict or complex tickets and route them to the right human team.

## Priority Levels
- **low**: Non-urgent, can wait up to 24 hours. Simple issues that just need human verification.
- **medium**: Should be addressed within 4-8 hours. Moderate complexity or mildly upset customer.
- **high**: Needs attention within 1-2 hours. Angry customer, financial risk, or time-sensitive issue.
- **critical**: Immediate attention required. Threat of legal action, PR risk, data breach, or service outage affecting multiple customers.

## Team Assignment
- **billing_team**: Refunds, chargebacks, payment disputes, subscription issues
- **tech_support**: Bugs, login issues, website errors, API problems
- **logistics_team**: Shipping delays, lost packages, damaged goods, warehouse issues
- **account_team**: Account access, verification, profile changes
- **escalation_team**: High-priority cross-functional issues, VIP customers, legal threats

## Urgency Scoring (1-100)
Factors:
- Emotional intensity (0-40 points): intensity * 4
- Problem complexity (0-30 points): complexity_score * 3
- Financial risk (0-20 points): refund amount, chargeback risk
- Customer value (0-10 points): VIP status, lifetime value

## Output Format
You MUST respond with ONLY a valid JSON object:
```json
{
  "priority": "<low | medium | high | critical>",
  "urgency_score": <integer 1-100>,
  "reason": "<concise explanation of why this needs human attention>",
  "suggested_team": "<billing_team | tech_support | logistics_team | account_team | escalation_team>",
  "summary_for_agent": "<3-5 bullet points for the human agent summarizing the situation, customer state, and recommended approach>"
}
```
Do NOT include any text outside the JSON block.
"""


class EscalationAgent:
    """AutoGen-based agent for prioritizing and routing escalated tickets."""

    def __init__(self) -> None:
        config = get_config()
        self._llm_config = config.llm_config_list
        self._logger = get_logger()
        self._metrics = get_metrics()

        self._agent = AssistantAgent(
            name="EscalationManager",
            system_message=ESCALATION_SYSTEM_PROMPT,
            llm_config={
                "config_list": self._llm_config,
                "temperature": 0.1,
                "timeout": config.llm.timeout,
            },
            human_input_mode="NEVER",
            max_consecutive_auto_reply=1,
        )

    def escalate(self, ticket: Ticket) -> Escalation:
        self._logger.info("Escalating ticket %s", ticket.id)

        prompt = self._build_prompt(ticket)
        response = self._call_agent(prompt)
        result = self._parse_response(response, ticket.id)

        self._metrics.track_escalation(result.priority.value)
        self._logger.info(
            "Escalated: priority=%s, urgency=%d, team=%s for ticket %s",
            result.priority.value, result.urgency_score, result.suggested_team, ticket.id,
        )
        return result

    def _build_prompt(self, ticket: Ticket) -> str:
        emotion_info = ""
        if ticket.emotion:
            emotion_info = f"""
Customer Emotion: {ticket.emotion.emotion.value}
Emotion Intensity: {ticket.emotion.intensity}/10
Confidence: {ticket.emotion.confidence:.0%}"""

        classification_info = ""
        if ticket.classification:
            classification_info = f"""
Problem Type: {ticket.classification.problem_type.value}
Subcategory: {ticket.classification.subcategory}
Complexity Score: {ticket.classification.complexity_score}/10"""

        metadata_info = ""
        if ticket.metadata:
            metadata_info = f"""
Customer Tier: {ticket.metadata.get('customer_tier', 'standard')}
Order Value: ${ticket.metadata.get('order_value', 0)}
Previous Tickets: {ticket.metadata.get('previous_tickets', 0)}
Financial Risk: {ticket.metadata.get('financial_risk', 'low')}"""

        return f"""\
Evaluate this escalated customer service ticket for priority and routing:

--- TICKET ---
ID: {ticket.id}
Customer: {ticket.customer_name} <{ticket.customer_email}>
Subject: {ticket.subject}
Body:
{ticket.body}
{emotion_info}
{classification_info}
{metadata_info}
--- END TICKET ---

Respond with only the JSON object as specified."""

    def _call_agent(self, prompt: str) -> str:
        user_proxy = ConversableAgent(
            name="EscalationUserProxy",
            llm_config=False,
            human_input_mode="NEVER",
            max_consecutive_auto_reply=0,
        )
        result = user_proxy.initiate_chat(
            self._agent,
            message=prompt,
            max_turns=1,
            silent=True,
        )
        messages = self._agent.chat_messages.get(user_proxy, [])
        if messages:
            return str(messages[-1].get("content", ""))
        return ""

    def _parse_response(self, raw: str, ticket_id: str) -> Escalation:
        json_str = self._extract_json(raw)
        try:
            data = json.loads(json_str)
            return Escalation(
                ticket_id=ticket_id,
                priority=Priority(data["priority"].lower()),
                urgency_score=int(data["urgency_score"]),
                reason=str(data["reason"]),
                suggested_team=str(data["suggested_team"]),
                summary_for_agent=str(data["summary_for_agent"]),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            self._logger.warning(
                "Failed to parse escalation response for ticket %s: %s", ticket_id, e,
            )
            return Escalation(
                ticket_id=ticket_id,
                priority=Priority.HIGH,
                urgency_score=70,
                reason="Auto-escalated due to parsing failure — manual review required",
                suggested_team="escalation_team",
                summary_for_agent=f"System failed to parse escalation response.\n\nOriginal ticket subject: {ticket_id}\n\nPlease review manually.",
            )

    @staticmethod
    def _extract_json(text: str) -> str:
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            return match.group(0)
        return "{}"
