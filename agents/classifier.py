from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from autogen import AssistantAgent, ConversableAgent

from config import get_config
from models.ticket import ClassificationResult, ProblemType, Ticket
from utils.logger import get_logger
from utils.metrics import get_metrics

CLASSIFIER_SYSTEM_PROMPT = """\
You are an expert customer service ticket classifier for an e-commerce company. Your task is to analyze support tickets and determine the problem type, subcategory, and complexity.

## Problem Types
- **billing**: Payment issues, charges disputes, refunds, invoices, pricing questions, subscription issues, promo codes not working
- **technical**: Website/app bugs, login issues, account access problems, error messages, performance issues, broken features, API issues
- **logistics**: Shipping delays, tracking problems, missing packages, damaged items, wrong address, delivery status, warehouse issues
- **account**: Password reset, profile updates, email changes, 2FA issues, account suspension, verification problems
- **product**: Defective items, size/color issues, quality complaints, missing parts, product questions, compatibility
- **other**: General inquiries, feedback, suggestions, or anything not fitting the above

## Complexity Score (1-10)
Consider these factors:
- Number of distinct issues raised: 1 issue = lower, multiple issues = higher
- Whether the problem involves multiple departments (e.g., billing + logistics)
- Whether the customer has a history of prior contacts on this issue
- Whether the resolution requires investigation or manual intervention
- Technical depth required to resolve

1-3 (Low): Simple, well-documented issue with clear resolution path. Standard FAQ covers it.
4-6 (Medium): Requires some investigation or multi-step resolution. May need order lookups.
7-8 (High): Cross-department issue, requires investigation, or has financial/legal implications.
9-10 (Critical): Multi-faceted crisis, potential PR risk, large financial impact, data breach.

## Output Format
You MUST respond with ONLY a valid JSON object:
```json
{
  "problem_type": "<one of: billing, technical, logistics, account, product, other>",
  "subcategory": "<specific sub-type, e.g., 'refund_request' or 'login_failure'>",
  "complexity_score": <float 1.0-10.0>,
  "confidence": <float 0.0-1.0>,
  "key_entities": ["entity1", "entity2"],
  "reasoning": "<one sentence explaining the classification>"
}
```
Do NOT include any text outside the JSON block.
"""


class ClassifierAgent:
    """AutoGen-based agent for classifying ticket problem type and complexity."""

    def __init__(self) -> None:
        config = get_config()
        self._llm_config = config.llm_config_list
        self._logger = get_logger()
        self._metrics = get_metrics()

        self._agent = AssistantAgent(
            name="TicketClassifier",
            system_message=CLASSIFIER_SYSTEM_PROMPT,
            llm_config={
                "config_list": self._llm_config,
                "temperature": 0.05,
                "timeout": config.llm.timeout,
            },
            human_input_mode="NEVER",
            max_consecutive_auto_reply=1,
        )

    def classify(self, ticket: Ticket) -> ClassificationResult:
        self._logger.info("Classifying ticket %s", ticket.id)

        prompt = self._build_prompt(ticket)
        response = self._call_agent(prompt)
        result = self._parse_response(response, ticket.id)

        self._metrics.track_classification(result.problem_type.value)
        self._logger.info(
            "Classified: %s/%s (complexity=%.1f, confidence=%.2f) for ticket %s",
            result.problem_type.value, result.subcategory,
            result.complexity_score, result.confidence, ticket.id,
        )
        return result

    def _build_prompt(self, ticket: Ticket) -> str:
        emotion_context = ""
        if ticket.emotion:
            emotion_context = f"""
Known Emotion: {ticket.emotion.emotion.value} (intensity: {ticket.emotion.intensity}/10)
Emotion Keywords: {', '.join(ticket.emotion.keywords)}"""

        return f"""\
Classify the following customer service ticket:

--- TICKET ---
Subject: {ticket.subject}
From: {ticket.customer_name} <{ticket.customer_email}>
Body:
{ticket.body}
{emotion_context}
--- END TICKET ---

Respond with only the JSON object as specified."""

    def _call_agent(self, prompt: str) -> str:
        user_proxy = ConversableAgent(
            name="ClassifierUserProxy",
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

    def _parse_response(self, raw: str, ticket_id: str) -> ClassificationResult:
        json_str = self._extract_json(raw)
        try:
            data = json.loads(json_str)
            return ClassificationResult(
                problem_type=ProblemType(data["problem_type"].lower()),
                subcategory=str(data.get("subcategory", "general")),
                complexity_score=float(data["complexity_score"]),
                confidence=float(data["confidence"]),
                key_entities=data.get("key_entities", []),
                raw_response=raw,
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            self._logger.warning(
                "Failed to parse classification response for ticket %s: %s. Raw: %s",
                ticket_id, e, raw[:200],
            )
            return ClassificationResult(
                problem_type=ProblemType.OTHER,
                subcategory="unclassified",
                complexity_score=5.0,
                confidence=0.3,
                key_entities=[],
                raw_response=raw,
            )

    @staticmethod
    def _extract_json(text: str) -> str:
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            return match.group(0)
        return "{}"
