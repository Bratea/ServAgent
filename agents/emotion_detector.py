from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from autogen import AssistantAgent, ConversableAgent

from config import get_config
from models.ticket import Emotion, EmotionResult, Ticket
from utils.logger import get_logger
from utils.metrics import get_metrics

EMOTION_SYSTEM_PROMPT = """\
You are an expert customer sentiment analyzer for a customer service platform. Your task is to analyze customer support tickets and detect the emotional state of the customer.

## Emotion Categories
- **angry**: Customer is clearly upset, using harsh language, ALL CAPS, multiple exclamation marks, or making threats (e.g., chargebacks, legal action, leaving bad reviews).
- **anxious**: Customer is worried, stressed, or nervous. They may express concern about deadlines, money, or service reliability. Language is urgent but not hostile.
- **calm**: Customer is composed and matter-of-fact. Language is neutral and descriptive.
- **frustrated**: Customer is annoyed or disappointed but not hostile. They may express dissatisfaction with repeated issues.
- **urgent**: Customer indicates a time-sensitive issue that needs immediate resolution (e.g., "my order hasn't shipped and the event is tomorrow").

## Intensity Scale (1-10)
1-3: Mild — subtle emotional cues, mostly factual
4-6: Moderate — clear emotional language, some emphasis
7-8: High — strong emotional language, repeated emphasis
9-10: Extreme — caps, threats, profanity, crisis language

## Output Format
You MUST respond with ONLY a valid JSON object in this exact format:
```json
{
  "emotion": "<one of: angry, anxious, calm, frustrated, urgent>",
  "confidence": <float 0.0-1.0>,
  "intensity": <integer 1-10>,
  "keywords": ["keyword1", "keyword2"],
  "reasoning": "<one sentence explaining the assessment>"
}
```
Do NOT include any text outside the JSON block.
"""


class EmotionDetectorAgent:
    """AutoGen-based agent for detecting customer emotion from ticket content."""

    def __init__(self) -> None:
        config = get_config()
        self._llm_config = config.llm_config_list
        self._logger = get_logger()
        self._metrics = get_metrics()

        self._agent = AssistantAgent(
            name="EmotionDetector",
            system_message=EMOTION_SYSTEM_PROMPT,
            llm_config={
                "config_list": self._llm_config,
                "temperature": 0.05,
                "timeout": config.llm.timeout,
            },
            human_input_mode="NEVER",
            max_consecutive_auto_reply=1,
        )

    def analyze(self, ticket: Ticket) -> EmotionResult:
        self._logger.info("Analyzing emotion for ticket %s", ticket.id)

        prompt = self._build_prompt(ticket)
        response = self._call_agent(prompt)
        result = self._parse_response(response, ticket.id)

        self._metrics.track_emotion(result.emotion.value)
        self._logger.info(
            "Emotion detected: %s (intensity=%d, confidence=%.2f) for ticket %s",
            result.emotion.value, result.intensity, result.confidence, ticket.id,
        )
        return result

    def _build_prompt(self, ticket: Ticket) -> str:
        return f"""\
Analyze the emotional state of the following customer service ticket:

--- TICKET ---
Subject: {ticket.subject}
From: {ticket.customer_name} <{ticket.customer_email}>
Body:
{ticket.body}
--- END TICKET ---

Respond with only the JSON object as specified."""

    def _call_agent(self, prompt: str) -> str:
        user_proxy = ConversableAgent(
            name="EmotionUserProxy",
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

    def _parse_response(self, raw: str, ticket_id: str) -> EmotionResult:
        json_str = self._extract_json(raw)
        try:
            data = json.loads(json_str)
            return EmotionResult(
                emotion=Emotion(data["emotion"].lower()),
                confidence=float(data["confidence"]),
                intensity=int(data["intensity"]),
                keywords=data.get("keywords", []),
                raw_response=raw,
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            self._logger.warning(
                "Failed to parse emotion response for ticket %s: %s. Raw: %s",
                ticket_id, e, raw[:200],
            )
            return EmotionResult(
                emotion=Emotion.CALM,
                confidence=0.3,
                intensity=3,
                keywords=[],
                raw_response=raw,
            )

    @staticmethod
    def _extract_json(text: str) -> str:
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            return match.group(0)
        return "{}"
