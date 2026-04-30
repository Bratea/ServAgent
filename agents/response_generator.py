from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from autogen import AssistantAgent, ConversableAgent

from config import get_config
from models.ticket import AutoReply, Ticket
from utils.logger import get_logger
from utils.metrics import get_metrics

RESPONSE_SYSTEM_PROMPT = """\
You are a senior customer service representative at an e-commerce company. Your task is to write personalized, empathetic, and helpful auto-replies to customer support tickets.

## Writing Guidelines
1. **Tone matching**: Match your tone to the customer's emotional state:
   - angry/frustrated: Acknowledge their frustration sincerely, be apologetic, and convey urgency
   - anxious: Be reassuring, provide clear timeline/next steps to reduce uncertainty
   - calm: Be friendly and efficient, get straight to the solution

2. **Structure**:
   - Start with a personalized greeting using the customer's name
   - Acknowledge their specific issue (show you read their message)
   - Provide the resolution or clear next steps
   - Include relevant order numbers, tracking links, or reference IDs when available
   - End with an offer for further help

3. **Requirements**:
   - Keep it concise but thorough (150-400 words)
   - Be specific — reference their actual problem, not generic templates
   - Include actionable information (links, timelines, steps)
   - Never make promises you can't keep (don't guarantee refunds unless policy is clear)
   - Always include a reference/ticket ID

## Tone Options
- "apologetic": For angry/frustrated — sincerely sorry, humble, solution-focused
- "reassuring": For anxious — calming, detail-oriented, timeline-focused
- "friendly": For calm — warm, efficient, direct

## Output Format
You MUST respond with ONLY a valid JSON object:
```json
{
  "subject": "<email subject line>",
  "body": "<full reply body with greeting and signature>",
  "tone": "<apologetic | reassuring | friendly>",
  "template_id": "<category_subcategory>",
  "requires_review": <true if you think a human should review this before sending, false otherwise>
}
```
Do NOT include any text outside the JSON block.
"""

REPLY_TEMPLATES: Dict[str, Dict[str, str]] = {
    "billing_refund_request": {
        "subject": "Re: Your Refund Request — {ticket_id}",
        "body": """Hi {customer_name},

Thank you for contacting us about your refund request. I understand how important it is to get this resolved quickly.

I've reviewed your order {order_id} and can confirm that your refund request is being processed. Our billing team will complete the review within 1-2 business days. You'll receive a confirmation email once the refund is initiated, and funds typically appear in your account within 3-5 business days after that.

In the meantime, if you have any questions, please don't hesitate to reply to this email.

Best regards,
Customer Support Team
Ref: {ticket_id}""",
    },
    "logistics_shipping_delay": {
        "subject": "Update on Your Order {order_id} — {ticket_id}",
        "body": """Hi {customer_name},

I'm sorry to hear that your order is taking longer than expected to arrive. I completely understand your concern.

I've checked the tracking for your order {order_id}, and it's currently at our {location} facility. The estimated delivery window is now {eta}. We're working closely with our shipping partners to minimize these delays.

You can track your package anytime here: {tracking_url}

If your order hasn't arrived by {eta}, please let us know and we'll escalate this immediately.

Warm regards,
Customer Support Team
Ref: {ticket_id}""",
    },
    "technical_login_failure": {
        "subject": "Re: Login Issue — {ticket_id}",
        "body": """Hi {customer_name},

I'm sorry you're having trouble accessing your account. Let's get you back in.

Here are the most common fixes for login issues:
1. Clear your browser cache and cookies, then try again
2. Try logging in from an incognito/private browsing window
3. Use the "Forgot Password" link to reset your password: {reset_url}

If none of these work, please let me know:
- What browser and device you're using
- The exact error message you see
- When the issue started

This will help our technical team investigate further.

Best regards,
Customer Support Team
Ref: {ticket_id}""",
    },
}


class ResponseGeneratorAgent:
    """AutoGen-based agent for generating personalized auto-replies."""

    def __init__(self) -> None:
        config = get_config()
        self._llm_config = config.llm_config_list
        self._logger = get_logger()
        self._metrics = get_metrics()
        self._thresholds = config.thresholds

        self._agent = AssistantAgent(
            name="ResponseGenerator",
            system_message=RESPONSE_SYSTEM_PROMPT,
            llm_config={
                "config_list": self._llm_config,
                "temperature": 0.4,
                "timeout": config.llm.timeout,
            },
            human_input_mode="NEVER",
            max_consecutive_auto_reply=1,
        )

    def generate(self, ticket: Ticket) -> AutoReply:
        self._logger.info("Generating auto-reply for ticket %s", ticket.id)

        prompt = self._build_prompt(ticket)
        response = self._call_agent(prompt)
        result = self._parse_response(response, ticket.id)

        self._metrics.track_auto_reply(result.template_id or "custom")
        self._logger.info(
            "Auto-reply generated (tone=%s, template=%s) for ticket %s",
            result.tone, result.template_id, ticket.id,
        )
        return result

    def get_template_reply(self, ticket: Ticket) -> Optional[AutoReply]:
        """Return a template-based reply for well-known simple cases."""
        if not ticket.classification:
            return None
        template_key = f"{ticket.classification.problem_type.value}_{ticket.classification.subcategory}"
        template = REPLY_TEMPLATES.get(template_key)
        if not template:
            return None

        order_id = ticket.metadata.get("order_id", "N/A")
        body = template["body"].format(
            customer_name=ticket.customer_name or "Valued Customer",
            ticket_id=ticket.id[:8],
            order_id=order_id,
            location=ticket.metadata.get("location", "regional"),
            eta=ticket.metadata.get("eta", "3-5 business days"),
            tracking_url=ticket.metadata.get("tracking_url", "#"),
            reset_url=ticket.metadata.get("reset_url", "https://example.com/reset"),
        )
        return AutoReply(
            ticket_id=ticket.id,
            subject=template["subject"].format(
                ticket_id=ticket.id[:8],
                order_id=order_id,
            ),
            body=body,
            tone="friendly",
            template_id=template_key,
        )

    def _build_prompt(self, ticket: Ticket) -> str:
        emotion_info = ""
        if ticket.emotion:
            emotion_info = f"""
Customer Emotion: {ticket.emotion.emotion.value} (intensity {ticket.emotion.intensity}/10)
Emotion Keywords: {', '.join(ticket.emotion.keywords)}"""

        classification_info = ""
        if ticket.classification:
            classification_info = f"""
Problem Type: {ticket.classification.problem_type.value}
Subcategory: {ticket.classification.subcategory}
Complexity: {ticket.classification.complexity_score}/10"""

        metadata_info = ""
        if ticket.metadata:
            metadata_info = f"""
Order ID: {ticket.metadata.get('order_id', 'N/A')}
Previous Contacts: {ticket.metadata.get('previous_contacts', 0)}
Account Status: {ticket.metadata.get('account_status', 'active')}"""

        return f"""\
Generate a personalized reply for this customer service ticket:

--- TICKET ---
Ticket ID: {ticket.id}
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
            name="ResponseUserProxy",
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

    def _parse_response(self, raw: str, ticket_id: str) -> AutoReply:
        json_str = self._extract_json(raw)
        try:
            data = json.loads(json_str)
            return AutoReply(
                ticket_id=ticket_id,
                subject=str(data["subject"]),
                body=str(data["body"]),
                tone=str(data.get("tone", "friendly")),
                template_id=str(data.get("template_id", "custom")),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            self._logger.warning(
                "Failed to parse reply response for ticket %s: %s", ticket_id, e,
            )
            return AutoReply(
                ticket_id=ticket_id,
                subject=f"Re: Your Support Request — {ticket_id[:8]}",
                body=f"Hi {ticket_id[:8]},\n\nThank you for contacting us. We've received your request and will get back to you shortly.\n\nBest regards,\nCustomer Support Team",
                tone="friendly",
                template_id="fallback",
            )

    @staticmethod
    def _extract_json(text: str) -> str:
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            return match.group(0)
        return "{}"
