#!/usr/bin/env python3
"""
Intelligent Customer Service Agent — Main Entry Point.

An AutoGen-based multi-agent system for automatic ticket triage:
- Emotion detection (angry, anxious, calm, frustrated, urgent)
- Problem classification (billing, technical, logistics, account, product)
- Auto-reply generation for low-complexity tickets
- Priority escalation for high-conflict tickets

Modes:
  web           Start FastAPI server with webhook + metrics endpoints (default)
  poll          Poll the ticket system API on an interval
  once          Process a single ticket from stdin/file and print result
  batch <file>  Process a JSON-lines file of tickets

Usage:
  python main.py web --port 8080
  python main.py poll --interval 30
  python main.py once '{"subject":"...","body":"..."}'
  python main.py batch tickets.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from agents.orchestrator import Orchestrator
from config import get_config
from integrations.notification import NotificationService
from integrations.ticket_system import TicketSystemClient
from models.ticket import Ticket
from utils.logger import get_logger, setup_logger
from utils.metrics import get_metrics


# ---------------------------------------------------------------------------
# FastAPI application (web + poll modes)
# ---------------------------------------------------------------------------

def create_app():
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import JSONResponse
    except ImportError:
        sys.exit("FastAPI not installed. Run: pip install fastapi uvicorn")

    config = get_config()
    logger = get_logger()

    orchestrator = Orchestrator()
    ticket_client = TicketSystemClient()
    notification_svc = NotificationService()
    metrics = get_metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Agent starting up — model=%s", config.llm.model)
        try:
            from autogen.io.base import IOStream
            import autogen
            logger.info("AutoGen version: %s", autogen.__version__)
        except ImportError:
            logger.warning("AutoGen not fully available — agents will need LLM access")
        yield
        await ticket_client.close()
        logger.info("Agent shut down complete")

    app = FastAPI(
        title="CS Agent — Intelligent Ticket Triage",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health():
        return {"status": "healthy", "model": config.llm.model}

    @app.get("/metrics")
    async def metrics_endpoint():
        return JSONResponse(metrics.get_summary())

    @app.post("/webhook/ticket")
    async def webhook_ticket(request: Request):
        """Receive ticket creation events from the ticket system."""
        signature = request.headers.get("X-Webhook-Signature", "")
        body = await request.body()
        body_str = body.decode("utf-8")

        if not ticket_client.verify_webhook(signature, body_str):
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

        payload = json.loads(body_str)
        ticket = ticket_client.parse_webhook_payload(payload)
        if ticket is None:
            raise HTTPException(status_code=400, detail="Could not parse ticket from payload")

        logger.info("Webhook received ticket %s", ticket.id)

        # Process asynchronously so webhook returns quickly
        asyncio.create_task(_process_and_notify(ticket, orchestrator, ticket_client, notification_svc))

        return {"status": "accepted", "ticket_id": ticket.id}

    @app.post("/tickets/process")
    async def process_single(payload: Dict[str, Any]):
        """Process a single ticket synchronously and return the result."""
        ticket = ticket_client.parse_webhook_payload(payload)
        if ticket is None:
            ticket = Ticket(
                subject=payload.get("subject", ""),
                body=payload.get("body", ""),
                customer_name=payload.get("customer_name", ""),
                customer_email=payload.get("customer_email", ""),
            )

        ticket = await orchestrator.process_ticket(ticket)

        result: Dict[str, Any] = {
            "ticket_id": ticket.id,
            "status": ticket.status.value,
        }
        if ticket.emotion:
            result["emotion"] = {
                "type": ticket.emotion.emotion.value,
                "intensity": ticket.emotion.intensity,
                "confidence": ticket.emotion.confidence,
            }
        if ticket.classification:
            result["classification"] = {
                "type": ticket.classification.problem_type.value,
                "subcategory": ticket.classification.subcategory,
                "complexity": ticket.classification.complexity_score,
            }
        if ticket.auto_reply:
            result["auto_reply"] = {
                "subject": ticket.auto_reply.subject,
                "body": ticket.auto_reply.body,
                "tone": ticket.auto_reply.tone,
            }
        if ticket.escalation:
            result["escalation"] = {
                "priority": ticket.escalation.priority.value,
                "urgency_score": ticket.escalation.urgency_score,
                "team": ticket.escalation.suggested_team,
            }

        # Push back to ticket system
        await ticket_client.update_ticket(ticket)

        # Notify if escalated
        if ticket.status.value == "escalated":
            await notification_svc.notify_escalation(ticket)
        elif ticket.status.value == "auto_replied":
            notification_svc.notify_auto_reply_sent(ticket)

        return JSONResponse(result)

    return app


async def _process_and_notify(
    ticket: Ticket,
    orchestrator: Orchestrator,
    ticket_client: TicketSystemClient,
    notification_svc: NotificationService,
) -> None:
    """Process ticket in background and handle notifications."""
    logger = get_logger()
    try:
        ticket = await orchestrator.process_ticket(ticket)
        await ticket_client.update_ticket(ticket)

        if ticket.status.value == "escalated":
            await notification_svc.notify_escalation(ticket)
        elif ticket.status.value == "auto_replied":
            notification_svc.notify_auto_reply_sent(ticket)
    except Exception as e:
        logger.exception("Background processing failed for ticket %s: %s", ticket.id, e)


# ---------------------------------------------------------------------------
# CLI modes
# ---------------------------------------------------------------------------

async def run_poll(interval: int, batch_size: int) -> None:
    """Poll the ticket system API continuously."""
    logger = get_logger()
    orchestrator = Orchestrator()
    ticket_client = TicketSystemClient()
    notification_svc = NotificationService()

    async def handle_ticket(ticket: Ticket) -> None:
        ticket = await orchestrator.process_ticket(ticket)
        await ticket_client.update_ticket(ticket)
        if ticket.status.value == "escalated":
            await notification_svc.notify_escalation(ticket)
        elif ticket.status.value == "auto_replied":
            notification_svc.notify_auto_reply_sent(ticket)

    await ticket_client.poll_loop(handle_ticket, interval_seconds=interval, batch_size=batch_size)


async def run_once(json_str: str) -> None:
    """Process a single ticket from a JSON string and print results."""
    logger = get_logger()
    orchestrator = Orchestrator()

    data = json.loads(json_str)
    ticket = Ticket(
        subject=data.get("subject", ""),
        body=data.get("body", ""),
        customer_name=data.get("customer_name", data.get("from", "")),
        customer_email=data.get("customer_email", ""),
        metadata=data.get("metadata", {}),
    )

    print(f"Processing ticket: {ticket.id}")
    print(f"  Subject: {ticket.subject[:100]}")
    print(f"  Body length: {len(ticket.body)} chars")
    print()

    ticket = await orchestrator.process_ticket(ticket)

    print(f"Result: {ticket.status.value}")
    if ticket.emotion:
        print(f"  Emotion: {ticket.emotion.emotion.value} (intensity={ticket.emotion.intensity}, confidence={ticket.emotion.confidence:.0%})")
        print(f"  Keywords: {', '.join(ticket.emotion.keywords)}")
    if ticket.classification:
        print(f"  Problem: {ticket.classification.problem_type.value}/{ticket.classification.subcategory} (complexity={ticket.classification.complexity_score:.1f})")
    if ticket.auto_reply:
        print(f"\n--- Auto Reply ---")
        print(f"Subject: {ticket.auto_reply.subject}")
        print(f"Tone: {ticket.auto_reply.tone}")
        print(f"Body:\n{ticket.auto_reply.body}")
    if ticket.escalation:
        print(f"\n--- Escalation ---")
        print(f"Priority: {ticket.escalation.priority.value}")
        print(f"Urgency: {ticket.escalation.urgency_score}/100")
        print(f"Team: {ticket.escalation.suggested_team}")
        print(f"Reason: {ticket.escalation.reason}")
        print(f"Summary for agent:\n{ticket.escalation.summary_for_agent}")

    stats = orchestrator.get_pipeline_stats()
    print(f"\nSession Stats: {json.dumps(stats, indent=2)}")


async def run_batch(file_path: str) -> None:
    """Process a JSON-lines file of tickets."""
    logger = get_logger()
    orchestrator = Orchestrator()

    tickets = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            tickets.append(Ticket(
                subject=data.get("subject", ""),
                body=data.get("body", ""),
                customer_name=data.get("customer_name", ""),
                customer_email=data.get("customer_email", ""),
                metadata=data.get("metadata", {}),
            ))

    logger.info("Processing %d tickets in batch mode", len(tickets))
    results = await orchestrator.process_batch(tickets)

    auto_count = sum(1 for t in results if t.status.value == "auto_replied")
    esc_count = sum(1 for t in results if t.status.value == "escalated")
    human_count = sum(1 for t in results if t.status.value == "pending_human")

    print(f"\nBatch complete: {len(results)} tickets")
    print(f"  Auto-replied:  {auto_count}")
    print(f"  Escalated:     {esc_count}")
    print(f"  Pending human: {human_count}")
    print(f"\nStats: {json.dumps(orchestrator.get_pipeline_stats(), indent=2)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="CS Agent — AutoGen-based Intelligent Ticket Triage",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py web --port 8080
  python main.py poll --interval 30
  python main.py once '{"subject":"Late delivery","body":"My order hasn\'t arrived. It\'s been two weeks!"}'
  python main.py batch tickets.jsonl
        """,
    )
    sub = parser.add_subparsers(dest="mode", help="Run mode")

    web_p = sub.add_parser("web", help="Start FastAPI server")
    web_p.add_argument("--host", default="0.0.0.0")
    web_p.add_argument("--port", type=int, default=8080)

    poll_p = sub.add_parser("poll", help="Poll ticket API continuously")
    poll_p.add_argument("--interval", type=int, default=30, help="Poll interval in seconds")
    poll_p.add_argument("--batch-size", type=int, default=10)

    once_p = sub.add_parser("once", help="Process a single ticket from JSON")
    once_p.add_argument("json", help="JSON string or '-' for stdin")

    batch_p = sub.add_parser("batch", help="Process a JSON-lines file")
    batch_p.add_argument("file", help="Path to .jsonl file")

    args = parser.parse_args()

    config = get_config()
    setup_logger(level=config.log_level)

    if args.mode == "web":
        import uvicorn
        app = create_app()
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.mode == "poll":
        asyncio.run(run_poll(args.interval, args.batch_size))
    elif args.mode == "once":
        json_input = args.json
        if json_input == "-":
            json_input = sys.stdin.read()
        asyncio.run(run_once(json_input))
    elif args.mode == "batch":
        asyncio.run(run_batch(args.file))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
