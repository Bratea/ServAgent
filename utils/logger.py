from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        import json

        log_entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[0]:
            log_entry["exception"] = self.formatException(record.exc_info)
        extra = getattr(record, "__dict__", {}).copy()
        for key in ("name", "msg", "args", "created", "filename", "funcName",
                     "levelname", "levelno", "lineno", "module", "msecs",
                     "pathname", "process", "processName", "relativeCreated",
                     "stack_info", "exc_info", "exc_text", "thread",
                     "threadName", "message"):
            extra.pop(key, None)
        if extra:
            log_entry["context"] = extra
        return json.dumps(log_entry, ensure_ascii=False, default=str)


def setup_logger(
    name: str = "customer_service_agent",
    level: str = "INFO",
    json_format: bool = True,
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    if json_format:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ))
    logger.addHandler(handler)
    return logger


_logger: Optional[logging.Logger] = None


def get_logger() -> logging.Logger:
    global _logger
    if _logger is None:
        _logger = setup_logger()
    return _logger
