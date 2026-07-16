"""Structured JSON logging.

Every prediction is logged with an input hash (not the raw clinical data —
avoids putting patient-identifiable fields in log lines), the output,
model_version, and latency — the audit trail design invariant (d)/
COMPLIANCE.md will build on.
"""

from __future__ import annotations

import json
import logging
import sys


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if extra_fields:
            payload.update(extra_fields)
        return json.dumps(payload)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def log_prediction(
    logger: logging.Logger,
    *,
    input_hash: str,
    output: dict,
    model_version: str,
    latency_ms: float,
) -> None:
    logger.info(
        "prediction",
        extra={
            "extra_fields": {
                "event": "prediction",
                "input_hash": input_hash,
                "output_outcome": output["outcome"],
                "model_version": model_version,
                "latency_ms": round(latency_ms, 2),
            }
        },
    )
