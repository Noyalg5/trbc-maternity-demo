"""Auditability: every chatbot turn is logged with the grounding payload
that informed it, to /chatbot/logs/<timestamp>_<uuid>.json — ties into
docs/COMPLIANCE.md's audit trail requirements.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def log_turn(log_dir: Path, entry: dict) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = log_dir / f"{timestamp}_{uuid.uuid4().hex[:8]}.json"
    path.write_text(json.dumps(entry, indent=2, default=str))
    return path
