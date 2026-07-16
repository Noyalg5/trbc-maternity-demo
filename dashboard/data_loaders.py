"""Loads persisted artifacts for the dashboard. No re-training or re-
evaluation happens here — everything is read from what /pipeline and
/model already wrote to /data/reports and /model/reports (design
invariant: the dashboard reads persisted artifacts + the live service,
it never recomputes them).
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.config import REPO_ROOT, load_config


def load_cohort_summary() -> dict | None:
    config = load_config()
    path = REPO_ROOT / config["pipeline"]["reports_dir"] / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_model_metrics() -> dict | None:
    """Reflects the last `python -m model.evaluate` run (normally the
    latest trained version, run automatically at the end of `make train`).
    """
    path = REPO_ROOT / "model" / "reports" / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_model_card(version: str) -> str | None:
    path = REPO_ROOT / "model" / "runs" / version / "model_card.md"
    if not path.exists():
        return None
    return path.read_text()


def calibration_plot_path() -> Path:
    return REPO_ROOT / "model" / "reports" / "calibration_curve.png"


def summary_plot_path() -> Path:
    return REPO_ROOT / "model" / "reports" / "summary_plot.png"
