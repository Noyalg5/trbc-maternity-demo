"""Central config.yaml loader.

Design invariant (c) in PROJECT.md: every tunable lives in config.yaml, never
hardcoded in source. All pipeline stages read their parameters through this.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(config_path) as f:
        return yaml.safe_load(f)
