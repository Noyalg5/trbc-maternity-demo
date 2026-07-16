"""Shared MySQL engine/schema helpers, used by pipeline.db_writer (writing
the synthetic ground truth) and service.db (the /patients endpoints) — one
place for connection-string construction and idempotent column patching.
"""

from __future__ import annotations

import sqlalchemy as sa


def get_engine(db_config: dict) -> sa.Engine:
    url = (
        f"mysql+pymysql://{db_config['user']}:{db_config['password']}"
        f"@{db_config['host']}:{db_config['port']}/{db_config['name']}"
    )
    return sa.create_engine(url)


def ensure_columns(engine: sa.Engine, table_name: str, columns: dict[str, str]) -> None:
    """Idempotently adds any of `columns` (name -> SQL type) missing from
    `table_name`. MySQL doesn't support `ADD COLUMN IF NOT EXISTS` reliably
    across versions/builds (verified: this project's MySQL 8.0.46 rejects
    it), so this checks information_schema first and only ALTERs what's
    actually missing.
    """
    with engine.begin() as conn:
        existing = {
            row[0]
            for row in conn.execute(
                sa.text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = DATABASE() AND table_name = :table"
                ),
                {"table": table_name},
            )
        }
        for column, coltype in columns.items():
            if column not in existing:
                conn.execute(sa.text(f"ALTER TABLE {table_name} ADD COLUMN {column} {coltype}"))
