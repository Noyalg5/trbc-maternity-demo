"""Writes raw (cleaned, pre-feature-engineering) records to the MySQL
`deliveries` table — the demo stand-in for "this is what production's
historical MySQL store already contains" (see infra/mysql/init/001_schema.sql).

Column names differ slightly between the pipeline's DataFrame and the seeded
schema (e.g. prior_csection -> prior_c_section); RENAME_MAP bridges that,
and is reused by service.db to translate the other direction when reading.
`ensure_schema` patches columns onto an already-running container's table so
this stays idempotent even if the container's data volume predates a schema
change to 001_schema.sql (MySQL only re-runs init scripts on an empty volume).
"""

from __future__ import annotations

import pandas as pd
import sqlalchemy as sa

from pipeline.db import ensure_columns, get_engine

RENAME_MAP = {
    "prior_csection": "prior_c_section",
    "gestational_diabetes": "diabetes",
    "birth_outcome": "outcome",
}

# Columns that may be missing from an already-initialized deliveries table.
EXTRA_COLUMNS = {
    "systolic_bp": "SMALLINT UNSIGNED",
    "diastolic_bp": "SMALLINT UNSIGNED",
    "booking_delay_weeks": "DECIMAL(4,1)",
}

TABLE_NAME = "deliveries"


def ensure_schema(engine: sa.Engine) -> None:
    ensure_columns(engine, TABLE_NAME, EXTRA_COLUMNS)


def write_raw_records(df: pd.DataFrame, db_config: dict) -> None:
    engine = get_engine(db_config)
    ensure_schema(engine)

    out = df.rename(columns=RENAME_MAP)

    with engine.begin() as conn:
        conn.execute(sa.text(f"TRUNCATE TABLE {TABLE_NAME}"))
        out.to_sql(TABLE_NAME, conn, if_exists="append", index=False)
