"""Read/write access to the MySQL `deliveries` table for the /patients
endpoints — the same table /pipeline seeds with synthetic ground truth.
Column names are translated to/from the DB's legacy naming (see
pipeline.db_writer.RENAME_MAP) so the rest of /service uses the same
app-level field names as /pipeline and /model; translation only happens
at this boundary.
"""

from __future__ import annotations

import json

import sqlalchemy as sa

from pipeline.db import ensure_columns
from pipeline.db_writer import RENAME_MAP, TABLE_NAME

REVERSE_RENAME_MAP = {v: k for k, v in RENAME_MAP.items()}

# Prediction-specific columns — /pipeline never writes these (it only ever
# seeds ground-truth records), so they're kept separate from
# pipeline.db_writer.EXTRA_COLUMNS.
PREDICTION_COLUMNS = {
    "predicted_outcome": "VARCHAR(64)",
    "predicted_probabilities": "JSON",
}

_BOOLEAN_COLUMNS = {"prior_c_section", "hypertension", "diabetes"}
_INT_COLUMNS = {"gestational_age_weeks"}  # stored as DECIMAL(4,1) but always whole weeks
_FLOAT_COLUMNS = {"bmi", "booking_delay_weeks"}  # stored as DECIMAL, returned as decimal.Decimal


def ensure_prediction_columns(engine: sa.Engine) -> None:
    ensure_columns(engine, TABLE_NAME, PREDICTION_COLUMNS)


def insert_patient(
    engine: sa.Engine, patient_ref: str, record: dict, prediction: dict | None
) -> int:
    row = {RENAME_MAP.get(k, k): v for k, v in record.items()}
    row["patient_ref"] = patient_ref
    if prediction is not None:
        row["predicted_outcome"] = prediction["outcome"]
        row["predicted_probabilities"] = json.dumps(prediction["probabilities"])

    columns = ", ".join(row.keys())
    placeholders = ", ".join(f":{k}" for k in row.keys())
    with engine.begin() as conn:
        result = conn.execute(
            sa.text(f"INSERT INTO {TABLE_NAME} ({columns}) VALUES ({placeholders})"), row
        )
        return result.lastrowid


def fetch_patient(engine: sa.Engine, patient_id: int) -> dict | None:
    with engine.begin() as conn:
        result = (
            conn.execute(sa.text(f"SELECT * FROM {TABLE_NAME} WHERE id = :id"), {"id": patient_id})
            .mappings()
            .first()
        )
    if result is None:
        return None

    row = dict(result)
    predicted_probabilities = row.pop("predicted_probabilities", None)
    if isinstance(predicted_probabilities, str):
        predicted_probabilities = json.loads(predicted_probabilities)

    mapped: dict = {}
    for column, value in row.items():
        if column in _BOOLEAN_COLUMNS and value is not None:
            value = bool(value)
        elif column in _INT_COLUMNS and value is not None:
            value = int(value)
        elif column in _FLOAT_COLUMNS and value is not None:
            value = float(value)
        elif isinstance(value, (bytes, bytearray)):
            value = value.decode()
        mapped[REVERSE_RENAME_MAP.get(column, column)] = value
    mapped["predicted_probabilities"] = predicted_probabilities
    return mapped
