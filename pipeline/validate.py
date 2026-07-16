"""Validate stage: enforce the raw delivery schema (types, ranges)."""

from __future__ import annotations

import pandas as pd

from pipeline.schema import RawDeliverySchema


def validate(df: pd.DataFrame) -> pd.DataFrame:
    return RawDeliverySchema.validate(df)
