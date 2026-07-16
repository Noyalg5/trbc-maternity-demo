"""Pandera schema for raw maternity records (post-generation/ingest, pre-clean).

bmi and booking_delay_weeks are nullable here — missingness is expected at
this stage and is exactly what clean() exists to fix. Every other field is
required and range-checked, whichever DataSource backend produced it.
"""

from __future__ import annotations

import pandera as pa
from pandera.typing import Series

from data.generate import BIRTH_OUTCOMES, ETHNICITY_CATEGORIES


class RawDeliverySchema(pa.DataFrameModel):
    patient_ref: Series[str]
    maternal_age: Series[int] = pa.Field(ge=16, le=45)
    bmi: Series[float] = pa.Field(ge=16, le=45, nullable=True)
    parity: Series[int] = pa.Field(ge=0, le=6)
    gestational_age_weeks: Series[int] = pa.Field(ge=32, le=42)
    systolic_bp: Series[int] = pa.Field(ge=90, le=170)
    diastolic_bp: Series[int] = pa.Field(ge=55, le=110)
    prior_csection: Series[bool]
    gestational_diabetes: Series[bool]
    hypertension: Series[bool]
    ethnicity: Series[str] = pa.Field(isin=ETHNICITY_CATEGORIES)
    deprivation_decile: Series[int] = pa.Field(ge=1, le=10)
    booking_delay_weeks: Series[float] = pa.Field(ge=0, le=20, nullable=True)
    birth_outcome: Series[str] = pa.Field(isin=BIRTH_OUTCOMES)

    class Config:
        strict = True
        coerce = True
