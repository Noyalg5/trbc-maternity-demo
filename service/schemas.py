"""Pydantic request/response models.

`ClinicalFeatures`'s field constraints mirror pipeline/schema.py::
RawDeliverySchema exactly (same ranges/categories) — out-of-range input is
rejected with FastAPI's standard 422, before it ever reaches the model. Kept
in sync manually; tests/test_service.py cross-checks the two against drift.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from data.generate import ETHNICITY_CATEGORIES

Ethnicity = Literal[tuple(ETHNICITY_CATEGORIES)]  # type: ignore[valid-type]


class ClinicalFeatures(BaseModel):
    maternal_age: int = Field(ge=16, le=45)
    bmi: float = Field(ge=16, le=45)
    parity: int = Field(ge=0, le=6)
    gestational_age_weeks: int = Field(ge=32, le=42)
    systolic_bp: int = Field(ge=90, le=170)
    diastolic_bp: int = Field(ge=55, le=110)
    prior_csection: bool
    gestational_diabetes: bool
    hypertension: bool
    ethnicity: Ethnicity
    deprivation_decile: int = Field(ge=1, le=10)
    booking_delay_weeks: float = Field(ge=0, le=20)


class ExplanationItem(BaseModel):
    feature: str
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    outcome: str
    confidence: float
    probabilities: dict[str, float]
    explanations: list[ExplanationItem]
    model_version: str


class PatientCreateRequest(ClinicalFeatures):
    patient_ref: str | None = Field(
        default=None, description="Auto-generated (SVC-<uuid>) if omitted"
    )
    run_prediction: bool = Field(
        default=True, description="If true, also run a prediction and store it alongside the record"
    )


class PatientRecord(BaseModel):
    id: int
    patient_ref: str
    maternal_age: int
    bmi: float
    parity: int
    gestational_age_weeks: int
    systolic_bp: int | None = None
    diastolic_bp: int | None = None
    prior_csection: bool
    gestational_diabetes: bool
    hypertension: bool
    ethnicity: str
    deprivation_decile: int
    booking_delay_weeks: float | None = None
    birth_outcome: str | None = None
    predicted_outcome: str | None = None
    predicted_probabilities: dict[str, float] | None = None
