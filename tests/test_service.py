"""Service-layer integration tests. Requires `make data` and `make train`
to have already produced data/processed/*.parquet and a model/runs artifact,
and MySQL (`make up`) reachable — mirrors the precondition style of
tests/test_model.py.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from pipeline.schema import RawDeliverySchema
from service.main import app
from service.schemas import ClinicalFeatures

VALID_RECORD = {
    "maternal_age": 32,
    "bmi": 27.5,
    "parity": 1,
    "gestational_age_weeks": 39,
    "systolic_bp": 118,
    "diastolic_bp": 76,
    "prior_csection": False,
    "gestational_diabetes": False,
    "hypertension": False,
    "ethnicity": "White British",
    "deprivation_decile": 5,
    "booking_delay_weeks": 2.0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_predict_returns_calibrated_probabilities_and_explanations(client):
    response = client.post("/predict", json=VALID_RECORD)
    assert response.status_code == 200
    body = response.json()

    assert body["outcome"] in body["probabilities"]
    assert len(body["probabilities"]) == 4
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6
    assert all(0.0 <= p <= 1.0 for p in body["probabilities"].values())

    assert len(body["explanations"]) == 3
    for driver in body["explanations"]:
        assert driver["feature"]
        assert isinstance(driver["shap_value"], float)
        assert "likelihood" in driver["direction"]

    assert body["model_version"]
    assert body["confidence"] == body["probabilities"][body["outcome"]]


def test_predict_rejects_out_of_range_input(client):
    bad_record = dict(VALID_RECORD, maternal_age=200)
    response = client.post("/predict", json=bad_record)
    assert response.status_code == 422


def test_predict_rejects_unknown_ethnicity(client):
    bad_record = dict(VALID_RECORD, ethnicity="Not A Real Category")
    response = client.post("/predict", json=bad_record)
    assert response.status_code == 422


def test_patients_round_trip_through_mysql(client):
    create_response = client.post("/patients", json=dict(VALID_RECORD, run_prediction=True))
    assert create_response.status_code == 201
    created = create_response.json()
    assert created["predicted_outcome"] is not None
    assert created["predicted_probabilities"] is not None

    get_response = client.get(f"/patients/{created['id']}")
    assert get_response.status_code == 200
    fetched = get_response.json()

    assert fetched["patient_ref"] == created["patient_ref"]
    for field, value in VALID_RECORD.items():
        assert fetched[field] == value
    assert fetched["predicted_outcome"] == created["predicted_outcome"]


def test_patients_get_missing_id_returns_404(client):
    response = client.get("/patients/999999999")
    assert response.status_code == 404


def test_patients_post_without_prediction_skips_it(client):
    response = client.post("/patients", json=dict(VALID_RECORD, run_prediction=False))
    assert response.status_code == 201
    created = response.json()
    assert created["predicted_outcome"] is None
    assert created["predicted_probabilities"] is None


def test_health_and_metrics(client):
    health_response = client.get("/health")
    assert health_response.status_code == 200
    health_body = health_response.json()
    assert health_body["model_loaded"] is True
    assert health_body["db_reachable"] is True
    assert health_body["model_version"]

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    metrics_body = metrics_response.json()
    assert metrics_body["/health"]["count"] >= 1
    assert "avg_latency_ms" in metrics_body["/health"]


def test_clinical_features_ranges_match_pipeline_schema():
    """ClinicalFeatures must mirror pipeline/schema.py::RawDeliverySchema
    exactly — this guards against the two drifting apart silently.
    """
    pandera_schema = RawDeliverySchema.to_schema()

    for name, field in ClinicalFeatures.model_fields.items():
        pandera_checks = {check.name: check.statistics for check in pandera_schema.columns[name].checks}

        ge_constraints = [c for c in field.metadata if hasattr(c, "ge")]
        le_constraints = [c for c in field.metadata if hasattr(c, "le")]

        if "greater_than_or_equal_to" in pandera_checks:
            assert ge_constraints, f"{name}: pandera has a min bound but ClinicalFeatures doesn't"
            assert ge_constraints[0].ge == pandera_checks["greater_than_or_equal_to"]["min_value"]
        if "less_than_or_equal_to" in pandera_checks:
            assert le_constraints, f"{name}: pandera has a max bound but ClinicalFeatures doesn't"
            assert le_constraints[0].le == pandera_checks["less_than_or_equal_to"]["max_value"]
