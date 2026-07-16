"""FastAPI prediction service — the KTP's Python<->PHP bridge (PROJECT.md).

Wraps model.artifact.ModelArtifact + model.explain.explain behind a
versioned HTTP API, and exposes read/write access to the MySQL `deliveries`
table so legacy-php/predict_client.php (and eventually TRBC's real PHP app)
can call it directly. Feature engineering is never duplicated here — every
prediction goes through ModelArtifact, which imports pipeline.feature_engineer
directly, guaranteeing train/serve parity (design invariant (a)).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import sqlalchemy as sa
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from model.artifact import ModelArtifact
from model.explain import explain
from pipeline.config import load_config
from pipeline.db import get_engine
from service.db import ensure_prediction_columns, fetch_patient, insert_patient
from service.logging_utils import configure_logging, log_prediction
from service.metrics import MetricsMiddleware, metrics_store
from service.schemas import (
    ClinicalFeatures,
    ExplanationItem,
    PatientCreateRequest,
    PatientRecord,
    PredictionResponse,
)

configure_logging()
logger = logging.getLogger("service")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    state["config"] = config
    state["artifact"] = ModelArtifact.load()
    state["engine"] = get_engine(config["db"])
    ensure_prediction_columns(state["engine"])
    logger.info(
        "service startup",
        extra={"extra_fields": {"event": "startup", "model_version": state["artifact"].version}},
    )
    yield
    state.clear()


app = FastAPI(
    title="TRBC Maternity Prediction Service",
    description="Calibrated, explainable birth-outcome prediction — proof of concept for the MMU/TRBC KTP.",
    lifespan=lifespan,
)
app.add_middleware(MetricsMiddleware)


def _run_prediction(record: dict) -> tuple[dict, list[tuple[str, float, str]]]:
    artifact: ModelArtifact = state["artifact"]
    start = time.perf_counter()
    prediction = artifact.predict(record)
    drivers = explain(record, version=artifact.version)
    latency_ms = (time.perf_counter() - start) * 1000

    input_hash = hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()[:16]
    log_prediction(
        logger,
        input_hash=input_hash,
        output=prediction,
        model_version=artifact.version,
        latency_ms=latency_ms,
    )
    return prediction, drivers


@app.post("/predict", response_model=PredictionResponse)
def predict(features: ClinicalFeatures) -> PredictionResponse:
    artifact: ModelArtifact = state["artifact"]
    record = features.model_dump()
    prediction, drivers = _run_prediction(record)

    return PredictionResponse(
        outcome=prediction["outcome"],
        confidence=prediction["probabilities"][prediction["outcome"]],
        probabilities=prediction["probabilities"],
        explanations=[
            ExplanationItem(feature=feature, shap_value=value, direction=direction)
            for feature, value, direction in drivers
        ],
        model_version=artifact.version,
    )


@app.post("/patients", response_model=PatientRecord, status_code=201)
def create_patient(payload: PatientCreateRequest) -> PatientRecord:
    engine = state["engine"]
    patient_ref = payload.patient_ref or f"SVC-{uuid.uuid4().hex[:12]}"
    record = payload.model_dump(exclude={"patient_ref", "run_prediction"})

    prediction = None
    if payload.run_prediction:
        prediction, _drivers = _run_prediction(record)

    patient_id = insert_patient(engine, patient_ref, record, prediction)

    stored = fetch_patient(engine, patient_id)
    return PatientRecord(**stored)


@app.get("/patients/{patient_id}", response_model=PatientRecord)
def get_patient(patient_id: int) -> PatientRecord:
    engine = state["engine"]
    stored = fetch_patient(engine, patient_id)
    if stored is None:
        raise HTTPException(status_code=404, detail=f"No patient with id {patient_id}")
    return PatientRecord(**stored)


@app.get("/health")
def health():
    model_loaded = "artifact" in state
    db_reachable = False
    if "engine" in state:
        try:
            with state["engine"].connect() as conn:
                conn.execute(sa.text("SELECT 1"))
            db_reachable = True
        except Exception:
            db_reachable = False

    body = {
        "model_loaded": model_loaded,
        "model_version": state["artifact"].version if model_loaded else None,
        "db_reachable": db_reachable,
    }
    status_code = 200 if (model_loaded and db_reachable) else 503
    return JSONResponse(status_code=status_code, content=body)


@app.get("/metrics")
def metrics():
    return metrics_store.snapshot()


if __name__ == "__main__":
    import uvicorn

    serve_config = load_config()["service"]
    uvicorn.run("service.main:app", host=serve_config["host"], port=serve_config["port"], reload=True)
