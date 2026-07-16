"""Versioned model artifact bundle.

A training run persists everything needed for inference — model weights,
the fitted temperature scaler, the pipeline's fitted scaler, and the exact
feature/class contract used at train time — into model/runs/<version>/.
ModelArtifact.load() reconstructs all of it so evaluate.py, explain.py, and
(eventually) /service perform preprocessing and inference identically to
training, without re-deriving any of it. `version=None` resolves to
model/runs/latest.txt, so /service can pin a specific version or default to
the newest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from data.generate import BIRTH_OUTCOMES
from model.net import MaternityMLP, TemperatureScaler
from pipeline.config import REPO_ROOT
from pipeline.feature_engineer import apply_scaler, engineer_features

RUNS_DIR = REPO_ROOT / "model" / "runs"

# The raw, pre-feature-engineering fields a prediction request must supply —
# mirrors pipeline.schema.RawDeliverySchema minus patient_ref/birth_outcome.
RAW_INPUT_FIELDS = [
    "maternal_age",
    "bmi",
    "parity",
    "gestational_age_weeks",
    "systolic_bp",
    "diastolic_bp",
    "prior_csection",
    "gestational_diabetes",
    "hypertension",
    "ethnicity",
    "deprivation_decile",
    "booking_delay_weeks",
]


def resolve_run_dir(version: str | None = None) -> Path:
    if version is None:
        pointer = RUNS_DIR / "latest.txt"
        if not pointer.exists():
            raise FileNotFoundError(
                f"No trained model found — {pointer} is missing. Run `make train` first."
            )
        version = pointer.read_text().strip()
    run_dir = RUNS_DIR / version
    if not run_dir.exists():
        raise FileNotFoundError(f"No such model run: {run_dir}")
    return run_dir


@dataclass
class ModelArtifact:
    model: MaternityMLP
    temperature_scaler: TemperatureScaler
    scaler: object
    feature_columns: list[str]
    class_names: list[str]
    version: str

    @classmethod
    def load(cls, version: str | None = None) -> "ModelArtifact":
        run_dir = resolve_run_dir(version)

        with open(run_dir / "model_config.json") as f:
            model_config = json.load(f)

        model = MaternityMLP(
            input_dim=model_config["input_dim"],
            n_classes=model_config["n_classes"],
            hidden_layers=model_config["hidden_layers"],
            hidden_units=model_config["hidden_units"],
            dropout=model_config["dropout"],
        )
        model.load_state_dict(
            torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
        )
        model.eval()

        temperature_scaler = TemperatureScaler()
        with open(run_dir / "temperature.json") as f:
            temperature_value = json.load(f)["temperature"]
        with torch.no_grad():
            temperature_scaler.temperature.fill_(temperature_value)

        scaler = joblib.load(run_dir / "scaler.joblib")

        with open(run_dir / "feature_columns.json") as f:
            feature_columns = json.load(f)

        return cls(
            model=model,
            temperature_scaler=temperature_scaler,
            scaler=scaler,
            feature_columns=feature_columns,
            class_names=list(BIRTH_OUTCOMES),
            version=run_dir.name,
        )

    def preprocess(self, records_df: pd.DataFrame) -> pd.DataFrame:
        """Raw records -> engineered, scaled feature DataFrame matching the
        exact column set/order used at train time. Shared by predict_proba
        and explain.py (which needs the engineered features directly to
        compute SHAP values).
        """
        engineered = engineer_features(records_df)
        scaled = apply_scaler(engineered, self.scaler)
        for col in self.feature_columns:
            if col not in scaled.columns:
                scaled[col] = 0
        return scaled[self.feature_columns]

    def predict_proba(self, records_df: pd.DataFrame) -> np.ndarray:
        """Calibrated class probabilities for a batch of raw records."""
        X = self.preprocess(records_df).to_numpy(dtype="float32")
        with torch.no_grad():
            logits = self.model(torch.tensor(X))
            calibrated_logits = self.temperature_scaler(logits)
            probs = torch.softmax(calibrated_logits, dim=1).numpy()
        return probs

    def predict(self, record: dict) -> dict:
        """Calibrated prediction for a single raw record (dict of
        RAW_INPUT_FIELDS). This is the contract /service and the chatbot
        use to get a prediction to pair with explain()'s explanation.
        """
        df = pd.DataFrame([record])
        probs = self.predict_proba(df)[0]
        idx = int(np.argmax(probs))
        return {
            "outcome": self.class_names[idx],
            "probabilities": dict(zip(self.class_names, (float(p) for p in probs))),
        }
