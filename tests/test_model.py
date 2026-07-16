"""Model-layer tests. Requires `make data` and `make train` to have already
produced data/processed/*.parquet and a model/runs/<version> artifact — the
Makefile's `train` target runs this file immediately after model.train, so
`make train` alone exercises it end to end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from model.artifact import ModelArtifact
from model.evaluate import multiclass_brier_score
from model.explain import explain
from model.net import TemperatureScaler
from pipeline.config import REPO_ROOT, load_config


def test_model_beats_majority_baseline_on_macro_f1():
    config = load_config()
    processed_dir = REPO_ROOT / config["pipeline"]["processed_dir"]
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    artifact = ModelArtifact.load()
    class_to_idx = {name: i for i, name in enumerate(artifact.class_names)}
    y_true_idx = test_df["birth_outcome"].map(class_to_idx).to_numpy()
    n_classes = len(artifact.class_names)

    # test_df is already engineered/scaled (pipeline output) — feed the
    # model directly, rather than through predict_proba(), which expects
    # raw pre-engineering records (see ModelArtifact.preprocess).
    X = test_df[artifact.feature_columns].astype("float32").to_numpy()
    with torch.no_grad():
        logits = artifact.model(torch.tensor(X))
        proba = torch.softmax(artifact.temperature_scaler(logits), dim=1).numpy()
    y_pred_idx = proba.argmax(axis=1)
    model_f1 = f1_score(y_true_idx, y_pred_idx, average="macro", labels=range(n_classes))

    majority_class = int(pd.Series(y_true_idx).mode().iloc[0])
    majority_pred = np.full_like(y_true_idx, majority_class)
    baseline_f1 = f1_score(y_true_idx, majority_pred, average="macro", labels=range(n_classes))

    assert model_f1 > baseline_f1 * 1.3, (
        f"model macro-F1 ({model_f1:.3f}) does not clearly beat the majority-class "
        f"baseline ({baseline_f1:.3f})"
    )


def test_temperature_scaling_improves_brier_score_when_miscalibrated():
    """Unit test of the calibration mechanism itself, on a controlled
    deliberately-overconfident scenario. The demo model's real test-set
    Brier improvement is genuine but statistically thin at this dataset's
    scale (300 val / 300 test records) — this test instead verifies
    TemperatureScaler.fit() does what it's supposed to do: given logits
    that are over-scaled (the classic overconfidence failure mode it
    exists to correct), it should measurably reduce Brier score on a
    held-out set from the same distribution.
    """
    rng = np.random.default_rng(0)
    n_classes = 4
    n = 2000

    true_labels = rng.integers(0, n_classes, size=n)
    base_logits = rng.normal(0, 1, size=(n, n_classes))
    base_logits[np.arange(n), true_labels] += 2.0
    overconfident_logits = base_logits * 4.0

    val_logits = torch.tensor(overconfident_logits[:1000], dtype=torch.float32)
    val_labels = torch.tensor(true_labels[:1000], dtype=torch.long)
    test_logits = torch.tensor(overconfident_logits[1000:], dtype=torch.float32)
    test_labels = true_labels[1000:]

    with torch.no_grad():
        proba_uncalibrated = torch.softmax(test_logits, dim=1).numpy()
    brier_uncalibrated = multiclass_brier_score(test_labels, proba_uncalibrated, n_classes)

    scaler = TemperatureScaler()
    scaler.fit(val_logits, val_labels)
    with torch.no_grad():
        proba_calibrated = torch.softmax(scaler(test_logits), dim=1).numpy()
    brier_calibrated = multiclass_brier_score(test_labels, proba_calibrated, n_classes)

    assert brier_calibrated < brier_uncalibrated


def test_explain_returns_three_named_features_supporting_prediction():
    artifact = ModelArtifact.load()

    record = {
        "maternal_age": 34,
        "bmi": 34.0,
        "parity": 1,
        "gestational_age_weeks": 39,
        "systolic_bp": 150,
        "diastolic_bp": 95,
        "prior_csection": True,
        "gestational_diabetes": True,
        "hypertension": True,
        "ethnicity": "White British",
        "deprivation_decile": 5,
        "booking_delay_weeks": 2.0,
    }

    drivers = explain(record)

    assert len(drivers) == 3
    for name, shap_value, direction in drivers:
        assert isinstance(name, str) and name
        assert name not in artifact.feature_columns  # translated, not a raw column name
        assert isinstance(shap_value, float)
        assert "likelihood" in direction

    assert sum(value for _, value, _ in drivers) > 0
