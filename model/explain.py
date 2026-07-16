"""SHAP-based explainability — design invariant (d) in PROJECT.md: no
prediction is ever returned without an accompanying explanation.

`explain(record)` is the function /service and the chatbot call to pair a
prediction with its top-3 human-readable drivers. `generate_global_summary`
produces the model-wide feature-importance plot for model_card.md /
reporting. Explanations are computed on the model's raw logits (not
softmax probabilities) — SHAP-explaining a softmax output is known to
produce misleading attributions because probabilities are coupled across
classes (raising one class mechanically lowers another without its own
inputs changing); logits don't have that coupling.

DeepExplainer is tried first (gradient-based, fast); if it fails for any
reason (e.g. a torch/shap version incompatibility), this falls back to the
model-agnostic KernelExplainer.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

from model.artifact import ModelArtifact
from model.evaluate import REPORTS_DIR
from model.features import human_feature_name
from pipeline.config import REPO_ROOT, load_config


def _background_sample(artifact: ModelArtifact, config: dict) -> np.ndarray:
    processed_dir = REPO_ROOT / config["pipeline"]["processed_dir"]
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    n = min(config["explainability"]["background_samples"], len(train_df))
    sample = train_df.sample(n=n, random_state=config["data"]["random_seed"])
    return sample[artifact.feature_columns].astype("float32").to_numpy()


def _compute_shap_values(artifact: ModelArtifact, background_X: np.ndarray, X: np.ndarray):
    """Returns (shap_values, method) with shap_values shaped
    (n_samples, n_features, n_classes), trying DeepExplainer first.
    """
    try:
        explainer = shap.DeepExplainer(artifact.model, torch.tensor(background_X))
        raw = explainer.shap_values(torch.tensor(X))
        return _stack_per_class(raw), "deep"
    except Exception:
        def predict_fn(batch: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return artifact.model(torch.tensor(batch, dtype=torch.float32)).numpy()

        explainer = shap.KernelExplainer(predict_fn, background_X)
        raw = explainer.shap_values(X)
        return _stack_per_class(raw), "kernel"


def _stack_per_class(raw) -> np.ndarray:
    """Normalizes shap's version-dependent output (list of per-class arrays,
    or a single stacked array) into (n_samples, n_features, n_classes).
    """
    if isinstance(raw, list):
        return np.stack(raw, axis=-1)
    return raw


def explain(record: dict, version: str | None = None) -> list[tuple[str, float, str]]:
    """Top-3 drivers of the predicted class for a single raw record.

    Returns [(human_feature_name, shap_value, direction), ...], ranked by
    |shap_value|, computed on the predicted class's logit.
    """
    config = load_config()
    artifact = ModelArtifact.load(version)

    background_X = _background_sample(artifact, config)
    instance_X = artifact.preprocess(pd.DataFrame([record])).to_numpy(dtype="float32")

    prediction = artifact.predict(record)
    predicted_class = prediction["outcome"]
    class_idx = artifact.class_names.index(predicted_class)

    shap_values, _method = _compute_shap_values(artifact, background_X, instance_X)
    instance_shap = shap_values[0, :, class_idx]

    top_idx = np.argsort(-np.abs(instance_shap))[:3]
    readable_outcome = predicted_class.replace("_", " ")

    drivers = []
    for i in top_idx:
        column = artifact.feature_columns[i]
        value = float(instance_shap[i])
        direction = (
            f"increases likelihood of {readable_outcome}"
            if value > 0
            else f"decreases likelihood of {readable_outcome}"
        )
        drivers.append((human_feature_name(column), value, direction))
    return drivers


def generate_global_summary(
    version: str | None = None, sample_size: int | None = None
) -> Path:
    """Global SHAP summary bar plot (mean |SHAP| per feature per class)
    over a sample of the test set, written to model/reports/summary_plot.png.
    """
    config = load_config()
    artifact = ModelArtifact.load(version)

    processed_dir = REPO_ROOT / config["pipeline"]["processed_dir"]
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    background_X = _background_sample(artifact, config)

    n = sample_size or min(200, len(test_df))
    sample_df = test_df.sample(n=n, random_state=config["data"]["random_seed"])
    sample_X = sample_df[artifact.feature_columns].astype("float32").to_numpy()

    shap_values, _method = _compute_shap_values(artifact, background_X, sample_X)
    readable_names = [human_feature_name(c) for c in artifact.feature_columns]

    plt.figure()
    shap.summary_plot(
        [shap_values[:, :, c] for c in range(len(artifact.class_names))],
        sample_X,
        feature_names=readable_names,
        class_names=artifact.class_names,
        plot_type="bar",
        show=False,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / "summary_plot.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    return output_path


if __name__ == "__main__":
    path = generate_global_summary()
    print(f"Wrote {path}")
