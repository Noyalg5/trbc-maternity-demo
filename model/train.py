"""Trains MaternityMLP: weighted cross-entropy for class imbalance, early
stopping on validation macro-F1, then post-hoc temperature scaling for
calibrated probabilities. Persists a fully versioned, self-contained
artifact bundle to model/runs/<version>/, then runs evaluate.py and
explain.py against it to populate model_card.md and the report directory.

Invoked via `make train` (`python -m model.train`). All hyperparameters
come from config.yaml, never hardcoded here.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

from data.generate import BIRTH_OUTCOMES
from model.evaluate import evaluate
from model.explain import generate_global_summary
from model.net import MaternityMLP, TemperatureScaler
from pipeline.config import REPO_ROOT, load_config

RUNS_DIR = REPO_ROOT / "model" / "runs"
NON_FEATURE_COLUMNS = ("patient_ref", "birth_outcome")


def _load_split(processed_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / f"{name}.parquet")


def _to_tensors(
    df: pd.DataFrame, feature_columns: list[str], class_to_idx: dict[str, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    X = df[feature_columns].astype("float32").to_numpy()
    y = df["birth_outcome"].map(class_to_idx).to_numpy()
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def _data_version(processed_dir: Path) -> str:
    """Content hash of the processed splits — changes whenever `make data`
    regenerates the dataset, giving the model card a concrete data version.
    """
    digest = hashlib.sha256()
    for name in ("train", "val", "test"):
        digest.update((processed_dir / f"{name}.parquet").read_bytes())
    return digest.hexdigest()[:12]


def _render_model_card(
    run_dir: Path,
    model_cfg: dict,
    input_dim: int,
    data_version: str,
    n_train: int,
    n_val: int,
    n_test: int,
    best_val_f1: float,
    temperature: float,
    eval_result: dict,
) -> None:
    headline = eval_result["headline"]
    per_class_lines = "\n".join(
        f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
        f"{m['roc_auc_ovr']:.3f} | {m['support']} |"
        for name, m in headline["per_class"].items()
    )

    content = f"""# Model Card — {run_dir.name}

## Architecture

MaternityMLP: {model_cfg['hidden_layers']} hidden layer(s) x
{model_cfg['hidden_units']} units, dropout {model_cfg['dropout']}, softmax
over {len(BIRTH_OUTCOMES)} outcome classes. Input dimension: {input_dim}
engineered features. Trained with class-weighted cross-entropy and early
stopping on validation macro-F1 (patience {model_cfg['early_stopping_patience']}).
Probabilities are post-hoc calibrated via temperature scaling
(T = {temperature:.3f}) fit on the validation set.

Production note: this compact MLP is a demo stand-in for a deeper network
with an added RNN branch over longitudinal antenatal time-series (see
PROJECT.md). The training/eval/explainability harness this model card
documents does not change when that swap happens.

## Data

- Data version (sha256 of processed train/val/test parquet, truncated): `{data_version}`
- Source: synthetic (see data/RATIONALE.md for generation rationale/disclaimer)
- Split sizes: train={n_train}, val={n_val}, test={n_test}

## Metrics (test set)

- Accuracy: {headline['accuracy']:.3f}
- Macro-F1: {headline['macro_f1']:.3f}
- Brier score (calibrated): {headline['brier_score']:.4f}
- Brier score (uncalibrated): {eval_result['brier_uncalibrated']:.4f}
- Best validation macro-F1 (early stopping criterion): {best_val_f1:.3f}

| Outcome | Precision | Recall | F1 | ROC-AUC (OvR) | Support |
|---|---|---|---|---|---|
{per_class_lines}

Full evaluation detail: `model/reports/evaluation.md`. Fairness audit
(design invariant (e)): `model/reports/fairness.md`. Global feature
importance: `model/reports/summary_plot.png`.

## Intended use

Proof-of-concept for the TRBC/MMU KTP: demonstrates a calibrated,
explainable birth-outcome prediction service architecture end to end. All
predictions must be paired with a SHAP explanation (model/explain.py) —
design invariant (d).

## Limitations

- Trained on synthetic data with hand-specified, clinically-informed but
  **not epidemiologically validated** relationships (data/RATIONALE.md).
  Metrics reported here reflect performance on that synthetic distribution
  only and say nothing about performance on real patients.
- Not validated for clinical decision-making. Must be retrained and
  revalidated on real historical TRBC/NHS data (via MySQLSource /
  NHSFHIRSource) before any non-demo use, including a full fairness
  re-audit on the real population's demographics.
- Compact 2-layer MLP; no temporal/longitudinal modeling of antenatal
  visits (planned as an RNN branch in production).
- Temperature scaling is fit on only {n_val} validation records. At this
  demo scale its test-set Brier/ECE improvement can be small or vary run
  to run (see `model/reports/evaluation.md` for this run's actual
  pre/post numbers) — the calibration *mechanism* itself is validated
  independently in `tests/test_model.py` on a controlled scenario.
  Production's much larger validation set removes this noise floor.
"""
    (run_dir / "model_card.md").write_text(content)


def main() -> None:
    config = load_config()
    model_cfg = config["model"]
    data_cfg = config["data"]
    processed_dir = REPO_ROOT / config["pipeline"]["processed_dir"]

    train_df = _load_split(processed_dir, "train")
    val_df = _load_split(processed_dir, "val")
    test_df = _load_split(processed_dir, "test")

    feature_columns = [c for c in train_df.columns if c not in NON_FEATURE_COLUMNS]
    class_to_idx = {name: i for i, name in enumerate(BIRTH_OUTCOMES)}

    X_train, y_train = _to_tensors(train_df, feature_columns, class_to_idx)
    X_val, y_val = _to_tensors(val_df, feature_columns, class_to_idx)

    class_weights = compute_class_weight(
        "balanced", classes=np.arange(len(BIRTH_OUTCOMES)), y=y_train.numpy()
    )
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32)

    torch.manual_seed(data_cfg["random_seed"])
    model = MaternityMLP(
        input_dim=len(feature_columns),
        n_classes=len(BIRTH_OUTCOMES),
        hidden_layers=model_cfg["hidden_layers"],
        hidden_units=model_cfg["hidden_units"],
        dropout=model_cfg["dropout"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=model_cfg["lr"])
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)

    batch_size = model_cfg["batch_size"]
    n_train = len(X_train)
    patience = model_cfg["early_stopping_patience"]

    best_val_f1 = -1.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(model_cfg["epochs"]):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= n_train

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val).argmax(dim=1).numpy()
        val_f1 = f1_score(y_val.numpy(), val_preds, average="macro")

        print(f"epoch {epoch:03d}  train_loss={epoch_loss:.4f}  val_macro_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})")
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = model(X_val)
    temperature_scaler = TemperatureScaler()
    temperature_scaler.fit(val_logits, y_val)
    temperature = float(temperature_scaler.temperature.item())
    print(f"Fitted temperature: {temperature:.4f}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), run_dir / "model.pt")
    with open(run_dir / "temperature.json", "w") as f:
        json.dump({"temperature": temperature}, f)
    with open(run_dir / "feature_columns.json", "w") as f:
        json.dump(feature_columns, f)
    with open(run_dir / "model_config.json", "w") as f:
        json.dump(
            {
                "input_dim": len(feature_columns),
                "n_classes": len(BIRTH_OUTCOMES),
                "hidden_layers": model_cfg["hidden_layers"],
                "hidden_units": model_cfg["hidden_units"],
                "dropout": model_cfg["dropout"],
                "version": run_id,
            },
            f,
        )
    shutil.copy(processed_dir / "scaler.joblib", run_dir / "scaler.joblib")

    (RUNS_DIR / "latest.txt").write_text(run_id)

    eval_result = evaluate(version=run_id)
    print(
        f"Test accuracy={eval_result['headline']['accuracy']:.3f} "
        f"macro_f1={eval_result['headline']['macro_f1']:.3f}"
    )

    summary_plot_path = generate_global_summary(version=run_id)
    print(f"Wrote {summary_plot_path}")

    _render_model_card(
        run_dir=run_dir,
        model_cfg=model_cfg,
        input_dim=len(feature_columns),
        data_version=_data_version(processed_dir),
        n_train=len(train_df),
        n_val=len(val_df),
        n_test=len(test_df),
        best_val_f1=best_val_f1,
        temperature=temperature,
        eval_result=eval_result,
    )

    print(f"Model version {run_id} written to {run_dir}")


if __name__ == "__main__":
    main()
