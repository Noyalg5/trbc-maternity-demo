"""Test-set evaluation: headline metrics, calibration (pre/post temperature
scaling), and a fairness audit sliced by ethnicity and deprivation quartile.

Run standalone via `python -m model.evaluate [version]` to (re)generate
model/reports/evaluation.md, model/reports/calibration_curve.png, and
model/reports/fairness.md for a persisted training run. Also called by
train.py so model_card.md can embed the same test-set metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from model.artifact import ModelArtifact
from model.features import deprivation_quartile, reconstruct_ethnicity
from pipeline.config import REPO_ROOT, load_config
from pipeline.reports import dataframe_to_markdown

REPORTS_DIR = REPO_ROOT / "model" / "reports"
FAIRNESS_F1_DROP_THRESHOLD = 0.10


def multiclass_brier_score(y_true_idx: np.ndarray, y_proba: np.ndarray, n_classes: int) -> float:
    """Mean squared error between predicted probabilities and one-hot
    labels, summed over classes — the standard multi-class generalization
    of the (binary) Brier score.
    """
    y_onehot = np.eye(n_classes)[y_true_idx]
    return float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))


def compute_headline_metrics(
    y_true_idx: np.ndarray, y_pred_idx: np.ndarray, y_proba: np.ndarray, class_names: list[str]
) -> dict:
    n_classes = len(class_names)
    accuracy = accuracy_score(y_true_idx, y_pred_idx)
    macro_f1 = f1_score(y_true_idx, y_pred_idx, average="macro", labels=range(n_classes), zero_division=0)
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        y_true_idx, y_pred_idx, labels=range(n_classes), zero_division=0
    )
    roc_auc_per_class = roc_auc_score(
        y_true_idx, y_proba, multi_class="ovr", average=None, labels=list(range(n_classes))
    )
    brier = multiclass_brier_score(y_true_idx, y_proba, n_classes)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "brier_score": brier,
        "per_class": {
            class_names[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1_per_class[i]),
                "roc_auc_ovr": float(roc_auc_per_class[i]),
                "support": int(support[i]),
            }
            for i in range(n_classes)
        },
    }


def calibration_table(y_true_idx: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Reliability-diagram data: mean predicted confidence vs empirical
    accuracy, binned by the model's max predicted probability.
    """
    confidences = y_proba.max(axis=1)
    predictions = y_proba.argmax(axis=1)
    correct = (predictions == y_true_idx).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.clip(np.digitize(confidences, bin_edges) - 1, 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin": f"{bin_edges[b]:.1f}-{bin_edges[b + 1]:.1f}",
                "mean_confidence": float(confidences[mask].mean()),
                "empirical_accuracy": float(correct[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(table: pd.DataFrame, n_total: int) -> float:
    if table.empty:
        return 0.0
    return float(
        sum(
            (row["count"] / n_total) * abs(row["mean_confidence"] - row["empirical_accuracy"])
            for _, row in table.iterrows()
        )
    )


def _demographic_parity_gap(y_pred_idx: np.ndarray, groups: pd.Series, n_classes: int) -> float:
    max_gap = 0.0
    for c in range(n_classes):
        rates = []
        for g in groups.unique():
            mask = (groups == g).to_numpy()
            if mask.sum() == 0:
                continue
            rates.append((y_pred_idx[mask] == c).mean())
        if len(rates) > 1:
            max_gap = max(max_gap, max(rates) - min(rates))
    return max_gap


def _equalized_odds_gap(
    y_true_idx: np.ndarray, y_pred_idx: np.ndarray, groups: pd.Series, n_classes: int
) -> float:
    max_gap = 0.0
    for c in range(n_classes):
        tprs, fprs = [], []
        for g in groups.unique():
            mask = (groups == g).to_numpy()
            positive = mask & (y_true_idx == c)
            negative = mask & (y_true_idx != c)
            if positive.sum() > 0:
                tprs.append((y_pred_idx[positive] == c).mean())
            if negative.sum() > 0:
                fprs.append((y_pred_idx[negative] == c).mean())
        gap = 0.0
        if len(tprs) > 1:
            gap = max(gap, max(tprs) - min(tprs))
        if len(fprs) > 1:
            gap = max(gap, max(fprs) - min(fprs))
        max_gap = max(max_gap, gap)
    return max_gap


def slice_metrics(
    y_true_idx: np.ndarray, y_pred_idx: np.ndarray, groups: pd.Series, class_names: list[str]
) -> pd.DataFrame:
    rows = []
    for g in sorted(groups.unique()):
        mask = (groups == g).to_numpy()
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "group": g,
                "n": int(mask.sum()),
                "accuracy": accuracy_score(y_true_idx[mask], y_pred_idx[mask]),
                "macro_f1": f1_score(
                    y_true_idx[mask],
                    y_pred_idx[mask],
                    average="macro",
                    labels=range(len(class_names)),
                    zero_division=0,
                ),
            }
        )
    df = pd.DataFrame(rows)
    mean_f1 = df["macro_f1"].mean()
    df["f1_drop_vs_mean_pct"] = ((mean_f1 - df["macro_f1"]) / mean_f1 * 100).round(1)
    df["flagged"] = df["f1_drop_vs_mean_pct"] > (FAIRNESS_F1_DROP_THRESHOLD * 100)
    return df.round({"accuracy": 3, "macro_f1": 3})


def fairness_audit(
    test_df: pd.DataFrame,
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    class_names: list[str],
) -> dict:
    ethnicity = reconstruct_ethnicity(test_df)
    dep_quartile = deprivation_quartile(test_df)
    n_classes = len(class_names)

    return {
        "ethnicity": {
            "slices": slice_metrics(y_true_idx, y_pred_idx, ethnicity, class_names),
            "demographic_parity_gap": _demographic_parity_gap(y_pred_idx, ethnicity, n_classes),
            "equalized_odds_gap": _equalized_odds_gap(y_true_idx, y_pred_idx, ethnicity, n_classes),
        },
        "deprivation_quartile": {
            "slices": slice_metrics(y_true_idx, y_pred_idx, dep_quartile, class_names),
            "demographic_parity_gap": _demographic_parity_gap(y_pred_idx, dep_quartile, n_classes),
            "equalized_odds_gap": _equalized_odds_gap(y_true_idx, y_pred_idx, dep_quartile, n_classes),
        },
    }


def compute_confusion_matrix(y_true_idx: np.ndarray, y_pred_idx: np.ndarray, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true_idx, y_pred_idx, labels=range(n_classes))


def compute_roc_curves(y_true_idx: np.ndarray, y_proba: np.ndarray, class_names: list[str]) -> dict:
    """One-vs-rest ROC curve points per class, for the dashboard's
    per-class ROC plot — the scalar AUC in compute_headline_metrics isn't
    enough to draw one.
    """
    curves = {}
    for i, name in enumerate(class_names):
        binary_true = (y_true_idx == i).astype(int)
        fpr, tpr, _ = roc_curve(binary_true, y_proba[:, i])
        curves[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    return curves


def render_metrics_json(
    *,
    version: str,
    class_names: list[str],
    headline: dict,
    brier_uncalibrated: float,
    ece_pre: float,
    ece_post: float,
    cal_pre: pd.DataFrame,
    cal_post: pd.DataFrame,
    confusion: np.ndarray,
    roc_curves: dict,
    fairness: dict,
    output_path: Path,
) -> None:
    """Structured companion to evaluation.md/fairness.md/calibration_curve.png
    for downstream consumers (the dashboard) that need machine-readable
    numbers rather than scraping markdown or parsing images.
    """
    payload = {
        "version": version,
        "class_names": class_names,
        "headline": headline,
        "brier_uncalibrated": brier_uncalibrated,
        "ece_pre": ece_pre,
        "ece_post": ece_post,
        "calibration": {
            "pre": cal_pre.to_dict(orient="records"),
            "post": cal_post.to_dict(orient="records"),
        },
        "confusion_matrix": confusion.tolist(),
        "roc_curves": roc_curves,
        "fairness": {
            attribute: {
                "slices": data["slices"].to_dict(orient="records"),
                "demographic_parity_gap": data["demographic_parity_gap"],
                "equalized_odds_gap": data["equalized_odds_gap"],
            }
            for attribute, data in fairness.items()
        },
    }
    output_path.write_text(json.dumps(payload, indent=2, default=str))


def render_calibration_plot(cal_pre: pd.DataFrame, cal_post: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    if not cal_pre.empty:
        ax.plot(cal_pre["mean_confidence"], cal_pre["empirical_accuracy"], "o-", label="Pre-calibration")
    if not cal_post.empty:
        ax.plot(cal_post["mean_confidence"], cal_post["empirical_accuracy"], "o-", label="Post-calibration")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Calibration curve (pre vs post temperature scaling)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def render_evaluation_md(
    headline: dict,
    brier_uncalibrated: float,
    ece_pre: float,
    ece_post: float,
    cal_pre: pd.DataFrame,
    cal_post: pd.DataFrame,
    output_path: Path,
) -> None:
    per_class_df = pd.DataFrame(headline["per_class"]).T
    per_class_df.index.name = "outcome"

    lines = [
        "# Test Set Evaluation",
        "",
        f"- Accuracy: **{headline['accuracy']:.3f}**",
        f"- Macro-F1: **{headline['macro_f1']:.3f}**",
        f"- Brier score (calibrated): **{headline['brier_score']:.4f}**",
        f"- Brier score (uncalibrated): **{brier_uncalibrated:.4f}**",
        f"- Expected calibration error (pre): **{ece_pre:.4f}**",
        f"- Expected calibration error (post): **{ece_post:.4f}**",
        "",
        "## Per-class precision / recall / F1 / one-vs-rest ROC-AUC",
        "",
        dataframe_to_markdown(per_class_df.round(3)),
        "",
        "## Calibration curve — pre temperature scaling",
        "",
        dataframe_to_markdown(cal_pre.round(3)) if not cal_pre.empty else "_no data_",
        "",
        "## Calibration curve — post temperature scaling",
        "",
        dataframe_to_markdown(cal_post.round(3)) if not cal_post.empty else "_no data_",
        "",
        "See `calibration_curve.png` for the corresponding reliability diagram.",
        "",
    ]
    output_path.write_text("\n".join(lines))


def render_fairness_md(fairness: dict, overall_macro_f1: float, output_path: Path) -> None:
    lines = [
        "# Fairness Audit",
        "",
        "Design invariant (e) in PROJECT.md: fairness/equity metrics are "
        "first-class, computed alongside every model evaluation. Slices "
        f"flagged below have macro-F1 more than "
        f"{FAIRNESS_F1_DROP_THRESHOLD * 100:.0f}% below the mean macro-F1 "
        "across that attribute's own groups (not the pooled test-set "
        "metric, which the majority group dominates).",
        "",
        f"Overall test-set macro-F1: **{overall_macro_f1:.3f}**",
        "",
    ]

    for attribute, label in (("ethnicity", "Ethnicity"), ("deprivation_quartile", "Deprivation Quartile")):
        data = fairness[attribute]
        slices = data["slices"]
        flagged = slices[slices["flagged"]]
        lines += [
            f"## By {label}",
            "",
            f"- Demographic parity gap (max class-wise rate spread across groups): "
            f"**{data['demographic_parity_gap']:.3f}**",
            f"- Equalized odds gap (max TPR/FPR spread across groups): "
            f"**{data['equalized_odds_gap']:.3f}**",
            "",
            dataframe_to_markdown(slices),
            "",
        ]
        if not flagged.empty:
            lines.append(
                f"**Flagged:** {', '.join(str(g) for g in flagged['group'])} — "
                f"macro-F1 more than {FAIRNESS_F1_DROP_THRESHOLD * 100:.0f}% below "
                f"the mean for this attribute."
            )
        else:
            lines.append("No slice flagged for this attribute.")
        lines.append("")

    output_path.write_text("\n".join(lines))


def evaluate(version: str | None = None) -> dict:
    config = load_config()
    processed_dir = REPO_ROOT / config["pipeline"]["processed_dir"]
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    artifact = ModelArtifact.load(version)
    class_to_idx = {name: i for i, name in enumerate(artifact.class_names)}
    y_true_idx = test_df["birth_outcome"].map(class_to_idx).to_numpy()

    X = test_df[artifact.feature_columns].astype("float32").to_numpy()
    with torch.no_grad():
        logits = artifact.model(torch.tensor(X))
        proba_uncalibrated = torch.softmax(logits, dim=1).numpy()
        proba_calibrated = torch.softmax(artifact.temperature_scaler(logits), dim=1).numpy()

    y_pred_idx = proba_calibrated.argmax(axis=1)
    n_classes = len(artifact.class_names)

    headline = compute_headline_metrics(y_true_idx, y_pred_idx, proba_calibrated, artifact.class_names)
    brier_uncalibrated = multiclass_brier_score(y_true_idx, proba_uncalibrated, n_classes)

    cal_pre = calibration_table(y_true_idx, proba_uncalibrated)
    cal_post = calibration_table(y_true_idx, proba_calibrated)
    ece_pre = expected_calibration_error(cal_pre, len(y_true_idx))
    ece_post = expected_calibration_error(cal_post, len(y_true_idx))

    fairness = fairness_audit(test_df, y_true_idx, y_pred_idx, artifact.class_names)
    confusion = compute_confusion_matrix(y_true_idx, y_pred_idx, n_classes)
    roc_curves = compute_roc_curves(y_true_idx, proba_calibrated, artifact.class_names)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    render_evaluation_md(
        headline, brier_uncalibrated, ece_pre, ece_post, cal_pre, cal_post, REPORTS_DIR / "evaluation.md"
    )
    render_calibration_plot(cal_pre, cal_post, REPORTS_DIR / "calibration_curve.png")
    render_fairness_md(fairness, headline["macro_f1"], REPORTS_DIR / "fairness.md")
    render_metrics_json(
        version=artifact.version,
        class_names=artifact.class_names,
        headline=headline,
        brier_uncalibrated=brier_uncalibrated,
        ece_pre=ece_pre,
        ece_post=ece_post,
        cal_pre=cal_pre,
        cal_post=cal_post,
        confusion=confusion,
        roc_curves=roc_curves,
        fairness=fairness,
        output_path=REPORTS_DIR / "metrics.json",
    )

    return {
        "version": artifact.version,
        "headline": headline,
        "brier_uncalibrated": brier_uncalibrated,
        "ece_pre": ece_pre,
        "ece_post": ece_post,
        "fairness": fairness,
        "confusion_matrix": confusion,
        "roc_curves": roc_curves,
    }


if __name__ == "__main__":
    run_version = sys.argv[1] if len(sys.argv) > 1 else None
    result = evaluate(run_version)
    print(
        json.dumps(
            {
                "version": result["version"],
                "accuracy": result["headline"]["accuracy"],
                "macro_f1": result["headline"]["macro_f1"],
                "brier_score_calibrated": result["headline"]["brier_score"],
                "brier_score_uncalibrated": result["brier_uncalibrated"],
            },
            indent=2,
        )
    )
