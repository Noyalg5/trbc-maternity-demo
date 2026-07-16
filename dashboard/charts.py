"""Matplotlib chart builders for the dashboard.

Deliberately matplotlib (rendered via st.pyplot), not Streamlit's native
st.bar_chart/st.line_chart: those route through Altair -> pyarrow's pandas
conversion, which segfaults in this environment once scipy is loaded in
the same process (reproduced independently while building /chatbot — see
chatbot/app.py's comment on the same issue). Matplotlib doesn't go through
that Arrow serialization path, so it's the reliable choice here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FLAGGED_COLOR = "#d64545"
NORMAL_COLOR = "#4477aa"
POSITIVE_COLOR = "#2a9d5c"
NEGATIVE_COLOR = "#d64545"
NEUTRAL_COLOR = "#999999"

OUTCOME_COLORS = {
    "spontaneous_vaginal": "#4477aa",
    "assisted_vaginal": "#88ccdd",
    "elective_csection": "#ee9944",
    "emergency_csection": "#cc4444",
}


def labeled_bar_chart(
    labels: list[str],
    values: list[float],
    *,
    ylabel: str = "",
    title: str = "",
    highlight_mask: list[bool] | None = None,
):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    colors = [
        FLAGGED_COLOR if (highlight_mask and highlight_mask[i]) else NORMAL_COLOR
        for i in range(len(values))
    ]
    ax.bar(labels, values, color=colors)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


def histogram_from_bins(bin_edges: list[float], counts: list[int], *, title: str = "", xlabel: str = ""):
    bin_edges = np.array(bin_edges)
    counts = np.array(counts)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(
        bin_edges[:-1],
        counts,
        width=np.diff(bin_edges),
        align="edge",
        color=NORMAL_COLOR,
        edgecolor="white",
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig


def stacked_outcome_bars(by_group: dict[str, dict[str, float]], *, title: str = "", xlabel: str = ""):
    """Outcome mix (%) per demographic group — the core equity/
    representativeness visualization: does the outcome distribution stay
    consistent across ethnicity/deprivation groups, or does it skew?
    """
    groups = list(by_group.keys())
    outcomes = sorted({outcome for rates in by_group.values() for outcome in rates}, key=OUTCOME_COLORS.__contains__)
    fig, ax = plt.subplots(figsize=(6, 4))
    bottoms = np.zeros(len(groups))
    for outcome in outcomes:
        values = np.array([by_group[g].get(outcome, 0.0) for g in groups])
        ax.bar(
            groups,
            values,
            bottom=bottoms,
            label=outcome.replace("_", " ").title(),
            color=OUTCOME_COLORS.get(outcome, NEUTRAL_COLOR),
        )
        bottoms += values
    ax.set_ylabel("% of group")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


def confusion_matrix_heatmap(matrix: list[list[int]], class_names: list[str]):
    matrix_arr = np.array(matrix)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(matrix_arr, cmap="Blues")
    labels = [c.replace("_", " ") for c in class_names]
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    threshold = matrix_arr.max() / 2 if matrix_arr.size else 0
    for i in range(matrix_arr.shape[0]):
        for j in range(matrix_arr.shape[1]):
            ax.text(
                j,
                i,
                str(matrix_arr[i, j]),
                ha="center",
                va="center",
                color="white" if matrix_arr[i, j] > threshold else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def roc_curves_plot(roc_curves: dict):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    for name, curve in roc_curves.items():
        ax.plot(curve["fpr"], curve["tpr"], label=name.replace("_", " "))
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Per-class ROC (one-vs-rest)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def shap_waterfall(drivers: list[dict], predicted_outcome: str):
    """Approximate waterfall built from only the top-3 SHAP values
    /predict returns (its response doesn't expose a SHAP base value) — a
    running-total bar chart from 0 through each driver's contribution,
    ending at their combined total.
    """
    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = [d["feature"] for d in drivers] + ["Top-3 combined"]
    running = 0.0
    bottoms: list[float] = []
    heights: list[float] = []
    colors: list[str] = []
    for d in drivers:
        value = d["shap_value"]
        bottoms.append(min(running, running + value))
        heights.append(abs(value))
        colors.append(POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR)
        running += value
    bottoms.append(0.0)
    heights.append(abs(running))
    colors.append(NEUTRAL_COLOR)

    ax.bar(labels, heights, bottom=bottoms, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("SHAP value (logit scale)")
    ax.set_title(f"Top drivers of: {predicted_outcome.replace('_', ' ')}")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    return fig
