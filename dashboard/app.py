"""Clinician/KTP-panel dashboard (PROJECT.md): cohort representativeness,
model performance, fairness audit, and live inference — all reading from
persisted /data/reports + /model/reports artifacts, plus a live call to
/service's /predict for the inference tab. No re-training or re-evaluation
happens in this app; every metric here was computed by `make data` /
`make train` and simply displayed here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args, get_origin

import httpx
import streamlit as st

from dashboard.charts import (
    confusion_matrix_heatmap,
    histogram_from_bins,
    labeled_bar_chart,
    roc_curves_plot,
    shap_waterfall,
    stacked_outcome_bars,
)
from dashboard.data_loaders import (
    calibration_plot_path,
    load_cohort_summary,
    load_model_card,
    load_model_metrics,
    summary_plot_path,
)
from pipeline.config import load_config
from service.schemas import ClinicalFeatures

st.set_page_config(page_title="TRBC Maternity Dashboard", page_icon="📊", layout="wide")

config = load_config()

st.title("TRBC Maternity Prediction — Clinical & Fairness Dashboard")
st.caption(
    "MMU/TRBC KTP proof of concept. Serves diverse UK demographics — "
    "representativeness and equity are tracked as first-class metrics "
    "throughout, per PROJECT.md design invariant (e)."
)

tab_cohort, tab_model, tab_fairness, tab_inference = st.tabs(
    ["Cohort", "Model performance", "Fairness", "Live inference"]
)


# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------
with tab_cohort:
    summary = load_cohort_summary()
    if summary is None:
        st.warning("No data/reports/summary.json found — run `make data` first.")
    else:
        st.metric("Cohort size", f"{summary['n_records']:,} records")

        col1, col2 = st.columns(2)
        with col1:
            age_bins = summary["numeric_histograms"]["maternal_age"]
            st.pyplot(
                histogram_from_bins(
                    age_bins["bin_edges"], age_bins["counts"], title="Maternal age", xlabel="Years"
                )
            )
        with col2:
            bmi_bins = summary["numeric_histograms"]["bmi"]
            st.pyplot(histogram_from_bins(bmi_bins["bin_edges"], bmi_bins["counts"], title="BMI", xlabel="BMI"))

        col3, col4 = st.columns(2)
        with col3:
            ethnicity_pct = summary["ethnicity_distribution_pct"]
            st.pyplot(
                labeled_bar_chart(
                    list(ethnicity_pct.keys()),
                    list(ethnicity_pct.values()),
                    ylabel="% of cohort",
                    title="Ethnicity distribution",
                )
            )
        with col4:
            deprivation_pct = summary["deprivation_distribution_pct"]
            deciles = sorted(deprivation_pct.keys(), key=int)
            st.pyplot(
                labeled_bar_chart(
                    deciles,
                    [deprivation_pct[d] for d in deciles],
                    ylabel="% of cohort",
                    title="Deprivation decile (1 = most deprived)",
                )
            )

        st.subheader("Outcome base rates")
        outcome_pct = summary["outcome_base_rates_pct"]
        st.pyplot(
            labeled_bar_chart(
                [k.replace("_", " ").title() for k in outcome_pct.keys()],
                list(outcome_pct.values()),
                ylabel="% of cohort",
                title="Birth outcome base rates",
            )
        )

        st.subheader("Equity view: outcome mix by demographic group")
        st.caption(
            "If the model and the underlying data are representative, the outcome mix "
            "should stay broadly consistent across groups — large swings are worth "
            "investigating alongside the Fairness tab."
        )
        eq_col1, eq_col2 = st.columns(2)
        with eq_col1:
            st.pyplot(
                stacked_outcome_bars(
                    summary["outcome_by_ethnicity_pct"], title="Outcome mix by ethnicity", xlabel="Ethnicity"
                )
            )
        with eq_col2:
            by_dep = summary["outcome_by_deprivation_decile_pct"]
            by_dep_sorted = {d: by_dep[d] for d in sorted(by_dep.keys(), key=int)}
            st.pyplot(
                stacked_outcome_bars(
                    by_dep_sorted, title="Outcome mix by deprivation decile", xlabel="Deprivation decile"
                )
            )


# ---------------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------------
with tab_model:
    metrics = load_model_metrics()
    if metrics is None:
        st.warning("No model/reports/metrics.json found — run `make train` first.")
    else:
        st.caption(f"Model version: `{metrics['version']}`")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['headline']['accuracy'] * 100:.1f}%")
        m2.metric("Macro-F1", f"{metrics['headline']['macro_f1']:.3f}")
        m3.metric(
            "Brier score (calibrated)",
            f"{metrics['headline']['brier_score']:.4f}",
            delta=f"{metrics['headline']['brier_score'] - metrics['brier_uncalibrated']:.4f} vs uncalibrated",
            delta_color="inverse",
        )
        m4.metric(
            "Expected calibration error",
            f"{metrics['ece_post']:.4f}",
            delta=f"{metrics['ece_post'] - metrics['ece_pre']:.4f} vs pre-calibration",
            delta_color="inverse",
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Confusion matrix")
            st.pyplot(confusion_matrix_heatmap(metrics["confusion_matrix"], metrics["class_names"]))
        with col2:
            st.subheader("Per-class ROC (one-vs-rest)")
            st.pyplot(roc_curves_plot(metrics["roc_curves"]))

        st.subheader("Calibration curve (pre vs post temperature scaling)")
        cal_path = calibration_plot_path()
        if cal_path.exists():
            st.image(str(cal_path))
        else:
            st.info("No calibration_curve.png found — run `make train` first.")

        with st.expander("Model card"):
            card = load_model_card(metrics["version"])
            st.markdown(card if card else "_No model card found for this version._")


# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------
with tab_fairness:
    metrics = load_model_metrics()
    if metrics is None:
        st.warning("No model/reports/metrics.json found — run `make train` first.")
    else:
        st.caption(
            "Design invariant (e): fairness/equity metrics are first-class, not a "
            "bolt-on audit. Slices in red are flagged (>10% macro-F1 drop vs the "
            "mean macro-F1 across that attribute's own groups)."
        )

        for attribute, label in (("ethnicity", "Ethnicity"), ("deprivation_quartile", "Deprivation Quartile")):
            data = metrics["fairness"][attribute]
            slices = data["slices"]

            st.subheader(f"By {label}")
            g1, g2 = st.columns(2)
            g1.metric("Demographic parity gap", f"{data['demographic_parity_gap']:.3f}")
            g2.metric("Equalized odds gap", f"{data['equalized_odds_gap']:.3f}")

            groups = [row["group"] for row in slices]
            f1_scores = [row["macro_f1"] for row in slices]
            flagged = [row["flagged"] for row in slices]
            st.pyplot(
                labeled_bar_chart(
                    groups, f1_scores, ylabel="Macro-F1", title=f"Macro-F1 by {label.lower()}", highlight_mask=flagged
                )
            )

            flagged_groups = [row["group"] for row in slices if row["flagged"]]
            if flagged_groups:
                st.error(f"Flagged: {', '.join(str(g) for g in flagged_groups)} — see bars in red above.")
            else:
                st.success("No slice flagged for this attribute.")

            # Plain markdown table, not st.dataframe(): st.dataframe also
            # routes through pyarrow's pandas conversion, which segfaults
            # in this environment (same root cause as charts — see
            # dashboard/charts.py's module docstring). Flagged rows are
            # highlighted using Streamlit markdown's :red[...] syntax.
            header = "| Group | n | Accuracy | Macro-F1 | F1 drop vs mean | Flagged |"
            separator = "| --- | --- | --- | --- | --- | --- |"
            rows = []
            for row in slices:
                cells = [
                    str(row["group"]),
                    str(row["n"]),
                    f"{row['accuracy']:.3f}",
                    f"{row['macro_f1']:.3f}",
                    f"{row['f1_drop_vs_mean_pct']:.1f}%",
                    "Yes" if row["flagged"] else "No",
                ]
                line = "| " + " | ".join(cells) + " |"
                if row["flagged"]:
                    line = f"| :red[{'] | :red['.join(cells)}] |"
                rows.append(line)
            st.markdown("\n".join([header, separator, *rows]))


# ---------------------------------------------------------------------------
# Live inference
# ---------------------------------------------------------------------------
with tab_inference:
    st.caption("Calls the live /predict service — no re-training or cached results here.")

    with st.form("dashboard_inference_form"):
        values: dict = {}
        cols = st.columns(3)
        for i, (name, field) in enumerate(ClinicalFeatures.model_fields.items()):
            label = name.replace("_", " ").capitalize()
            ge = next((c.ge for c in field.metadata if hasattr(c, "ge")), None)
            le = next((c.le for c in field.metadata if hasattr(c, "le")), None)
            annotation = field.annotation
            with cols[i % 3]:
                if annotation is bool:
                    values[name] = st.checkbox(label)
                elif get_origin(annotation) is Literal:
                    values[name] = st.selectbox(label, get_args(annotation))
                elif annotation is int:
                    values[name] = st.number_input(label, min_value=ge, max_value=le, value=(ge + le) // 2, step=1)
                elif annotation is float:
                    values[name] = st.number_input(
                        label, min_value=float(ge), max_value=float(le), value=(ge + le) / 2, step=0.5
                    )
        submitted = st.form_submit_button("Run prediction")

    if submitted:
        try:
            response = httpx.post(
                f"{config['chatbot']['service_base_url']}/predict", json=values, timeout=30
            )
            response.raise_for_status()
            st.session_state.dashboard_prediction = response.json()
        except httpx.HTTPStatusError as e:
            st.error(f"Prediction service rejected the input: {e.response.text}")
            st.session_state.dashboard_prediction = None
        except httpx.HTTPError as e:
            st.error(f"Could not reach the prediction service: {e}")
            st.session_state.dashboard_prediction = None

    prediction = st.session_state.get("dashboard_prediction")
    if prediction:
        st.subheader("Result")
        col1, col2 = st.columns([1, 1])
        with col1:
            st.metric(
                "Predicted outcome",
                prediction["outcome"].replace("_", " ").title(),
                f"{prediction['confidence'] * 100:.1f}% confidence",
            )
            for outcome_label, probability in prediction["probabilities"].items():
                st.write(f"{outcome_label.replace('_', ' ').title()}: {probability * 100:.1f}%")
                st.progress(probability)
            st.caption(f"Model version: {prediction['model_version']}")
        with col2:
            st.pyplot(shap_waterfall(prediction["explanations"], prediction["outcome"]))
    else:
        st.info("Fill in the form above and click 'Run prediction' to see a result.")
