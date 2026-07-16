"""Shared feature-naming and demographic-grouping helpers, used by both
evaluate.py (fairness slicing) and explain.py (human-readable SHAP output).
"""

from __future__ import annotations

import pandas as pd

from data.generate import ETHNICITY_CATEGORIES

FEATURE_DISPLAY_NAMES = {
    "maternal_age": "Maternal age",
    "bmi": "BMI",
    "parity": "Parity (previous births)",
    "gestational_age_weeks": "Gestational age (weeks)",
    "systolic_bp": "Systolic blood pressure",
    "diastolic_bp": "Diastolic blood pressure",
    "prior_csection": "Prior C-section",
    "gestational_diabetes": "Gestational diabetes",
    "hypertension": "Hypertension",
    "deprivation_decile": "Deprivation decile (IMD)",
    "booking_delay_weeks": "Booking delay (weeks)",
    "bp_ratio": "Blood pressure ratio (systolic/diastolic)",
    "high_risk": "High-risk flag",
}

ETHNICITY_COLUMN_PREFIX = "ethnicity_"


def human_feature_name(column: str) -> str:
    if column.startswith(ETHNICITY_COLUMN_PREFIX):
        return f"Ethnicity: {column[len(ETHNICITY_COLUMN_PREFIX):]}"
    return FEATURE_DISPLAY_NAMES.get(column, column)


def reconstruct_ethnicity(df: pd.DataFrame) -> pd.Series:
    """Recovers the original ethnicity category from the one-hot
    `ethnicity_<category>` columns produced by
    pipeline.feature_engineer.engineer_features.
    """
    onehot_cols = [f"{ETHNICITY_COLUMN_PREFIX}{c}" for c in ETHNICITY_CATEGORIES]
    onehot = df[onehot_cols]
    idx = onehot.to_numpy().argmax(axis=1)
    categories = pd.Series(ETHNICITY_CATEGORIES)
    return pd.Series(categories.iloc[idx].to_numpy(), index=df.index, name="ethnicity")


def deprivation_quartile(df: pd.DataFrame) -> pd.Series:
    """Buckets deprivation_decile into quartiles (Q1 = most deprived).

    Quartile membership is invariant under the monotonic (affine)
    standardization applied by the pipeline's scaler, so this works directly
    on the already-scaled `deprivation_decile` column in processed data.
    """
    quartiles = pd.qcut(df["deprivation_decile"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
    return quartiles.astype(str).rename("deprivation_quartile")
