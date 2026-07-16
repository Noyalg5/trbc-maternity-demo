"""Feature engineering stage, split into two parts to avoid data leakage:

- `engineer_features()` — deterministic per-row features (one-hot ethnicity,
  bp_ratio, high_risk flag). No cross-row statistics involved, so this is safe
  to run before splitting.
- `fit_scaler()` / `apply_scaler()` — standardization. Must be fit on the
  train split only and applied to val/test with those fitted parameters, or
  val/test statistics leak into training signal. Callers must split() first,
  then fit_scaler(train), then apply_scaler() to all three splits.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

from data.generate import ETHNICITY_CATEGORIES

NUMERIC_FEATURES = [
    "maternal_age",
    "bmi",
    "parity",
    "gestational_age_weeks",
    "systolic_bp",
    "diastolic_bp",
    "deprivation_decile",
    "booking_delay_weeks",
    "bp_ratio",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["bp_ratio"] = df["systolic_bp"] / df["diastolic_bp"]
    df["high_risk"] = (
        df["prior_csection"]
        | df["hypertension"]
        | df["gestational_diabetes"]
        | (df["bmi"] >= 35)
    ).astype(int)

    ethnicity_dummies = pd.get_dummies(
        pd.Categorical(df["ethnicity"], categories=ETHNICITY_CATEGORIES),
        prefix="ethnicity",
    ).astype(int)
    df = pd.concat([df.drop(columns=["ethnicity"]), ethnicity_dummies], axis=1)

    return df


def fit_scaler(
    train_df: pd.DataFrame, numeric_cols: list[str] = NUMERIC_FEATURES
) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(train_df[numeric_cols])
    return scaler


def apply_scaler(
    df: pd.DataFrame,
    scaler: StandardScaler,
    numeric_cols: list[str] = NUMERIC_FEATURES,
) -> pd.DataFrame:
    df = df.copy()
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    return df
