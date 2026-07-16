"""Clean stage: impute missingness.

Strategy: median imputation for numeric columns. Median is used instead of
mean because these fields (bmi, booking_delay_weeks) are right-skewed with
outliers (e.g. very late bookings) that would pull a mean away from the
typical value; the median is robust to that skew. Any numeric column with
missing values is imputed generically, so this works unchanged regardless of
which DataSource backend (and its own real-world missingness pattern) is
active.
"""

from __future__ import annotations

import pandas as pd


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df
