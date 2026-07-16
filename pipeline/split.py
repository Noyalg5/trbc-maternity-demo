"""Split stage: stratified train/val/test split on the target, fixed seed."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def split(
    df: pd.DataFrame,
    ratios: tuple[float, float, float],
    seed: int,
    target_col: str = "birth_outcome",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_ratio, val_ratio, test_ratio = ratios
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-9

    train_df, remainder_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df[target_col],
        random_state=seed,
    )
    relative_test_size = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        remainder_df,
        test_size=relative_test_size,
        stratify=remainder_df[target_col],
        random_state=seed,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
