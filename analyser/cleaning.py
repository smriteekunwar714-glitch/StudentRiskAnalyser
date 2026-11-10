"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Data collection and cleaning (CRISP-DM phases: Data Understanding, Data Preparation).

Cleaning rules
--------------
1. Check that every expected column is present (schema check).
2. Trim whitespace and remove stray quotes from text values.
3. Remove exact duplicate rows.
4. Convert numeric columns; values that are not numbers or are outside the
   documented range become missing (NaN).
5. Categorical values that are not in the allowed list become missing (NaN).
6. Rows without a final grade G3 are removed, because the target cannot be computed.
7. Add the target column: at_risk = 1 if G3 < PASS_MARK else 0.

Other missing values are NOT filled here. They are imputed inside the ML pipeline
using statistics from the training data only, which avoids test-set leakage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def load_raw(path: Path | str = config.RAW_FILE) -> pd.DataFrame:
    """Read the raw UCI CSV file (semicolon separated)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    return pd.read_csv(path, sep=";")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean a raw data frame. Returns (clean data, report of what was changed)."""
    missing_cols = [c for c in config.ALL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input data is missing columns: {missing_cols}")

    df = df[config.ALL_COLUMNS].copy()
    report = {"rows_in": int(len(df))}

    # 2. tidy text values
    for col in config.CATEGORICAL_VALUES:
        df[col] = df[col].astype("string").str.strip().str.strip('"')

    # 3. duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = before - len(df)

    # 4. numeric conversion and range checks
    invalid_numeric = 0
    for col, (low, high) in config.NUMERIC_RANGES.items():
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values.notna() & ((values < low) | (values > high))
        invalid_numeric += int(bad.sum()) + int(values.isna().sum() - df[col].isna().sum())
        values[bad] = np.nan
        df[col] = values.astype("float64")
    report["invalid_numeric_set_missing"] = invalid_numeric

    # 5. categorical domain checks
    invalid_cat = 0
    for col, allowed in config.CATEGORICAL_VALUES.items():
        bad = df[col].notna() & ~df[col].isin(allowed)
        invalid_cat += int(bad.sum())
        df.loc[bad, col] = pd.NA
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    report["invalid_categorical_set_missing"] = invalid_cat

    # 6. target must be known
    before = len(df)
    df = df[df["G3"].notna()].reset_index(drop=True)
    report["rows_without_G3_removed"] = before - len(df)

    # 7. target
    df[config.TARGET] = (df["G3"] < config.PASS_MARK).astype(int)

    report["missing_values_left"] = int(df.drop(columns=[config.TARGET]).isna().sum().sum())
    report["rows_out"] = int(len(df))
    report["at_risk_rate"] = round(float(df[config.TARGET].mean()), 4)
    return df, report
