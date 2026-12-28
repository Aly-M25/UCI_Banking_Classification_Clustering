"""Loading and pre-call feature preparation for the UCI Bank Marketing data."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"
TARGET_COLUMN = "y"

# These describe the current campaign contact or the campaign's eventual total.
# They are excluded for the stated pre-call prediction task unless their values
# can be established as available before the specific call being predicted.
PRECALL_EXCLUDED_COLUMNS = ["duration"]


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the semicolon-separated full dataset."""
    data_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    return pd.read_csv(data_path, sep=";")


def prepare_model_data(
    raw_df: pd.DataFrame | None = None,
    path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Return de-duplicated pre-call features, binary target, and audit counts.

    Exact duplicated records are removed. ``pdays == -1`` is retained in its
    original numeric field and also represented by a clearly named indicator.
    """
    if raw_df is None:
        raw_df = load_raw_data(path)
    df = raw_df.copy()
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    required = {TARGET_COLUMN, "pdays"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    y = df[TARGET_COLUMN].map({"no": 0, "yes": 1})
    if y.isna().any():
        raise ValueError("Target column contains values other than 'no' and 'yes'.")
    y = y.astype("int8").rename(TARGET_COLUMN)

    X = df.drop(columns=[TARGET_COLUMN, *PRECALL_EXCLUDED_COLUMNS], errors="ignore")
    X["previously_contacted"] = (df.loc[X.index, "pdays"] != -1).astype("int8")

    audit = {
        "raw_rows": int(len(raw_df)),
        "exact_duplicates_removed": duplicate_count,
        "rows_after_deduplication": int(len(df)),
    }
    return X, y, audit
