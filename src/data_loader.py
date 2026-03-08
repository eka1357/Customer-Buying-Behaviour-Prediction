"""
src/data_loader.py
------------------
Load, validate, and merge the reviews and booking datasets.
"""

import os
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
SAMPLE_CSV = os.path.join(DATA_DIR, "sample", "sample_300.csv")
RAW_BOOKING = os.path.join(DATA_DIR, "raw", "airline_booking.csv")

TARGET     = "completed_purchase"

NUMERIC_COLS = [
    "booking_lead_days", "num_passengers", "ticket_price_gbp",
    "flight_duration_hrs", "prior_bookings", "review_word_count",
    "sentiment_score",
]

CATEGORICAL_COLS = [
    "cabin_class", "booking_channel", "trip_type", "route_region",
]

BINARY_COLS = [
    "wants_extra_baggage", "wants_seat_upgrade", "is_frequent_flyer",
]


def load_data(use_sample: bool = True) -> pd.DataFrame:
    """
    Load dataset from disk.

    Parameters
    ----------
    use_sample : bool
        True → 300-row synthetic sample (for testing).
        False → expects data/raw/airline_booking.csv (full dataset).

    Returns
    -------
    pd.DataFrame  with normalised dtypes.
    """
    path = SAMPLE_CSV if use_sample else RAW_BOOKING

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: '{path}'\n"
            "See data/README.md for download instructions."
        )

    df = pd.read_csv(path)
    logger.info("Loaded %d rows × %d columns from '%s'", *df.shape, path)

    df = _validate(df)
    df = _normalise_dtypes(df)
    return df


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check that the target column exists and flag any unexpected nulls."""
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' missing from dataset.")

    null_pct = df.isnull().mean().mul(100).round(2)
    high_null = null_pct[null_pct > 20]
    if not high_null.empty:
        logger.warning("Columns with >20%% nulls:\n%s", high_null.to_string())

    return df


def _normalise_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce columns to expected dtypes."""
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category")

    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int8")

    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").astype("Int8")

    return df


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a column-level quality summary."""
    return pd.DataFrame({
        "dtype":      df.dtypes,
        "null_count": df.isnull().sum(),
        "null_pct":   df.isnull().mean().mul(100).round(2),
        "n_unique":   df.nunique(),
        "sample":     df.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else None),
    })


def class_balance(df: pd.DataFrame) -> pd.Series:
    """Return target class distribution."""
    counts = df[TARGET].value_counts()
    pcts   = df[TARGET].value_counts(normalize=True).mul(100).round(1)
    return pd.DataFrame({"count": counts, "pct": pcts})
