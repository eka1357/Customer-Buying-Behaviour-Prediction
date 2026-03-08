"""
src/feature_engineering.py
---------------------------
Transform NLP-enriched data into a model-ready feature matrix.

Feature groups
--------------
A. Structured booking features   — lead days, price, cabin, channel, etc.
B. NLP sentiment features         — VADER / TextBlob scores, sentiment label
C. Text surface features          — word count, uppercase ratio, etc.
D. Aspect mention flags           — which service dimensions were reviewed
E. Interaction features           — engineered cross-features
F. Frequency / loyalty features   — prior bookings, frequent flyer status

Pipeline is implemented as a scikit-learn ColumnTransformer for clean
train/test separation and reproducibility.
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder,
)
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)


# ── Column Definitions ────────────────────────────────────────────────────────

NUMERIC_FEATURES = [
    "booking_lead_days",
    "num_passengers",
    "ticket_price_gbp",
    "flight_duration_hrs",
    "prior_bookings",
    "vader_compound",
    "tb_polarity",
    "tb_subjectivity",
    "word_count",
    "avg_word_len",
    "exclamation_count",
    "unique_word_ratio",
    "vader_pos",
    "vader_neg",
]

CATEGORICAL_FEATURES = [
    "cabin_class",
    "booking_channel",
    "trip_type",
    "route_region",
    "sentiment_label",
]

BINARY_FEATURES = [
    "wants_extra_baggage",
    "wants_seat_upgrade",
    "is_frequent_flyer",
    "mentions_seat_comfort",
    "mentions_cabin_crew",
    "mentions_food_quality",
    "mentions_entertainment",
    "mentions_punctuality",
    "mentions_value",
    "mentions_boarding",
]


# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction and derived features before pipeline encoding.

    New columns
    -----------
    price_per_passenger   : ticket_price_gbp / num_passengers
    lead_bucket           : booking lead bucketed (last-minute / standard / advance / early)
    is_high_value_cabin   : 1 if Business or First
    loyalty_x_sentiment   : frequent flyer × vader_compound interaction
    review_intensity      : word_count × |vader_compound| (strong opinion proxy)
    price_z               : z-score of price within route_region
    """
    df = df.copy()

    # Price per passenger
    df["price_per_passenger"] = (
        df["ticket_price_gbp"] / df["num_passengers"].replace(0, 1)
    ).round(2)

    # Booking lead bucket
    def _bucket_lead(days):
        if   days <= 7:   return "last_minute"
        elif days <= 30:  return "standard"
        elif days <= 90:  return "advance"
        else:             return "early"

    df["lead_bucket"] = df["booking_lead_days"].apply(_bucket_lead)

    # High-value cabin flag
    df["is_high_value_cabin"] = df["cabin_class"].isin(["Business", "First"]).astype(int)

    # Loyalty × sentiment interaction (loyal customers with positive experience more likely to repurchase)
    if "is_frequent_flyer" in df.columns and "vader_compound" in df.columns:
        df["loyalty_x_sentiment"] = (
            df["is_frequent_flyer"].fillna(0).astype(float) * df["vader_compound"].fillna(0)
        ).round(4)

    # Review intensity — verbose AND emotional = strong signal
    if "word_count" in df.columns and "vader_compound" in df.columns:
        df["review_intensity"] = (
            df["word_count"] * df["vader_compound"].abs()
        ).round(4)

    # Price z-score within route region (corrects for route price differences)
    if "route_region" in df.columns:
        df["price_z"] = (
            df.groupby("route_region")["ticket_price_gbp"]
            .transform(lambda x: (x - x.mean()) / x.std().replace(0, 1))
            .round(4)
        )

    logger.info("Interaction features added. Shape: %s", df.shape)
    return df


# ── Build sklearn ColumnTransformer ──────────────────────────────────────────

def build_preprocessor(
    numeric_cols: Optional[list] = None,
    categorical_cols: Optional[list] = None,
    binary_cols: Optional[list] = None,
    scale_method: str = "standard",
) -> ColumnTransformer:
    """
    Build a sklearn ColumnTransformer for the full feature set.

    Parameters
    ----------
    numeric_cols, categorical_cols, binary_cols : column lists (defaults to module constants)
    scale_method : 'standard' (z-score) or 'minmax'

    Returns
    -------
    sklearn ColumnTransformer (unfitted)
    """
    num_cols  = numeric_cols     or NUMERIC_FEATURES
    cat_cols  = categorical_cols or CATEGORICAL_FEATURES
    bin_cols  = binary_cols      or BINARY_FEATURES

    scaler = StandardScaler() if scale_method == "standard" else MinMaxScaler()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  scaler),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num",  numeric_pipe,     num_cols),
            ("cat",  categorical_pipe, cat_cols),
            ("bin",  binary_pipe,      bin_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract all output feature names from a fitted ColumnTransformer."""
    names = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            names.extend(transformer.get_feature_names_out())
        elif hasattr(transformer[-1], "get_feature_names_out"):
            names.extend(transformer[-1].get_feature_names_out())
        else:
            names.extend(cols)
    return names


# ── Feature summary ───────────────────────────────────────────────────────────

def feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive stats for all engineered features."""
    feature_cols = NUMERIC_FEATURES + BINARY_FEATURES
    available    = [c for c in feature_cols if c in df.columns]
    return df[available].describe().T.round(3)
