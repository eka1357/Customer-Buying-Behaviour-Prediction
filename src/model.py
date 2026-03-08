"""
src/model.py
------------
Model training, hyperparameter tuning, and persistence.

Models evaluated
----------------
1. Logistic Regression      — interpretable baseline
2. Random Forest            — captures non-linear interactions
3. XGBoost                  — gradient boosting, typically best performance
4. LightGBM                 — faster alternative to XGBoost

All models are trained inside a sklearn Pipeline (preprocessor → classifier)
to guarantee no data leakage between train and test splits.

Tuning strategy
---------------
RandomizedSearchCV with StratifiedKFold (k=5) for speed on large grids.
GridSearchCV available for final fine-tuning of best model.
"""

import os
import logging
import joblib
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    RandomizedSearchCV, GridSearchCV, cross_val_score,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from feature_engineering import (
    engineer_features, build_preprocessor,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES,
)
from data_loader import TARGET

logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
RANDOM_STATE = 42
CV_FOLDS     = 5


# ── Hyper-parameter search spaces ────────────────────────────────────────────

PARAM_GRIDS = {
    "logistic_regression": {
        "classifier__C":           [0.001, 0.01, 0.1, 1, 10, 100],
        "classifier__penalty":     ["l1", "l2"],
        "classifier__solver":      ["liblinear"],
        "classifier__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "classifier__n_estimators":      [100, 200, 300],
        "classifier__max_depth":         [None, 5, 10, 20],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf":  [1, 2, 4],
        "classifier__class_weight":      [None, "balanced"],
    },
    "xgboost": {
        "classifier__n_estimators":  [100, 200, 300],
        "classifier__max_depth":     [3, 5, 7],
        "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "classifier__subsample":     [0.7, 0.8, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 1.0],
        "classifier__scale_pos_weight": [1, 2, 3],
    },
    "lightgbm": {
        "classifier__n_estimators":  [100, 200, 300],
        "classifier__max_depth":     [3, 5, 7, -1],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
        "classifier__num_leaves":    [15, 31, 63],
        "classifier__subsample":     [0.7, 0.8, 1.0],
    },
}

CLASSIFIERS = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "random_forest":       RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "xgboost":             XGBClassifier(
                               eval_metric="logloss",
                               random_state=RANDOM_STATE,
                               verbosity=0,
                           ),
    "lightgbm":            LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1),
}


# ── Train-test split ──────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame,
               test_size: float = 0.20,
               val_size: float  = 0.10) -> tuple:
    """
    Stratified split into train / validation / test sets.

    Returns
    -------
    (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, "customer_id", "review_text",
                          "clean_text", "preprocessed_text",
                          "origin", "destination"], errors="ignore")

    X_tr_val, X_test, y_tr_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_val, y_tr_val,
        test_size=relative_val, stratify=y_tr_val, random_state=RANDOM_STATE,
    )

    logger.info(
        "Split — train: %d | val: %d | test: %d",
        len(y_train), len(y_val), len(y_test),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Build full pipeline ───────────────────────────────────────────────────────

def build_pipeline(model_name: str, use_smote: bool = False) -> Pipeline:
    """
    Wrap preprocessor + optional SMOTE + classifier into a single Pipeline.

    Parameters
    ----------
    model_name : key from CLASSIFIERS dict
    use_smote  : apply SMOTE oversampling in training (use ImbPipeline)

    Returns
    -------
    sklearn Pipeline (or imblearn Pipeline if use_smote=True)
    """
    preprocessor = build_preprocessor()
    classifier   = CLASSIFIERS[model_name]

    if use_smote:
        pipeline = ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote",        SMOTE(random_state=RANDOM_STATE)),
            ("classifier",   classifier),
        ])
    else:
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier",   classifier),
        ])

    return pipeline


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune: bool = False,
    n_iter: int = 20,
    use_smote: bool = True,
) -> Pipeline:
    """
    Train a classification pipeline with optional hyperparameter tuning.

    Parameters
    ----------
    model_name : str — key from CLASSIFIERS
    X_train    : feature DataFrame
    y_train    : binary target series
    tune       : if True, run RandomizedSearchCV
    n_iter     : number of random hyperparameter combinations to try
    use_smote  : apply SMOTE for class imbalance

    Returns
    -------
    Fitted sklearn Pipeline.
    """
    pipeline = build_pipeline(model_name, use_smote=use_smote)

    if tune:
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=PARAM_GRIDS[model_name],
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            verbose=1,
            random_state=RANDOM_STATE,
        )
        search.fit(X_train, y_train)
        logger.info(
            "%s best params: %s | CV AUC: %.4f",
            model_name, search.best_params_, search.best_score_,
        )
        return search.best_estimator_
    else:
        pipeline.fit(X_train, y_train)
        logger.info("%s fitted (no tuning).", model_name)
        return pipeline


# ── Cross-validation ──────────────────────────────────────────────────────────

def cross_validate_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    use_smote: bool = True,
) -> dict:
    """
    5-fold stratified cross-validation on the full training set.

    Returns
    -------
    dict of mean ± std for accuracy, precision, recall, f1, roc_auc.
    """
    pipeline = build_pipeline(model_name, use_smote=use_smote)
    cv       = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results  = {}

    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring=metric, n_jobs=-1)
        results[metric] = {"mean": scores.mean().round(4), "std": scores.std().round(4)}
        logger.info("%s CV %s: %.4f ± %.4f", model_name, metric, scores.mean(), scores.std())

    return results


# ── Model persistence ─────────────────────────────────────────────────────────

def save_model(pipeline: Pipeline, model_name: str) -> str:
    """Serialise fitted pipeline to models/ directory."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f"{model_name}.joblib")
    joblib.dump(pipeline, path)
    logger.info("Model saved to '%s'", path)
    return path


def load_model(model_name: str) -> Pipeline:
    """Load a previously saved pipeline."""
    path = os.path.join(MODELS_DIR, f"{model_name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model found at '{path}'")
    return joblib.load(path)


# ── Prediction ────────────────────────────────────────────────────────────────

def predict(pipeline: Pipeline, X: pd.DataFrame) -> tuple:
    """
    Return binary predictions and purchase probability scores.

    Returns
    -------
    (y_pred: np.ndarray, y_prob: np.ndarray)
    """
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    return y_pred, y_prob
