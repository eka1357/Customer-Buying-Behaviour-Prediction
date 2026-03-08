"""
src/evaluate.py
---------------
Model evaluation, visualisation, and SHAP explainability.

Functions
---------
- evaluate_model()       : full metric suite on test set
- compare_models()       : side-by-side comparison table
- plot_roc_curves()      : overlaid ROC curves for all models
- plot_precision_recall(): PR curves (better for imbalanced classes)
- plot_confusion_matrix(): annotated heatmap
- plot_feature_importance(): model-native or SHAP importance
- plot_shap_summary()    : SHAP beeswarm + waterfall for individual predictions
- calibration_plot()     : reliability diagram (predicted prob vs actual freq)
- threshold_analysis()   : F1/precision/recall vs decision threshold
"""

import logging
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    RocCurveDisplay, PrecisionRecallDisplay,
    ConfusionMatrixDisplay, calibration_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("shap not installed — SHAP plots will be skipped.")

logger = logging.getLogger(__name__)

PALETTE = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#95a5a6"}
MODEL_COLORS = ["#E50914", "#1a1a2e", "#16213e", "#0f3460", "#533483"]


# ── Core Metrics ──────────────────────────────────────────────────────────────

def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    """
    Compute a comprehensive metric suite.

    Returns
    -------
    dict with: accuracy, precision, recall, f1, roc_auc, avg_precision,
               specificity, balanced_accuracy, and full classification_report.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity     = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "model":            model_name,
        "accuracy":         round(accuracy_score(y_true, y_pred), 4),
        "precision":        round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":           round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":               round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc":          round(roc_auc_score(y_true, y_prob), 4),
        "avg_precision":    round(average_precision_score(y_true, y_prob), 4),
        "specificity":      round(specificity, 4),
        "balanced_accuracy": round((recall_score(y_true, y_pred) + specificity) / 2, 4),
        "report":           classification_report(y_true, y_pred,
                                                   target_names=["Abandoned", "Purchased"]),
    }

    logger.info(
        "%s — Acc: %.3f | F1: %.3f | AUC: %.3f",
        model_name, metrics["accuracy"], metrics["f1"], metrics["roc_auc"],
    )
    return metrics


def compare_models(results: list[dict]) -> pd.DataFrame:
    """
    Build a ranked comparison DataFrame from a list of evaluate_model outputs.

    Parameters
    ----------
    results : list of dicts returned by evaluate_model()

    Returns
    -------
    pd.DataFrame sorted by ROC-AUC descending.
    """
    cols = ["model", "accuracy", "precision", "recall", "f1",
            "roc_auc", "avg_precision", "specificity", "balanced_accuracy"]
    df = pd.DataFrame([{c: r[c] for c in cols} for r in results])
    return df.sort_values("roc_auc", ascending=False).reset_index(drop=True)


# ── ROC Curves ────────────────────────────────────────────────────────────────

def plot_roc_curves(
    models_predictions: dict,   # {model_name: (y_true, y_prob)}
    save_path: str | None = None,
):
    """
    Plot overlaid ROC curves for multiple models.

    Parameters
    ----------
    models_predictions : dict mapping model name → (y_true, y_prob)
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, (name, (y_true, y_prob)) in enumerate(models_predictions.items()):
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        RocCurveDisplay.from_predictions(
            y_true, y_prob, name=name, ax=ax, color=color,
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.50)")
    ax.set_title("ROC Curves — Model Comparison", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── Precision-Recall Curves ───────────────────────────────────────────────────

def plot_precision_recall(
    models_predictions: dict,
    save_path: str | None = None,
):
    """Plot Precision-Recall curves (useful when classes are imbalanced)."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, (name, (y_true, y_prob)) in enumerate(models_predictions.items()):
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        PrecisionRecallDisplay.from_predictions(
            y_true, y_prob, name=name, ax=ax, color=color,
        )

    ax.set_title("Precision-Recall Curves — Model Comparison", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "",
    save_path: str | None = None,
):
    """Annotated confusion matrix heatmap."""
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Abandoned", "Purchased"]).plot(
        ax=ax, colorbar=False, cmap="Blues",
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── Feature Importance ────────────────────────────────────────────────────────

def plot_feature_importance(
    pipeline: Pipeline,
    feature_names: list[str],
    top_n: int = 25,
    save_path: str | None = None,
):
    """
    Plot feature importances from the classifier step of a pipeline.
    Falls back to coefficient magnitudes for linear models.
    """
    clf = pipeline.named_steps.get("classifier") or pipeline[-1]

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        title = "Feature Importances (Gini / Gain)"
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
        title = "Feature Importances (|Coefficient|)"
    else:
        logger.warning("Model has no feature_importances_ or coef_ attribute.")
        return

    # Align lengths
    n = min(len(importances), len(feature_names))
    importances = importances[:n]
    names       = feature_names[:n]

    feat_df = (
        pd.Series(importances, index=names)
        .sort_values(ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#E50914" if i == 0 else "#95a5a6" for i in range(len(feat_df))]
    feat_df.sort_values().plot(kind="barh", ax=ax, color=colors[::-1])
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── SHAP Explainability ───────────────────────────────────────────────────────

def plot_shap_summary(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    save_path: str | None = None,
):
    """
    SHAP beeswarm plot showing global feature impact.
    Requires shap to be installed.
    """
    if not SHAP_AVAILABLE:
        logger.warning("shap not available — skipping SHAP summary plot.")
        return

    # Get the preprocessed feature matrix
    X_transformed = pipeline[:-1].transform(X_test)

    clf = pipeline[-1]
    explainer = shap.TreeExplainer(clf) if hasattr(clf, "feature_importances_") \
                else shap.LinearExplainer(clf, X_transformed)
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]   # positive class for binary

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_transformed,
        max_display=20,
        show=False,
    )
    plt.title("SHAP Feature Impact (Global)", fontsize=14)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def shap_waterfall_single(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    idx: int = 0,
    save_path: str | None = None,
):
    """SHAP waterfall plot for a single prediction (local explanation)."""
    if not SHAP_AVAILABLE:
        return

    X_transformed = pipeline[:-1].transform(X_test)
    clf = pipeline[-1]
    explainer   = shap.TreeExplainer(clf)
    shap_values = explainer(X_transformed)

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(shap_values[idx], max_display=15, show=False)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── Calibration ───────────────────────────────────────────────────────────────

def calibration_plot(
    models_predictions: dict,
    save_path: str | None = None,
):
    """Reliability diagram: predicted probability vs actual positive rate."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for i, (name, (y_true, y_prob)) in enumerate(models_predictions.items()):
        fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
        ax.plot(mean_pred, fraction_pos, marker="o",
                color=MODEL_COLORS[i % len(MODEL_COLORS)], label=name)

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curves", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── Threshold Analysis ────────────────────────────────────────────────────────

def threshold_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "",
    save_path: str | None = None,
) -> float:
    """
    Plot Precision / Recall / F1 against decision threshold.
    Returns the threshold that maximises F1.
    """
    thresholds = np.linspace(0.1, 0.9, 80)
    precisions, recalls, f1s = [], [], []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    best_t = thresholds[np.argmax(f1s)]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, precisions, label="Precision", color="#3498db", linewidth=2)
    ax.plot(thresholds, recalls,    label="Recall",    color="#2ecc71", linewidth=2)
    ax.plot(thresholds, f1s,        label="F1 Score",  color="#e74c3c", linewidth=2)
    ax.axvline(best_t, color="grey", linestyle="--", label=f"Best threshold ({best_t:.2f})")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold Analysis — {model_name}", fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)

    logger.info("Best F1 threshold for %s: %.2f (F1=%.4f)", model_name, best_t, max(f1s))
    return best_t


# ── Sentiment analysis visualisations ────────────────────────────────────────

def plot_sentiment_distribution(df: pd.DataFrame, save_path: str | None = None):
    """Bar chart: sentiment label distribution with purchase rate overlay."""
    if "sentiment_label" not in df.columns or "completed_purchase" not in df.columns:
        return

    counts = df["sentiment_label"].value_counts()
    purchase_rate = df.groupby("sentiment_label")["completed_purchase"].mean() * 100

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    colors = {"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}
    bars = ax1.bar(counts.index, counts.values,
                   color=[colors.get(s, "#333") for s in counts.index],
                   edgecolor="white", alpha=0.85)

    ax2.plot(purchase_rate.index, purchase_rate.values,
             marker="o", color="#1a1a2e", linewidth=2.5, label="Purchase Rate %")

    ax1.set_xlabel("Sentiment Label"); ax1.set_ylabel("Review Count")
    ax2.set_ylabel("Purchase Completion Rate (%)")
    ax1.set_title("Sentiment Distribution vs Purchase Rate", fontsize=14)
    ax2.legend(loc="upper right")
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


def plot_vader_distribution(df: pd.DataFrame, save_path: str | None = None):
    """KDE plot: VADER compound score distribution by purchase outcome."""
    if "vader_compound" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    for label, group in df.groupby("completed_purchase"):
        name  = "Purchased" if label == 1 else "Abandoned"
        color = "#2ecc71" if label == 1 else "#e74c3c"
        group["vader_compound"].plot.kde(ax=ax, label=name, color=color, linewidth=2.5)

    ax.axvline(0.05,  color="grey", linestyle=":", linewidth=1, alpha=0.7)
    ax.axvline(-0.05, color="grey", linestyle=":", linewidth=1, alpha=0.7)
    ax.set_xlabel("VADER Compound Sentiment Score")
    ax.set_ylabel("Density")
    ax.set_title("Sentiment Score Distribution by Purchase Outcome", fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ── Helper ────────────────────────────────────────────────────────────────────

def _save_or_show(fig, save_path):
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Figure saved to '%s'", save_path)
    else:
        plt.show()
    plt.close(fig)
