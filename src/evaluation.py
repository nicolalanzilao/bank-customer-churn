"""Cross-validation setup, threshold selection and model evaluation.

Every model in the project goes through these functions, so they are all
validated, thresholded and scored in exactly the same way.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src import config

CLASS_LABELS = ["Stayed (0)", "Churned (1)"]


def feature_label(name):
    """Readable name of a feature for plots, e.g. ``products_number`` -> ``Number of products``."""
    return config.FEATURE_LABELS.get(name, name.replace("_", " ").capitalize())


def get_cv():
    """Stratified 5-fold cross-validation, shared by all models."""
    return StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def select_threshold(y_true, probs, recall_target=config.RECALL_TARGET):
    """Highest threshold whose recall is at least ``recall_target``.

    Among the thresholds that catch enough churners, this is the one with the
    best precision. It must be applied to out-of-fold probabilities, never to
    test-set probabilities.

    Returns ``(threshold, precision, recall)`` at the chosen threshold.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    # precisions and recalls have one more element than thresholds: drop the last one
    valid = recalls[:-1] >= recall_target
    threshold = thresholds[valid].max()
    idx = np.where(thresholds == threshold)[0][0]
    return threshold, precisions[idx], recalls[idx]


def plot_threshold_tradeoff(y_true, probs, threshold, title, save_as=None):
    """Precision and recall as a function of the decision threshold."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, precisions[:-1], "b--", label="Precision", linewidth=2)
    ax.plot(thresholds, recalls[:-1], "g-", label="Recall", linewidth=2)
    ax.axvline(threshold, color="red", linestyle=":", label=f"Chosen threshold = {threshold:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Metric value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    save_figure(fig, save_as)
    plt.show()


def evaluate_on_test(y_test, probs, threshold):
    """Print and return the test-set metrics of a model.

    Ranking metrics (ROC-AUC, PR-AUC) use the probabilities; the classification
    report uses the 0/1 predictions obtained with ``threshold``.
    """
    y_pred = (probs >= threshold).astype(int)
    metrics = {
        "roc_auc": roc_auc_score(y_test, probs),
        "pr_auc": average_precision_score(y_test, probs),
        "threshold": float(threshold),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
    }
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    metrics.update({"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)})

    print(f"ROC-AUC test: {metrics['roc_auc']:.3f}")
    print(f"PR-AUC test:  {metrics['pr_auc']:.3f}")
    print(f"\nClassification report (threshold {threshold:.2f}):\n")
    print(classification_report(y_test, y_pred, target_names=CLASS_LABELS))
    return metrics


def plot_confusion_matrix(y_true, y_pred, title, save_as=None):
    """Confusion matrix as an annotated heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS, ax=ax)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, save_as)
    plt.show()


def save_figure(fig, name):
    """Save a figure to ``reports/figures`` (no-op if ``name`` is None)."""
    if name is None:
        return
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=150, bbox_inches="tight")


def save_metrics(metrics, name):
    """Save a metrics dictionary as JSON in ``reports/``."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / name, "w") as f:
        json.dump({k: round(float(v), 4) if isinstance(v, float) else v for k, v in metrics.items()}, f, indent=2)


def load_metrics(name):
    """Load a metrics dictionary saved with ``save_metrics``."""
    with open(config.REPORTS_DIR / name) as f:
        return json.load(f)
