"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Evaluation (CRISP-DM phase: Evaluation).

Metrics are computed on the hold-out test set, with "at risk" as the positive class:
  accuracy   = (TP + TN) / all
  precision  = TP / (TP + FP)   - of the students flagged, how many really failed
  recall     = TP / (TP + FN)   - of the students who failed, how many were flagged
  F1         = harmonic mean of precision and recall
  ROC AUC    = ranking quality of the predicted probabilities
Also: confusion matrices, ROC curves, permutation feature importance,
prediction time per student, and a fairness audit per group.
"""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Classification metrics with at-risk (1) as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }
    if y_prob is not None and len(set(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_prob)
    return out


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Predict the test set, time it and compute the metrics."""
    start = time.perf_counter()
    y_pred = model.pipeline.predict(X_test)
    elapsed = time.perf_counter() - start
    y_prob = model.pipeline.predict_proba(X_test)[:, 1]
    m = compute_metrics(y_test, y_pred, y_prob)
    m.update({
        "model": model.name,
        "cv_f1": model.cv_f1, "cv_f1_std": model.cv_f1_std,
        "fit_seconds": model.fit_seconds,
        "predict_ms_per_student": 1000 * elapsed / len(X_test),
        "best_params": str(model.best_params),
    })
    return m


def fairness_audit(pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Compare metrics between groups (sex, address, school) for the chosen model."""
    y_pred = pd.Series(pipeline.predict(X_test), index=X_test.index)
    rows = []
    for attr in config.AUDIT_GROUPS:
        for value, idx in X_test.groupby(attr).groups.items():
            yt, yp = y_test.loc[idx], y_pred.loc[idx]
            m = compute_metrics(yt, yp)
            rows.append({
                "attribute": attr, "group": value, "n": len(idx),
                "actual_at_risk_rate": yt.mean(), "flagged_rate": yp.mean(),
                "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def plot_confusion_matrix(y_true, y_pred, title: str, path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    labels = [config.NEGATIVE_LABEL, config.POSITIVE_LABEL]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc(models, X_test, y_test, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for m in models:
        if m.name.startswith("Baseline"):
            continue
        prob = m.pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, label=f"{m.name} (AUC {roc_auc_score(y_test, prob):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_model_comparison(metrics: pd.DataFrame, path) -> None:
    """Grouped bars: accuracy, precision, recall, F1 for every model and scenario."""
    cols = ["accuracy", "precision", "recall", "f1"]
    scenarios = list(metrics["scenario"].unique())
    fig, axes = plt.subplots(1, len(scenarios), figsize=(6 * len(scenarios), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sc in zip(axes, scenarios):
        sub = metrics[metrics["scenario"] == sc].set_index("model")[cols]
        x = np.arange(len(sub))
        w = 0.2
        for k, col in enumerate(cols):
            ax.bar(x + (k - 1.5) * w, sub[col], w, label=col.capitalize())
        ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in sub.index], fontsize=8)
        ax.set_title(config.SCENARIOS[sc]["title"], fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score on test set")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def feature_importance(pipeline, X_test, y_test, scenario: str, path, top: int = 12) -> pd.DataFrame:
    """Permutation importance on the test set: how much F1 drops when a column is shuffled."""
    cols = config.features_for(scenario)
    result = permutation_importance(pipeline, X_test[cols], y_test, scoring="f1",
                                    n_repeats=20, random_state=config.RANDOM_STATE, n_jobs=-1)
    imp = (pd.DataFrame({"feature": cols, "importance": result.importances_mean,
                         "std": result.importances_std})
           .sort_values("importance", ascending=False).reset_index(drop=True))
    show = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.barh(show["feature"], show["importance"], xerr=show["std"], color="#4C78A8")
    ax.set_xlabel("Drop in F1 when shuffled")
    ax.set_title(f"Most important features - {config.SCENARIOS[scenario]['title']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return imp
