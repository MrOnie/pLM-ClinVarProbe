"""Publication-quality visualization utilities for pLM-ClinVarProbe."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]


def plot_roc_prc(
    y_true: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    out_path: Path,
    title_suffix: str = "",
) -> None:
    """Plot side-by-side ROC and Precision-Recall curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    for i, (label, probs) in enumerate(preds_dict.items()):
        color = PALETTE[i % len(PALETTE)]
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        ax1.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", color=color, lw=2)

        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax2.plot(rec, prec, label=f"{label} (AP={ap:.3f})", color=color, lw=2)

    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"ROC Curve {title_suffix}".strip())
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.25)

    baseline = float(np.mean(y_true))
    ax2.axhline(baseline, color="k", linestyle="--", lw=1, alpha=0.5, label=f"Chance ({baseline:.2f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision-Recall Curve {title_suffix}".strip())
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_ablation_bar(results_df: pd.DataFrame, out_path: Path, split_label: str = "Leave-Gene-Out 5-Fold CV") -> None:
    """Plot horizontal bar chart of ROC-AUC and PR-AUC across ablation feature sets."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub = results_df.sort_values("roc_auc", ascending=True).copy()
    labels = sub["experiment"].values
    y_pos = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, max(4.2, 0.45 * len(labels) + 1.5)), sharey=True)
    ax1.barh(y_pos, sub["roc_auc"], color="#1f77b4", alpha=0.88)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlim(max(0.4, float(sub["roc_auc"].min()) - 0.08), 1.0)
    ax1.set_xlabel("ROC-AUC")
    ax1.set_title(f"ROC-AUC ({split_label})")
    ax1.grid(axis="x", alpha=0.25)
    for yp, val in zip(y_pos, sub["roc_auc"]):
        ax1.text(val + 0.005, yp, f"{val:.3f}", va="center", fontsize=8)

    ax2.barh(y_pos, sub["pr_auc"], color="#2ca02c", alpha=0.88)
    ax2.set_xlim(max(0.4, float(sub["pr_auc"].min()) - 0.08), 1.0)
    ax2.set_xlabel("PR-AUC (Average Precision)")
    ax2.set_title(f"PR-AUC ({split_label})")
    ax2.grid(axis="x", alpha=0.25)
    for yp, val in zip(y_pos, sub["pr_auc"]):
        ax2.text(val + 0.005, yp, f"{val:.3f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_few_shot_curve(fs_df: pd.DataFrame, out_path: Path, zero_shot_auc: float | None = None) -> None:
    """Plot few-shot learning curve (mean ± std across repeats)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = fs_df.groupby("k_train").agg(
        roc_mean=("roc_auc", "mean"),
        roc_std=("roc_auc", "std"),
        pr_mean=("pr_auc", "mean"),
        pr_std=("pr_auc", "std"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.errorbar(summary["k_train"], summary["roc_mean"], yerr=summary["roc_std"], marker="o", lw=2, capsize=4, label="Few-shot ROC-AUC", color="#1f77b4")
    ax.errorbar(summary["k_train"], summary["pr_mean"], yerr=summary["pr_std"], marker="s", lw=2, capsize=4, label="Few-shot PR-AUC", color="#2ca02c")
    if zero_shot_auc is not None:
        ax.axhline(zero_shot_auc, color="#d62728", linestyle="--", lw=1.6, label=f"Zero-shot LLR ROC-AUC ({zero_shot_auc:.3f})")

    ax.set_xscale("log")
    ax.set_xlabel("Training Variants (Disjoint Genes, log scale)")
    ax.set_ylabel("Score on Held-Out Genes")
    ax.set_title("Few-Shot Cross-Protein Adaptation Curve")
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_calibration(y_true: np.ndarray, probs_dict: dict[str, np.ndarray], out_path: Path) -> None:
    """Plot reliability diagram for probability calibration assessment."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
    for i, (label, probs) in enumerate(probs_dict.items()):
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", lw=1.8, color=PALETTE[i % len(PALETTE)], label=label)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction Pathogenic")
    ax.set_title("Probability Calibration (Held-Out Genes)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
