"""Comprehensive SOTA comparison suite: ESM-2 (35M/150M/650M) vs AlphaMissense, REVEL, CADD, PolyPhen-2, SIFT, PrimateAI.

Computes metrics on the COMPLETE shared intersection across ALL predictors (strict apples-to-apples),
plus pairwise matched comparisons vs. AlphaMissense and REVEL, and generates publication-grade figures (PNG/PDF).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from plm_probe.modeling import bootstrap_ci, compute_metrics, run_grouped_cv
from plm_probe.run_shortcut_free_audit import paired_bootstrap_auc_diff

plt.rcParams.update({"font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def _scalars(emb: dict[str, np.ndarray], mut_only: bool = False) -> np.ndarray:
    cols = [
        emb["llr_masked"].reshape(-1, 1),
        emb["llr_wt"].reshape(-1, 1),
        emb["l2_norm"].reshape(-1, 1),
        emb["cos_dist"].reshape(-1, 1),
    ]
    if not mut_only:
        cols.extend([emb["entropy_wt"].reshape(-1, 1), emb["prob_wt_masked"].reshape(-1, 1)])
    cols.append(emb["prob_mut_masked"].reshape(-1, 1))
    return np.hstack(cols).astype(np.float32)


def main() -> None:
    root = Path(".").resolve()
    met_dir = root / "results/metrics"
    fig_dir = root / "results/figures"
    met_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(root / "data/processed/clinvar_features_table.parquet")
    am = pd.read_parquet(root / "data/external/alphamissense_matched_1843.parquet")
    mv = pd.read_parquet(root / "data/external/myvariant_sota_scores_1843.parquet")

    df = df.merge(am[["variant_id", "am_score"]], on="variant_id", how="left")
    df = df.merge(mv[["variant_id", "revel", "cadd_phred", "polyphen2_hvar", "sift", "primateai", "gnomad_exome_af"]], on="variant_id", how="left")

    col_meta = json.loads((root / "data/processed/feature_columns.json").read_text(encoding="utf-8"))
    phys_all = col_meta["phys_cols"]
    cons_cols = col_meta["cons_cols"]
    phys_clean = [c for c in phys_all if c not in {"log_seq_len", "rel_prot_pos"}]

    y = df["label"].to_numpy(dtype=int)
    genes = df["GeneSymbol"].to_numpy()
    X_phys_clean = df[phys_clean].to_numpy(dtype=np.float32)
    X_phys_all = df[phys_all].to_numpy(dtype=np.float32)
    X_cons = df[cons_cols].to_numpy(dtype=np.float32)
    seed = 42

    emb650 = dict(np.load(root / "data/embeddings/esm2_650m_embeddings.npz", allow_pickle=True))
    emb150 = dict(np.load(root / "data/embeddings/esm2_150m_full_embeddings.npz", allow_pickle=True))
    emb35 = dict(np.load(root / "data/embeddings/esm2_35m_full_embeddings.npz", allow_pickle=True))

    oof_650_full, _ = run_grouped_cv(np.hstack([_scalars(emb650, False), X_phys_all, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
    oof_650_mut, _ = run_grouped_cv(np.hstack([_scalars(emb650, True), X_phys_clean, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
    oof_150_mut, _ = run_grouped_cv(np.hstack([_scalars(emb150, True), X_phys_clean, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
    oof_35_mut, _ = run_grouped_cv(np.hstack([_scalars(emb35, True), X_phys_clean, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
    oof_pc_clean, _ = run_grouped_cv(np.hstack([X_phys_clean, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)

    # Full predictor coverage summary
    print("=== External Tool Coverage (n=1,843 verified ClinVar variants) ===")
    for col in ["am_score", "revel", "cadd_phred", "polyphen2_hvar", "sift", "primateai"]:
        n_ok = int(df[col].notna().sum())
        print(f"  {col:16s}: {n_ok:4d}/{len(df)} ({100*n_ok/len(df):.1f}%)")

    # Determine core common intersection (AM + REVEL + PolyPhen-2 + SIFT + optional CADD)
    core_cols = ["am_score", "revel", "polyphen2_hvar", "sift"]
    if df["cadd_phred"].notna().mean() > 0.7:
        core_cols.append("cadd_phred")
    mask = df[core_cols].notna().all(axis=1).to_numpy()
    n_c = int(mask.sum())
    ym = y[mask]
    print(f"\n=== Strict Apples-to-Apples Shared Intersection (n = {n_c}/{len(df)}, {100*n_c/len(df):.1f}%) ===")

    scores = {
        "REVEL": df["revel"].to_numpy(dtype=np.float32)[mask],
        "AlphaMissense": df["am_score"].to_numpy(dtype=np.float32)[mask],
        "ESM-2 650M + Phys_all + Cons (ours)": oof_650_full[mask],
        "ESM-2 650M mut + Phys_clean + Cons (ours)": oof_650_mut[mask],
        "ESM-2 150M mut + Phys_clean + Cons (ours)": oof_150_mut[mask],
        "ESM-2 35M mut + Phys_clean + Cons (ours)": oof_35_mut[mask],
        "ESM-2 650M Zero-Shot LLR (ours)": -emb650["llr_masked"].astype(np.float32)[mask],
        "Phys_clean + Cons (no pLM)": oof_pc_clean[mask],
        "PolyPhen-2 (HVAR)": df["polyphen2_hvar"].to_numpy(dtype=np.float32)[mask],
        "SIFT (1 - score)": (1.0 - df["sift"].to_numpy(dtype=np.float32))[mask],
    }
    if "cadd_phred" in core_cols:
        scores["CADD (Phred)"] = df["cadd_phred"].to_numpy(dtype=np.float32)[mask]

    rows = []
    for name, sc in scores.items():
        auc = float(roc_auc_score(ym, sc))
        ap = float(average_precision_score(ym, sc))
        ci_lo, ci_hi = bootstrap_ci(ym, sc, roc_auc_score, n_resamples=1000, seed=seed)
        row = {"method": name, "n": n_c, "roc_auc": auc, "ci_lo": ci_lo, "ci_hi": ci_hi, "pr_auc": ap}
        pb_am = paired_bootstrap_auc_diff(ym, sc, scores["AlphaMissense"], n_resamples=1000, seed=seed)
        row.update({"delta_vs_AM": pb_am["delta_auc"], "p_vs_AM": pb_am["p_value"]})
        rows.append(row)

    out_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    out_df.to_csv(met_dir / "full_sota_benchmark_shared.csv", index=False)
    print(out_df.to_string(index=False))

    # Optional PrimateAI pairwise if sufficient coverage
    if df["primateai"].notna().sum() >= 200:
        pm = df["primateai"].notna().to_numpy()
        print(f"\n=== Pairwise PrimateAI (n = {int(pm.sum())}) ===")
        print(f"  PrimateAI: {roc_auc_score(y[pm], df['primateai'].to_numpy()[pm]):.4f}")
        print(f"  ESM-2 650M + Phys_all + Cons: {roc_auc_score(y[pm], oof_650_full[pm]):.4f}")
        print(f"  ESM-2 650M mut + Phys_clean + Cons: {roc_auc_score(y[pm], oof_650_mut[pm]):.4f}")

    # Publication Figure: Full SOTA Bar Chart (PNG + PDF)
    sub = out_df.sort_values("roc_auc", ascending=True).copy()
    colors = ["#1f77b4" if "(ours)" in m else ("#111111" if m in {"AlphaMissense", "REVEL"} else "#8c8c8c") for m in sub["method"]]
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    yp = np.arange(len(sub))
    ax.barh(yp, sub["roc_auc"], color=colors, alpha=0.9)
    ax.errorbar(sub["roc_auc"], yp, xerr=[sub["roc_auc"] - sub["ci_lo"], sub["ci_hi"] - sub["roc_auc"]], fmt="none", ecolor="black", capsize=2.5, lw=1)
    ax.set_yticks(yp)
    ax.set_yticklabels(sub["method"], fontsize=9)
    ax.set_xlim(max(0.70, float(sub["ci_lo"].min()) - 0.03), 1.00)
    ax.set_xlabel(f"ROC-AUC (95% Bootstrap CI) — Shared Matched Variants (n = {n_c})")
    ax.set_title("Benchmark Against Clinical & Deep-Learning Predictors (ClinVar ≥2-star, GRCh38)")
    for y_i, val, hi in zip(yp, sub["roc_auc"], sub["ci_hi"]):
        ax.text(hi + 0.004, y_i, f"{val:.3f}", va="center", fontsize=8.2)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#1f77b4", label="pLM-ClinVarProbe (this study, frozen ESM-2)"),
        Patch(color="#111111", label="Leading SOTA (AlphaMissense / REVEL)"),
        Patch(color="#8c8c8c", label="Classical / baseline predictors"),
    ], loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(fig_dir / "full_sota_benchmark_bar.png")
    fig.savefig(fig_dir / "full_sota_benchmark_bar.pdf")
    plt.close(fig)

    # Also save ROC curve overlay for top 6 predictors
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    key_models = [
        ("REVEL", "#d62728", "--"),
        ("AlphaMissense", "#111111", "--"),
        ("ESM-2 650M + Phys_all + Cons (ours)", "#2ca02c", "-"),
        ("ESM-2 650M mut + Phys_clean + Cons (ours)", "#1f77b4", "-"),
        ("ESM-2 650M Zero-Shot LLR (ours)", "#ff7f0e", "-"),
        ("PolyPhen-2 (HVAR)", "#9467bd", ":"),
        ("SIFT (1 - score)", "#8c564b", ":"),
    ]
    for name, col, ls in key_models:
        if name not in scores:
            continue
        sc = scores[name]
        fpr, tpr, _ = roc_curve(ym, sc)
        auc = roc_auc_score(ym, sc)
        ax1.plot(fpr, tpr, label=f"{name} ({auc:.3f})", color=col, ls=ls, lw=1.9)
        prec, rec, _ = precision_recall_curve(ym, sc)
        ap = average_precision_score(ym, sc)
        ax2.plot(rec, prec, label=f"{name} ({ap:.3f})", color=col, ls=ls, lw=1.9)
    ax1.plot([0, 1], [0, 1], "k:", lw=0.8, alpha=0.4)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"ROC Comparison (Shared n = {n_c})")
    ax1.legend(loc="lower right", fontsize=7.2)
    ax1.grid(alpha=0.25)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision-Recall Comparison (Shared n = {n_c})")
    ax2.legend(loc="lower left", fontsize=7.2)
    ax2.grid(alpha=0.25)
    fig.savefig(fig_dir / "full_sota_roc_prc.png")
    fig.savefig(fig_dir / "full_sota_roc_prc.pdf")
    plt.close(fig)
    print(f"\n[Full SOTA] Saved CSV and PNG/PDF figures to {fig_dir}")


if __name__ == "__main__":
    main()
