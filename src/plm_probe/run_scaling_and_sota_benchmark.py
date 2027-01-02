"""Matched ESM-2 scaling law (35M -> 150M -> 650M) and AlphaMissense benchmark on the discovery cohort.

Evaluates all models on the same 1,843 UniProt-verified ClinVar GRCh38 missense variants
(and matched coordinate intersection with AlphaMissense) under Leave-Gene-Out 5-fold CV,
shortcut-free feature ablation, paired bootstrap confidence intervals, and hard-subset stratification.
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

from plm_probe.modeling import (
    bootstrap_ci,
    compute_metrics,
    make_gene_family_groups,
    run_grouped_cv,
)
from plm_probe.run_shortcut_free_audit import paired_bootstrap_auc_diff

plt.rcParams.update({"font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})

MODELS = [
    ("ESM-2 35M", 35, 1.45, "data/embeddings/esm2_35m_full_embeddings.npz"),
    ("ESM-2 150M", 150, 3.80, "data/embeddings/esm2_150m_full_embeddings.npz"),
    ("ESM-2 650M", 650, 9.25, "data/embeddings/esm2_650m_embeddings.npz"),
]


def _scalars_from_npz(emb: dict[str, np.ndarray], mut_only: bool = False) -> np.ndarray:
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
    col_meta = json.loads((root / "data/processed/feature_columns.json").read_text(encoding="utf-8"))
    phys_all = col_meta["phys_cols"]
    cons_cols = col_meta["cons_cols"]
    phys_clean = [c for c in phys_all if c not in {"log_seq_len", "rel_prot_pos"}]

    X_phys_clean = df[phys_clean].to_numpy(dtype=np.float32)
    X_phys_all = df[phys_all].to_numpy(dtype=np.float32)
    X_cons = df[cons_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=int)
    genes = df["GeneSymbol"].to_numpy()
    fam_groups = make_gene_family_groups(df["GeneSymbol"]).to_numpy()
    seed = 42

    # 1. Matched ESM-2 Scaling Law (35M -> 150M -> 650M)
    scaling_rows = []
    oof_store: dict[str, np.ndarray] = {}

    # Non-pLM baselines
    oof_pc_clean, _ = run_grouped_cv(np.hstack([X_phys_clean, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
    oof_store["Phys_clean+Cons"] = oof_pc_clean

    for label, params_m, colab_min, rel_path in MODELS:
        emb = dict(np.load(root / rel_path, allow_pickle=True))
        assert np.array_equal(emb["variant_id"], df["variant_id"].values), f"Alignment mismatch in {rel_path}"

        zs_masked = -emb["llr_masked"].astype(np.float32)
        zs_wt = -emb["llr_wt"].astype(np.float32)
        sc_all = _scalars_from_npz(emb, mut_only=False)
        sc_mut = _scalars_from_npz(emb, mut_only=True)
        h_wt = emb["h_wt"].astype(np.float32)

        oof_sc_only, _ = run_grouped_cv(sc_all, y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
        oof_mut_clean, _ = run_grouped_cv(np.hstack([sc_mut, X_phys_clean, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
        oof_all_clean, _ = run_grouped_cv(np.hstack([sc_all, X_phys_clean, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
        oof_all_full, _ = run_grouped_cv(np.hstack([sc_all, X_phys_all, X_cons]), y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
        oof_hwt, _ = run_grouped_cv(h_wt, y, genes, model_kind="logistic_l2", n_splits=5, use_pca=True, pca_components=64, seed=seed)
        oof_mut_fam, _ = run_grouped_cv(np.hstack([sc_mut, X_phys_clean, X_cons]), y, fam_groups, model_kind="logistic_l2", n_splits=5, seed=seed)

        oof_store[f"{label}_ZS_Masked"] = zs_masked
        oof_store[f"{label}_MutClean"] = oof_mut_clean
        oof_store[f"{label}_AllClean"] = oof_all_clean
        oof_store[f"{label}_AllFull"] = oof_all_full
        oof_store[f"{label}_hWT"] = oof_hwt

        scaling_rows.append({
            "model": label,
            "params_M": params_m,
            "hidden_dim": int(h_wt.shape[1]),
            "colab_t4_min": colab_min,
            "zs_masked_auc": float(roc_auc_score(y, zs_masked)),
            "zs_wt_auc": float(roc_auc_score(y, zs_wt)),
            "scalars_only_lgo_auc": float(roc_auc_score(y, oof_sc_only)),
            "h_wt_shortcut_lgo_auc": float(roc_auc_score(y, oof_hwt)),
            "mut_clean_lgo_auc": float(roc_auc_score(y, oof_mut_clean)),
            "mut_clean_fam_auc": float(roc_auc_score(y, oof_mut_fam)),
            "all_clean_lgo_auc": float(roc_auc_score(y, oof_all_clean)),
            "all_full_lgo_auc": float(roc_auc_score(y, oof_all_full)),
            "mut_clean_mcc": compute_metrics(y, oof_mut_clean)["mcc"],
            "mut_clean_brier": compute_metrics(y, oof_mut_clean)["brier"],
            "mut_clean_ece": compute_metrics(y, oof_mut_clean)["ece"],
        })

    scale_df = pd.DataFrame(scaling_rows)
    scale_df.to_csv(met_dir / "esm2_scaling_law_matched_1843.csv", index=False)
    print("\n=== Matched ESM-2 Scaling Law (35M -> 150M -> 650M, n=1,843) ===")
    print(scale_df.to_string(index=False))

    # Figure 1: ESM-2 Scaling Law (PNG + PDF)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))
    x_p = scale_df["params_M"].values
    ax1.plot(x_p, scale_df["zs_masked_auc"], marker="o", lw=2.2, label="Zero-Shot Masked-Marginal LLR", color="#ff7f0e")
    ax1.plot(x_p, scale_df["h_wt_shortcut_lgo_auc"], marker="^", lw=2.0, linestyle="--", label="WT-only h_wt (shortcut)", color="#d62728")
    ax1.plot(x_p, scale_df["mut_clean_lgo_auc"], marker="s", lw=2.2, label="pLM_mut + Phys_clean + Cons", color="#1f77b4")
    ax1.plot(x_p, scale_df["all_full_lgo_auc"], marker="D", lw=2.0, label="pLM_all + Phys_all + Cons (incl. len)", color="#2ca02c")
    ax1.axhline(float(roc_auc_score(y, oof_pc_clean)), color="#7f7f7f", linestyle=":", lw=1.6, label=f"No-pLM Phys_clean+Cons ({roc_auc_score(y, oof_pc_clean):.3f})")
    ax1.set_xscale("log")
    ax1.set_xticks(x_p)
    ax1.set_xticklabels(["35M", "150M", "650M"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.minorticks_off()
    ax1.set_xlabel("ESM-2 Parameter Count (log scale)")
    ax1.set_ylabel("ROC-AUC (n = 1,843 verified variants)")
    ax1.set_title("ESM-2 Scaling Law: Signal vs. Shortcuts")
    ax1.set_ylim(0.70, 0.99)
    ax1.legend(loc="lower right", fontsize=7.8)
    ax1.grid(alpha=0.25)

    ax2.plot(scale_df["colab_t4_min"], scale_df["zs_masked_auc"], marker="o", lw=2.2, label="Zero-Shot LLR", color="#ff7f0e")
    ax2.plot(scale_df["colab_t4_min"], scale_df["mut_clean_lgo_auc"], marker="s", lw=2.2, label="pLM_mut + Phys_clean + Cons", color="#1f77b4")
    for r in scale_df.itertuples():
        xoff = 12 if r.params_M == 35 else (-8 if r.params_M == 650 else 0)
        ax2.annotate(f"{r.model}\n({r.mut_clean_lgo_auc:.3f})", (r.colab_t4_min, r.mut_clean_lgo_auc), textcoords="offset points", xytext=(xoff, 9), ha="center", fontsize=8)
    ax2.set_xlim(0.8, 10.2)
    ax2.set_xlabel("Google Colab T4 GPU Extraction Time (minutes)")
    ax2.set_ylabel("Leave-Gene-Out ROC-AUC")
    ax2.set_title("Accuracy vs. Compute Cost Pareto Frontier")
    ax2.set_ylim(0.70, 0.99)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.savefig(fig_dir / "esm2_scaling_law_35m_150m_650m.png")
    fig.savefig(fig_dir / "esm2_scaling_law_35m_150m_650m.pdf")
    plt.close(fig)

    # 2. AlphaMissense SOTA Benchmark (if matched file exists)
    am_path = root / "data/external/alphamissense_matched_1843.parquet"
    if not am_path.exists():
        print(f"[SOTA] {am_path} not found yet — skipping AlphaMissense comparison.")
        return

    am_df = pd.read_parquet(am_path)
    mask = am_df["am_score"].notna().to_numpy()
    n_am = int(mask.sum())
    print(f"\n=== AlphaMissense SOTA Comparison (matched n = {n_am}/{len(df)}, {100*n_am/len(df):.1f}%) ===")
    ym = y[mask]
    am_scores = am_df["am_score"].to_numpy(dtype=np.float32)[mask]

    compare_preds = {
        "AlphaMissense (DeepMind, Science 2023)": am_scores,
        "ESM-2 650M + Phys_all + Cons (LGO)": oof_store["ESM-2 650M_AllFull"][mask],
        "ESM-2 650M (mut-only) + Phys_clean + Cons": oof_store["ESM-2 650M_MutClean"][mask],
        "ESM-2 650M Zero-Shot Masked LLR": oof_store["ESM-2 650M_ZS_Masked"][mask],
        "ESM-2 150M (mut-only) + Phys_clean + Cons": oof_store["ESM-2 150M_MutClean"][mask],
        "ESM-2 35M (mut-only) + Phys_clean + Cons": oof_store["ESM-2 35M_MutClean"][mask],
        "Phys_clean + Cons (No pLM)": oof_store["Phys_clean+Cons"][mask],
    }

    sota_rows = []
    for name, sc in compare_preds.items():
        auc = float(roc_auc_score(ym, sc))
        ap = float(average_precision_score(ym, sc))
        ci_lo, ci_hi = bootstrap_ci(ym, sc, roc_auc_score, n_resamples=1000, seed=seed)
        row = {"method": name, "n": n_am, "roc_auc": auc, "ci_lo": ci_lo, "ci_hi": ci_hi, "pr_auc": ap}
        if name != "AlphaMissense (DeepMind, Science 2023)":
            # For unbounded LLR, skip thresholded MCC
            if "Zero-Shot" not in name:
                cm = compute_metrics(ym, sc)
                row.update({"mcc": cm["mcc"], "brier": cm["brier"], "ece": cm["ece"]})
            pb = paired_bootstrap_auc_diff(ym, sc, am_scores, n_resamples=2000, seed=seed)
            row.update({"delta_vs_AM": pb["delta_auc"], "p_vs_AM": pb["p_value"]})
        else:
            cm = compute_metrics(ym, sc, threshold=0.564)  # official AM pathogenic threshold
            row.update({"mcc": cm["mcc"], "brier": cm["brier"], "ece": cm["ece"], "delta_vs_AM": 0.0, "p_vs_AM": 1.0})
        sota_rows.append(row)

    sota_df = pd.DataFrame(sota_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    sota_df.to_csv(met_dir / "sota_alphamissense_benchmark.csv", index=False)
    print(sota_df[["method", "roc_auc", "ci_lo", "ci_hi", "pr_auc", "mcc", "delta_vs_AM", "p_vs_AM"]].to_string(index=False))

    # Hard-subset comparison vs AlphaMissense
    gstats = df.groupby("GeneSymbol").agg(n_pos=("label", "sum"), n_neg=("label", lambda s: int((s == 0).sum())))
    mixed_genes = set(gstats[(gstats["n_pos"] >= 1) & (gstats["n_neg"] >= 1)].index)
    subsets = {
        "All matched": mask,
        "Non-conserved (phyloP < 2)": mask & (df["phyloP100way"] < 2.0).to_numpy(),
        "Conserved (phyloP >= 2)": mask & (df["phyloP100way"] >= 2.0).to_numpy(),
        "Long proteins (>1022 aa)": mask & (df["seq_len"] > 1022).to_numpy(),
        "Standard (<=1022 aa)": mask & (df["seq_len"] <= 1022).to_numpy(),
        "Mixed genes (both P & B)": mask & df["GeneSymbol"].isin(mixed_genes).to_numpy(),
    }
    sub_rows = []
    for sname, sm in subsets.items():
        if sm.sum() < 20 or len(np.unique(y[sm])) < 2:
            continue
        sub_rows.append({
            "subset": sname,
            "n": int(sm.sum()),
            "AlphaMissense": float(roc_auc_score(y[sm], am_df["am_score"].to_numpy()[sm])),
            "ESM2_650M_AllFull": float(roc_auc_score(y[sm], oof_store["ESM-2 650M_AllFull"][sm])),
            "ESM2_650M_MutClean": float(roc_auc_score(y[sm], oof_store["ESM-2 650M_MutClean"][sm])),
            "ESM2_650M_ZS_LLR": float(roc_auc_score(y[sm], oof_store["ESM-2 650M_ZS_Masked"][sm])),
            "Phys_clean+Cons": float(roc_auc_score(y[sm], oof_store["Phys_clean+Cons"][sm])),
        })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(met_dir / "sota_alphamissense_hard_subsets.csv", index=False)
    print("\n=== Hard Subsets vs. AlphaMissense ===")
    print(sub_df.to_string(index=False))

    # Figure 2: ROC & PRC overlay vs AlphaMissense
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))
    plot_order = [
        ("AlphaMissense (DeepMind)", am_scores, "#111111", "--"),
        ("ESM-2 650M + Phys_all + Cons", oof_store["ESM-2 650M_AllFull"][mask], "#2ca02c", "-"),
        ("ESM-2 650M (mut) + Phys_clean + Cons", oof_store["ESM-2 650M_MutClean"][mask], "#1f77b4", "-"),
        ("ESM-2 650M Zero-Shot LLR", oof_store["ESM-2 650M_ZS_Masked"][mask], "#ff7f0e", "-"),
        ("ESM-2 150M (mut) + Phys_clean + Cons", oof_store["ESM-2 150M_MutClean"][mask], "#9467bd", "-."),
        ("Phys_clean + Cons (No pLM)", oof_store["Phys_clean+Cons"][mask], "#7f7f7f", ":"),
    ]
    for lbl, sc, col, ls in plot_order:
        fpr, tpr, _ = roc_curve(ym, sc)
        auc = roc_auc_score(ym, sc)
        ax1.plot(fpr, tpr, label=f"{lbl} ({auc:.3f})", color=col, ls=ls, lw=2.0)
        prec, rec, _ = precision_recall_curve(ym, sc)
        ap = average_precision_score(ym, sc)
        ax2.plot(rec, prec, label=f"{lbl} ({ap:.3f})", color=col, ls=ls, lw=2.0)
    ax1.plot([0, 1], [0, 1], "k:", lw=0.8, alpha=0.5)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"ROC vs. AlphaMissense (n = {n_am} matched variants)")
    ax1.legend(loc="lower right", fontsize=7.6)
    ax1.grid(alpha=0.25)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"PR Curve vs. AlphaMissense (n = {n_am} matched variants)")
    ax2.legend(loc="lower left", fontsize=7.6)
    ax2.grid(alpha=0.25)
    fig.savefig(fig_dir / "sota_benchmark_vs_alphamissense.png")
    fig.savefig(fig_dir / "sota_benchmark_vs_alphamissense.pdf")
    plt.close(fig)

    # Figure 3: Hard subsets grouped bar vs AlphaMissense
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(sub_df))
    w = 0.2
    bars = [
        ("AlphaMissense", "#111111"),
        ("ESM2_650M_MutClean", "#1f77b4"),
        ("ESM2_650M_ZS_LLR", "#ff7f0e"),
        ("Phys_clean+Cons", "#7f7f7f"),
    ]
    for i, (col, col_c) in enumerate(bars):
        ax.bar(x + (i - 1.5) * w, sub_df[col], width=w, label=col, color=col_c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.subset}\n(n={r.n})" for r in sub_df.itertuples()], rotation=16, ha="right", fontsize=8.5)
    ax.set_ylim(0.70, 1.0)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Hard-Subset Stratification: Lightweight Frozen ESM-2 Probes vs. AlphaMissense")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(fig_dir / "sota_hard_subsets_vs_alphamissense.png")
    fig.savefig(fig_dir / "sota_hard_subsets_vs_alphamissense.pdf")
    plt.close(fig)
    print(f"\n[SOTA] Saved all CSVs to {met_dir} and PNG/PDF figures to {fig_dir}")


if __name__ == "__main__":
    main()
