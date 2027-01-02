"""Shortcut-free ablation, paired bootstrap significance tests, and hard-subset stratification.

Quantifies the mutation-centric predictive lift of frozen ESM-2 650M representations after
removing protein-length and positional ascertainment proxies (log_seq_len, rel_prot_pos)
and wild-type context embeddings (h_wt).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from plm_probe.modeling import (
    bootstrap_ci,
    compute_metrics,
    make_gene_family_groups,
    run_grouped_cv,
)

plt.rcParams.update({"font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test for ΔAUC = AUC(A) - AUC(B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs = float(roc_auc_score(y_true, prob_a) - roc_auc_score(y_true, prob_b))
    diffs = np.empty(n_resamples, dtype=np.float64)
    valid = 0
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs[valid] = roc_auc_score(yt, prob_a[idx]) - roc_auc_score(yt, prob_b[idx])
        valid += 1
    diffs = diffs[:valid]
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided p-value centered at 0
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "delta_auc": obs,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_value": max(p_two, 1.0 / max(valid, 1)),
        "auc_a": float(roc_auc_score(y_true, prob_a)),
        "auc_b": float(roc_auc_score(y_true, prob_b)),
    }


def main() -> None:
    root = Path(".").resolve()
    proc_dir = root / "data/processed"
    emb_path = root / "data/embeddings/esm2_650m_embeddings.npz"
    met_dir = root / "results/metrics"
    fig_dir = root / "results/figures"
    met_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "clinvar_features_table.parquet")
    col_meta = json.loads((proc_dir / "feature_columns.json").read_text(encoding="utf-8"))
    phys_all = col_meta["phys_cols"]
    cons_cols = col_meta["cons_cols"]
    shortcut_cols = {"log_seq_len", "rel_prot_pos"}
    phys_clean = [c for c in phys_all if c not in shortcut_cols]

    emb = dict(np.load(emb_path, allow_pickle=True))
    assert np.array_equal(emb["variant_id"], df["variant_id"].values), "Variant ID alignment mismatch."

    y = df["label"].to_numpy(dtype=int)
    genes = df["GeneSymbol"].to_numpy()
    fam_groups = make_gene_family_groups(df["GeneSymbol"]).to_numpy()
    seed = 42

    # Mutation-centric pLM scalars (excluding wild-type site priors entropy_wt and prob_wt_masked)
    llr_masked = emb["llr_masked"].reshape(-1, 1).astype(np.float32)
    llr_wt = emb["llr_wt"].reshape(-1, 1).astype(np.float32)
    l2_norm = emb["l2_norm"].reshape(-1, 1).astype(np.float32)
    cos_dist = emb["cos_dist"].reshape(-1, 1).astype(np.float32)
    entropy_wt = emb["entropy_wt"].reshape(-1, 1).astype(np.float32)
    prob_wt = emb["prob_wt_masked"].reshape(-1, 1).astype(np.float32)
    prob_mut = emb["prob_mut_masked"].reshape(-1, 1).astype(np.float32)

    plm_all_scalars = np.hstack([llr_masked, llr_wt, l2_norm, cos_dist, entropy_wt, prob_wt, prob_mut])
    plm_mut_only = np.hstack([llr_masked, llr_wt, l2_norm, cos_dist, prob_mut])

    X_phys_all = df[phys_all].to_numpy(dtype=np.float32)
    X_phys_clean = df[phys_clean].to_numpy(dtype=np.float32)
    X_cons = df[cons_cols].to_numpy(dtype=np.float32)
    X_h_wt = emb["h_wt"].astype(np.float32)

    experiments = {
        "Phys_clean_only": (X_phys_clean, False),
        "Phys_with_length_pos": (X_phys_all, False),
        "Cons_only": (X_cons, False),
        "Phys_clean+Cons": (np.hstack([X_phys_clean, X_cons]), False),
        "Phys_all+Cons": (np.hstack([X_phys_all, X_cons]), False),
        "pLM_LLR_masked_only": (llr_masked, False),
        "pLM_mut_scalars_only": (plm_mut_only, False),
        "pLM_all_scalars_only": (plm_all_scalars, False),
        "pLM_mut+Phys_clean+Cons": (np.hstack([plm_mut_only, X_phys_clean, X_cons]), False),
        "pLM_all+Phys_clean+Cons": (np.hstack([plm_all_scalars, X_phys_clean, X_cons]), False),
        "pLM_all+Phys_all+Cons": (np.hstack([plm_all_scalars, X_phys_all, X_cons]), False),
        "pLM_h_wt_only (shortcut)": (X_h_wt, True),
    }

    rows = []
    oof_lgo: dict[str, np.ndarray] = {}
    for name, (X, use_pca) in experiments.items():
        oof, _ = run_grouped_cv(X, y, genes, model_kind="logistic_l2", n_splits=5, use_pca=use_pca, pca_components=64, seed=seed)
        m = compute_metrics(y, oof)
        ci_lo, ci_hi = bootstrap_ci(y, oof, roc_auc_score, n_resamples=1000, seed=seed)
        oof_f, _ = run_grouped_cv(X, y, fam_groups, model_kind="logistic_l2", n_splits=5, use_pca=use_pca, pca_components=64, seed=seed)
        mf = compute_metrics(y, oof_f)
        rows.append({
            "experiment": name,
            "lgo_roc_auc": m["roc_auc"],
            "lgo_ci_lo": ci_lo,
            "lgo_ci_hi": ci_hi,
            "lgo_pr_auc": m["pr_auc"],
            "lgo_mcc": m["mcc"],
            "lgo_brier": m["brier"],
            "lgo_ece": m["ece"],
            "fam_roc_auc": mf["roc_auc"],
            "n_features": int(X.shape[1]),
        })
        oof_lgo[name] = oof

    res_df = pd.DataFrame(rows).sort_values("lgo_roc_auc", ascending=False).reset_index(drop=True)
    res_df.to_csv(met_dir / "esm2_650m_shortcut_free_audit.csv", index=False)
    print("\n=== Shortcut-Free Leave-Gene-Out & Family CV (ESM-2 650M, n=1,843) ===")
    print(res_df[["experiment", "lgo_roc_auc", "lgo_pr_auc", "lgo_mcc", "lgo_brier", "lgo_ece", "fam_roc_auc"]].to_string(index=False))

    # Paired bootstrap significance tests
    comparisons = [
        ("pLM_all+Phys_clean+Cons", "Phys_clean+Cons", "Pure pLM lift over clean Phys+Cons (no length/pos)"),
        ("pLM_mut+Phys_clean+Cons", "Phys_clean+Cons", "Mut-only pLM lift over clean Phys+Cons (no WT priors)"),
        ("pLM_all+Phys_all+Cons", "pLM_all+Phys_clean+Cons", "Shortcut inflation from adding (log_seq_len, rel_prot_pos) to pLM+Phys+Cons"),
        ("Phys_with_length_pos", "Phys_clean_only", "Shortcut inflation from adding (log_seq_len, rel_prot_pos) to Phys_only"),
        ("pLM_all+Phys_clean+Cons", "pLM_h_wt_only (shortcut)", "Clean mutation model vs WT-only shortcut embedding"),
    ]
    test_rows = []
    for a, b, desc in comparisons:
        t = paired_bootstrap_auc_diff(y, oof_lgo[a], oof_lgo[b], n_resamples=2000, seed=seed)
        t.update({"model_a": a, "model_b": b, "description": desc})
        test_rows.append(t)

    # Also zero-shot masked vs WT marginal
    zs_t = paired_bootstrap_auc_diff(y, -emb["llr_masked"], -emb["llr_wt"], n_resamples=2000, seed=seed)
    zs_t.update({"model_a": "ZeroShot_MaskedMarginal", "model_b": "ZeroShot_WTMarginal", "description": "Masked-marginal vs WT-marginal LLR zero-shot"})
    test_rows.append(zs_t)

    tests_df = pd.DataFrame(test_rows)
    tests_df.to_csv(met_dir / "esm2_650m_paired_bootstrap_tests.csv", index=False)
    print("\n=== Paired Bootstrap Significance Tests (2,000 resamples) ===")
    print(tests_df[["model_a", "model_b", "auc_a", "auc_b", "delta_auc", "ci_lo", "ci_hi", "p_value"]].to_string(index=False))

    # Hard-subset stratification
    gstats = df.groupby("GeneSymbol").agg(n_pos=("label", "sum"), n_neg=("label", lambda s: int((s == 0).sum())))
    mixed_genes = set(gstats[(gstats["n_pos"] >= 1) & (gstats["n_neg"] >= 1)].index)

    subsets = {
        "All variants": np.ones(len(df), dtype=bool),
        "Non-conserved (phyloP < 2)": (df["phyloP100way"] < 2.0).to_numpy(),
        "Moderately/Highly conserved (phyloP >= 2)": (df["phyloP100way"] >= 2.0).to_numpy(),
        "Long proteins (>1022 aa, cropped)": (df["seq_len"] > 1022).to_numpy(),
        "Standard proteins (<=1022 aa)": (df["seq_len"] <= 1022).to_numpy(),
        "Mixed genes (have BOTH P & B)": df["GeneSymbol"].isin(mixed_genes).to_numpy(),
    }

    strat_models = {
        "Phys_clean+Cons": oof_lgo["Phys_clean+Cons"],
        "ZeroShot_MaskedLLR": -emb["llr_masked"],
        "pLM_all+Phys_clean+Cons": oof_lgo["pLM_all+Phys_clean+Cons"],
        "pLM_all+Phys_all+Cons": oof_lgo["pLM_all+Phys_all+Cons"],
        "pLM_h_wt_only": oof_lgo["pLM_h_wt_only (shortcut)"],
    }

    strat_rows = []
    for sname, mask in subsets.items():
        if mask.sum() < 20 or len(np.unique(y[mask])) < 2:
            continue
        row = {"subset": sname, "n": int(mask.sum()), "pct_pos": round(100.0 * float(y[mask].mean()), 1)}
        for mname, probs in strat_models.items():
            row[mname] = float(roc_auc_score(y[mask], probs[mask]))
        strat_rows.append(row)
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(met_dir / "esm2_650m_hard_subset_stratification.csv", index=False)
    print("\n=== Hard-Subset Stratified ROC-AUC (ESM-2 650M) ===")
    print(strat_df.to_string(index=False))

    # Figure 1: Shortcut-Free vs Full Ablation (PNG + PDF)
    sub = res_df.sort_values("lgo_roc_auc", ascending=True).copy()
    colors = ["#d62728" if ("shortcut" in n or "length" in n or "all+Phys_all" in n or "Phys_all" in n) else "#1f77b4" for n in sub["experiment"]]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    yp = np.arange(len(sub))
    ax.barh(yp, sub["lgo_roc_auc"], color=colors, alpha=0.88)
    ax.errorbar(sub["lgo_roc_auc"], yp, xerr=[sub["lgo_roc_auc"] - sub["lgo_ci_lo"], sub["lgo_ci_hi"] - sub["lgo_roc_auc"]], fmt="none", ecolor="black", capsize=2.5, lw=1)
    ax.set_yticks(yp)
    ax.set_yticklabels(sub["experiment"], fontsize=9)
    ax.set_xlim(0.70, 0.99)
    ax.set_xlabel("Leave-Gene-Out 5-Fold CV ROC-AUC (95% Bootstrap CI)")
    ax.set_title("Shortcut-Free Audit: Pure Mutation Signal vs. Ascertainment Proxies (ESM-2 650M, n=1,843)")
    for y_i, val, hi in zip(yp, sub["lgo_roc_auc"], sub["lgo_ci_hi"]):
        ax.text(hi + 0.004, y_i, f"{val:.3f}", va="center", fontsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#1f77b4", label="Shortcut-free / mutation-centric"),
        Patch(color="#d62728", label="Includes protein-length / WT-context proxy"),
    ], loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(fig_dir / "esm2_650m_shortcut_free_audit.png")
    fig.savefig(fig_dir / "esm2_650m_shortcut_free_audit.pdf")
    plt.close(fig)

    # Figure 2: Hard-Subset Stratification Heatmap-like Grouped Bars (PNG + PDF)
    plot_cols = ["Phys_clean+Cons", "ZeroShot_MaskedLLR", "pLM_all+Phys_clean+Cons", "pLM_h_wt_only"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(strat_df))
    w = 0.2
    pal = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#d62728"]
    for i, col in enumerate(plot_cols):
        ax.bar(x + (i - 1.5) * w, strat_df[col], width=w, label=col, color=pal[i], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.subset}\n(n={r.n})" for r in strat_df.itertuples()], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0.55, 1.0)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Performance Across Hard Clinical Subsets (ESM-2 650M, Leave-Gene-Out)")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(fig_dir / "esm2_650m_hard_subsets.png")
    fig.savefig(fig_dir / "esm2_650m_hard_subsets.pdf")
    plt.close(fig)
    print(f"\n[Audit] Saved CSVs to {met_dir} and PNG/PDF figures to {fig_dir}")


if __name__ == "__main__":
    main()
