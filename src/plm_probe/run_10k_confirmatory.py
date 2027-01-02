"""Definitive 10,000-variant confirmatory evaluation for pLM-ClinVarProbe.

Tests ALL key claims on 10,000 balanced UniProt-verified ClinVar GRCh38 missense variants
(1,144 mixed genes -> 1,012 sequence-similarity homology clusters):
  1. Leave-Gene-Out 5-fold CV
  2. Sequence-Similarity Homology-Clustered 5-fold CV (5-mer Jaccard, catches CREBBP/EP300, SCN1A-11A, etc.)
  3. Temporal Holdout (>= 2024, unseen genes)
  4. Shortcut-free ablation (excluding log_seq_len, rel_prot_pos, entropy_wt, prob_wt_masked)
  5. Strict shared-intersection benchmark vs AlphaMissense, REVEL, CADD, PolyPhen-2, SIFT, PrimateAI
  6. Hard-subset stratification (non-conserved phyloP < 2, long proteins > 1022 aa)
  7. Paired bootstrap 95% CIs and two-sided p-values
  8. Publication-grade vector PDF + PNG figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from plm_probe.modeling import bootstrap_ci, compute_metrics, run_grouped_cv
from plm_probe.run_shortcut_free_audit import paired_bootstrap_auc_diff
from plm_probe.stats_delong import delong_paired_test

plt.rcParams.update({"font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def main() -> None:
    root = Path(".").resolve()
    met_dir = root / "results/metrics"
    fig_dir = root / "results/figures"
    met_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(root / "data/processed/clinvar_10k_verified_homology.parquet")
    emb = dict(np.load(root / "data/embeddings/esm2_650m_10k_embeddings.npz", allow_pickle=True))
    am = pd.read_parquet(root / "data/external/alphamissense_matched_10k.parquet")
    mv = pd.read_parquet(root / "data/external/myvariant_dbnsfp_10k.parquet")

    assert np.array_equal(emb["variant_id"], df["variant_id"].values), "Embedding alignment mismatch!"
    df = df.merge(am[["variant_id", "am_score"]], on="variant_id", how="left")
    df = df.merge(
        mv[["variant_id", "revel", "cadd_phred", "polyphen2_hvar", "sift", "primateai", "gnomad_exome_af", "phyloP100way", "phastCons100way"]],
        on="variant_id",
        how="left",
    )

    col_meta = json.loads((root / "data/processed/feature_columns.json").read_text(encoding="utf-8"))
    phys_all = col_meta["phys_cols"]
    phys_clean = [c for c in phys_all if c not in {"log_seq_len", "rel_prot_pos"}]
    cons_cols = [c for c in ["phyloP100way", "phastCons100way"] if df[c].notna().mean() > 0.5]
    print(f"[10k] Loaded {len(df):,} variants | {df['GeneSymbol'].nunique()} genes | {df['homology_cluster'].nunique()} homology clusters | cons_cols={cons_cols}")

    y = df["label"].to_numpy(dtype=int)
    genes = df["GeneSymbol"].to_numpy()
    hclusters = df["homology_cluster"].to_numpy()
    seed = 42

    llr_masked = emb["llr_masked"].reshape(-1, 1).astype(np.float32)
    llr_wt = emb["llr_wt"].reshape(-1, 1).astype(np.float32)
    entropy_wt = emb["entropy_wt"].reshape(-1, 1).astype(np.float32)
    prob_wt = emb["prob_wt_masked"].reshape(-1, 1).astype(np.float32)
    prob_mut = emb["prob_mut_masked"].reshape(-1, 1).astype(np.float32)

    plm_mut = np.hstack([llr_masked, llr_wt, prob_mut])
    plm_all = np.hstack([plm_mut, entropy_wt, prob_wt])
    X_phys_all = df[phys_all].to_numpy(dtype=np.float32)
    X_phys_clean = df[phys_clean].to_numpy(dtype=np.float32)
    X_cons = df[cons_cols].to_numpy(dtype=np.float32) if cons_cols else np.zeros((len(df), 0), dtype=np.float32)

    # 1. Ablation under BOTH Leave-Gene-Out AND Homology-Clustered 5-fold CV
    feat_defs = {
        "Phys_clean_only": X_phys_clean,
        "Phys_all (incl. len/pos)": X_phys_all,
        "Phys_clean+Cons": np.hstack([X_phys_clean, X_cons]) if cons_cols else X_phys_clean,
        "pLM_LLR_masked_only": llr_masked,
        "pLM_mut_scalars_only": plm_mut,
        "pLM_all_scalars_only": plm_all,
        "pLM_mut+Phys_clean+Cons": np.hstack([plm_mut, X_phys_clean, X_cons]) if cons_cols else np.hstack([plm_mut, X_phys_clean]),
        "pLM_all+Phys_clean+Cons": np.hstack([plm_all, X_phys_clean, X_cons]) if cons_cols else np.hstack([plm_all, X_phys_clean]),
        "pLM_all+Phys_all+Cons": np.hstack([plm_all, X_phys_all, X_cons]) if cons_cols else np.hstack([plm_all, X_phys_all]),
    }

    abl_rows = []
    oof_lgo, oof_hom = {}, {}
    for name, X in feat_defs.items():
        ol, _ = run_grouped_cv(X, y, genes, model_kind="logistic_l2", n_splits=5, seed=seed)
        oh, _ = run_grouped_cv(X, y, hclusters, model_kind="logistic_l2", n_splits=5, seed=seed)
        ml = compute_metrics(y, ol)
        mh = compute_metrics(y, oh)
        oof_lgo[name] = ol
        oof_hom[name] = oh
        abl_rows.append({
            "experiment": name,
            "lgo_roc_auc": ml["roc_auc"],
            "lgo_pr_auc": ml["pr_auc"],
            "lgo_mcc": ml["mcc"],
            "lgo_brier": ml["brier"],
            "lgo_ece": ml["ece"],
            "hom_roc_auc": mh["roc_auc"],
            "hom_pr_auc": mh["pr_auc"],
            "hom_mcc": mh["mcc"],
            "delta_lgo_vs_hom": ml["roc_auc"] - mh["roc_auc"],
        })

    # Also LightGBM on top feature set
    for name in ["pLM_all+Phys_all+Cons", "pLM_mut+Phys_clean+Cons"]:
        X = feat_defs[name]
        ol, _ = run_grouped_cv(X, y, genes, model_kind="lgbm", n_splits=5, seed=seed, calibrate=True)
        oh, _ = run_grouped_cv(X, y, hclusters, model_kind="lgbm", n_splits=5, seed=seed, calibrate=True)
        ml, mh = compute_metrics(y, ol), compute_metrics(y, oh)
        oof_lgo[f"{name}__lgbm"] = ol
        oof_hom[f"{name}__lgbm"] = oh
        abl_rows.append({
            "experiment": f"{name}__lgbm",
            "lgo_roc_auc": ml["roc_auc"],
            "lgo_pr_auc": ml["pr_auc"],
            "lgo_mcc": ml["mcc"],
            "lgo_brier": ml["brier"],
            "lgo_ece": ml["ece"],
            "hom_roc_auc": mh["roc_auc"],
            "hom_pr_auc": mh["pr_auc"],
            "hom_mcc": mh["mcc"],
            "delta_lgo_vs_hom": ml["roc_auc"] - mh["roc_auc"],
        })

    abl_df = pd.DataFrame(abl_rows).sort_values("hom_roc_auc", ascending=False).reset_index(drop=True)
    abl_df.to_csv(met_dir / "clinvar10k_homology_ablation.csv", index=False)
    print("\n=== ClinVar 10k Confirmatory Ablation (LGO vs. Homology-Clustered CV) ===")
    print(abl_df.to_string(index=False))

    # 2. Temporal Holdout (>= 2024, unseen homology clusters!)
    has_y = df["eval_year"].notna()
    tr_m = (has_y & (df["eval_year"] < 2024)).to_numpy()
    te_raw = (has_y & (df["eval_year"] >= 2024)).to_numpy()
    tr_clusters = set(hclusters[tr_m])
    te_m = te_raw & (~np.isin(hclusters, list(tr_clusters)))
    temp_info = {"cutoff_year": 2024, "n_train": int(tr_m.sum()), "n_test_unseen_clusters": int(te_m.sum()), "n_test_clusters": int(len(np.unique(hclusters[te_m])))}
    if tr_m.sum() >= 100 and te_m.sum() >= 100 and len(np.unique(y[te_m])) == 2:
        from plm_probe.modeling import make_estimator
        est = make_estimator("logistic_l2", seed=seed)
        est.fit(feat_defs["pLM_mut+Phys_clean+Cons"][tr_m], y[tr_m])
        tp = est.predict_proba(feat_defs["pLM_mut+Phys_clean+Cons"][te_m])[:, 1]
        temp_info["mut_clean_logreg"] = compute_metrics(y[te_m], tp)
        temp_info["zeroshot_masked_auc"] = float(roc_auc_score(y[te_m], -emb["llr_masked"][te_m]))
        if df["am_score"].notna()[te_m].sum() >= 50:
            am_sub = te_m & df["am_score"].notna().to_numpy()
            temp_info["alphamissense_same_test_auc"] = float(roc_auc_score(y[am_sub], df["am_score"].to_numpy()[am_sub]))
    (met_dir / "clinvar10k_temporal_unseen_clusters.json").write_text(json.dumps(temp_info, indent=2), encoding="utf-8")
    print(f"\n=== Temporal Holdout (>=2024, unseen homology clusters) ===\n{json.dumps(temp_info, indent=2)}")

    # 3. Full SOTA Benchmark on shared exact intersection
    print("\n=== External Tool Coverage (n=10,000) ===")
    for col in ["am_score", "revel", "cadd_phred", "polyphen2_hvar", "sift", "primateai", "phyloP100way", "phastCons100way"]:
        n_ok = int(df[col].notna().sum())
        print(f"  {col:16s}: {n_ok:5d}/{len(df)} ({100*n_ok/len(df):.1f}%)")

    core = ["am_score", "revel", "cadd_phred", "polyphen2_hvar", "sift"]
    mask = df[core].notna().all(axis=1).to_numpy()
    n_c = int(mask.sum())
    ym = y[mask]
    print(f"\n=== ClinVar 10k Shared SOTA Intersection (n = {n_c:,}/{len(df):,}, {100*n_c/len(df):.1f}%) ===")

    scores = {
        "REVEL (meta-ensemble)": df["revel"].to_numpy(dtype=np.float32)[mask],
        "AlphaMissense (DeepMind)": df["am_score"].to_numpy(dtype=np.float32)[mask],
        "ESM-2 650M + Phys_all + Cons (HomCV)": oof_hom["pLM_all+Phys_all+Cons"][mask],
        "ESM-2 650M + Phys_all + Cons (LGBM, HomCV)": oof_hom["pLM_all+Phys_all+Cons__lgbm"][mask],
        "ESM-2 650M mut + Phys_clean + Cons (HomCV)": oof_hom["pLM_mut+Phys_clean+Cons"][mask],
        "ESM-2 650M Zero-Shot Masked LLR": -emb["llr_masked"].astype(np.float32)[mask],
        "CADD (Phred)": df["cadd_phred"].to_numpy(dtype=np.float32)[mask],
        "PolyPhen-2 (HVAR)": df["polyphen2_hvar"].to_numpy(dtype=np.float32)[mask],
        "SIFT (1 - score)": (1.0 - df["sift"].to_numpy(dtype=np.float32))[mask],
        "Phys_clean + Cons (no pLM, HomCV)": oof_hom["Phys_clean+Cons"][mask],
    }

    sota_rows = []
    delong_rows = []
    am_ref = scores["AlphaMissense (DeepMind)"]
    for name, sc in scores.items():
        auc = float(roc_auc_score(ym, sc))
        ap = float(average_precision_score(ym, sc))
        ci_lo, ci_hi = bootstrap_ci(ym, sc, roc_auc_score, n_resamples=1000, seed=seed)
        pb = paired_bootstrap_auc_diff(ym, sc, am_ref, n_resamples=1000, seed=seed)
        dl = delong_paired_test(ym, sc, am_ref)
        sota_rows.append({
            "method": name, "n": n_c, "roc_auc": auc, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "pr_auc": ap, "delta_vs_AM": pb["delta_auc"], "p_vs_AM": pb["p_value"],
            "delong_z": dl["z_score"], "delong_p_exact": dl["p_value"],
        })
        if name != "AlphaMissense (DeepMind)":
            delong_rows.append({
                "method": name,
                "auc": auc,
                "delta_vs_AM": dl["delta_auc"],
                "delong_z": dl["z_score"],
                "delong_p_exact": dl["p_value"],
            })
    sota_df = pd.DataFrame(sota_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    sota_df.to_csv(met_dir / "clinvar10k_sota_benchmark_shared.csv", index=False)
    pd.DataFrame(delong_rows).sort_values("auc", ascending=False).to_csv(met_dir / "clinvar10k_delong_exact_pvalues.csv", index=False)
    print(sota_df.to_string(index=False))

    # Pairwise PrimateAI
    if df["primateai"].notna().sum() >= 500:
        pm = df["primateai"].notna().to_numpy()
        print(f"\n=== Pairwise PrimateAI (n = {int(pm.sum()):,}) ===")
        print(f"  PrimateAI: {roc_auc_score(y[pm], df['primateai'].to_numpy()[pm]):.4f}")
        print(f"  ESM-2 650M + Phys_all + Cons (HomCV): {roc_auc_score(y[pm], oof_hom['pLM_all+Phys_all+Cons'][pm]):.4f}")
        print(f"  ESM-2 650M mut + Phys_clean + Cons (HomCV): {roc_auc_score(y[pm], oof_hom['pLM_mut+Phys_clean+Cons'][pm]):.4f}")

    # Hard-subset check (long proteins, non-conserved if phyloP available)
    sub_defs = {
        "All matched": mask,
        "Long proteins (>1022 aa)": mask & (df["seq_len"] > 1022).to_numpy(),
        "Standard (<=1022 aa)": mask & (df["seq_len"] <= 1022).to_numpy(),
    }
    if df["phyloP100way"].notna().mean() > 0.5:
        sub_defs["Non-conserved (phyloP < 2)"] = mask & (df["phyloP100way"] < 2.0).to_numpy()
        sub_defs["Conserved (phyloP >= 2)"] = mask & (df["phyloP100way"] >= 2.0).to_numpy()
    hrows = []
    for sn, sm in sub_defs.items():
        if sm.sum() < 50 or len(np.unique(y[sm])) < 2:
            continue
        hrows.append({
            "subset": sn, "n": int(sm.sum()),
            "AlphaMissense": float(roc_auc_score(y[sm], df["am_score"].to_numpy()[sm])),
            "REVEL": float(roc_auc_score(y[sm], df["revel"].to_numpy()[sm])),
            "ESM2_650M_AllFull_HomCV": float(roc_auc_score(y[sm], oof_hom["pLM_all+Phys_all+Cons"][sm])),
            "ESM2_650M_MutClean_HomCV": float(roc_auc_score(y[sm], oof_hom["pLM_mut+Phys_clean+Cons"][sm])),
            "ESM2_650M_ZS_LLR": float(roc_auc_score(y[sm], -emb["llr_masked"][sm])),
        })
    hdf = pd.DataFrame(hrows)
    hdf.to_csv(met_dir / "clinvar10k_hard_subsets.csv", index=False)
    print("\n=== ClinVar 10k Hard Subsets ===")
    print(hdf.to_string(index=False))

    # Publication Figure 1: ClinVar 10k SOTA Bar Chart (PNG + PDF)
    sub = sota_df.sort_values("roc_auc", ascending=True).copy()
    colors = ["#1f77b4" if "ESM-2" in m else ("#111111" if ("AlphaMissense" in m or "REVEL" in m) else "#8c8c8c") for m in sub["method"]]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    yp = np.arange(len(sub))
    ax.barh(yp, sub["roc_auc"], color=colors, alpha=0.9)
    ax.errorbar(sub["roc_auc"], yp, xerr=[sub["roc_auc"] - sub["ci_lo"], sub["ci_hi"] - sub["roc_auc"]], fmt="none", ecolor="black", capsize=2.5, lw=1)
    ax.set_yticks(yp)
    ax.set_yticklabels(sub["method"], fontsize=8.8)
    ax.set_xlim(max(0.75, float(sub["ci_lo"].min()) - 0.03), 1.00)
    ax.set_xlabel(f"ROC-AUC (95% Bootstrap CI) — Shared Matched Variants (n = {n_c:,})")
    ax.set_title(f"Confirmatory 10k Benchmark (Homology-Clustered 5-Fold CV, {df['homology_cluster'].nunique()} Clusters)")
    for y_i, val, hi in zip(yp, sub["roc_auc"], sub["ci_hi"]):
        ax.text(hi + 0.003, y_i, f"{val:.3f}", va="center", fontsize=8.0)
    ax.legend(handles=[
        Patch(color="#1f77b4", label="pLM-ClinVarProbe (frozen ESM-2 650M)"),
        Patch(color="#111111", label="Leading SOTA (AlphaMissense / REVEL)"),
        Patch(color="#8c8c8c", label="Classical / baseline predictors"),
    ], loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(fig_dir / "clinvar10k_sota_benchmark.png")
    fig.savefig(fig_dir / "clinvar10k_sota_benchmark.pdf")
    plt.close(fig)

    # Publication Figure 2: ROC & PRC overlay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    plot_spec = [
        ("REVEL (meta-ensemble)", "#d62728", "--"),
        ("AlphaMissense (DeepMind)", "#111111", "--"),
        ("ESM-2 650M + Phys_all + Cons (HomCV)", "#2ca02c", "-"),
        ("ESM-2 650M mut + Phys_clean + Cons (HomCV)", "#1f77b4", "-"),
        ("ESM-2 650M Zero-Shot Masked LLR", "#ff7f0e", "-"),
        ("CADD (Phred)", "#17becf", ":"),
        ("PolyPhen-2 (HVAR)", "#9467bd", ":"),
        ("SIFT (1 - score)", "#8c564b", ":"),
    ]
    for name, col, ls in plot_spec:
        sc = scores[name]
        fpr, tpr, _ = roc_curve(ym, sc)
        auc = roc_auc_score(ym, sc)
        ax1.plot(fpr, tpr, label=f"{name} ({auc:.3f})", color=col, ls=ls, lw=1.8)
        prec, rec, _ = precision_recall_curve(ym, sc)
        ap = average_precision_score(ym, sc)
        ax2.plot(rec, prec, label=f"{name} ({ap:.3f})", color=col, ls=ls, lw=1.8)
    ax1.plot([0, 1], [0, 1], "k:", lw=0.8, alpha=0.4)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"ROC Curve (ClinVar 10k Shared n = {n_c:,})")
    ax1.legend(loc="lower right", fontsize=6.9)
    ax1.grid(alpha=0.25)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision-Recall Curve (n = {n_c:,})")
    ax2.legend(loc="lower left", fontsize=6.9)
    ax2.grid(alpha=0.25)
    fig.savefig(fig_dir / "clinvar10k_roc_prc.png")
    fig.savefig(fig_dir / "clinvar10k_roc_prc.pdf")
    plt.close(fig)
    print(f"\n[10k] ALL confirmatory CSVs and PNG/PDF figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
