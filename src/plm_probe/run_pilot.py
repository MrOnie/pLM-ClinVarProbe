"""Fast local CPU pilot runner: 250 balanced verified variants, centered 256-aa window.

Proves the entire pLM-ClinVarProbe pipeline end-to-end (data -> features -> ESM-2 ->
anti-leakage CV -> ablation -> few-shot -> calibration -> figures) in ~2 minutes on CPU.
For the full 1,843+ variant dataset at 1022-aa context (35M + 650M), use the Google Colab notebook.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from plm_probe.embeddings_esm2 import extract_esm2_features
from plm_probe.evaluation import plot_ablation_bar, plot_calibration, plot_few_shot_curve, plot_roc_prc
from plm_probe.modeling import (
    bootstrap_ci,
    build_feature_sets,
    compute_metrics,
    make_gene_family_groups,
    run_few_shot_curve,
    run_grouped_cv,
)


def main() -> None:
    root = Path(".").resolve()
    proc_dir = root / "data/processed"
    emb_dir = root / "data/embeddings"
    res_dir = root / "results"
    fig_dir = res_dir / "figures"
    met_dir = res_dir / "metrics"
    for d in (emb_dir, fig_dir, met_dir):
        d.mkdir(parents=True, exist_ok=True)

    full_feat = pd.read_parquet(proc_dir / "clinvar_features_table.parquet")
    col_meta = json.loads((proc_dir / "feature_columns.json").read_text(encoding="utf-8"))
    phys_cols = col_meta["phys_cols"]
    cons_cols = [c for c in col_meta["cons_cols"] if full_feat[c].notna().sum() > 20]

    # Build a balanced, multi-gene pilot of 250 variants (125 P, 125 B)
    pos = full_feat[full_feat["label"] == 1].sample(n=min(125, int((full_feat["label"] == 1).sum())), random_state=42)
    neg = full_feat[full_feat["label"] == 0].sample(n=min(125, int((full_feat["label"] == 0).sum())), random_state=42)
    pilot_df = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    pilot_path = proc_dir / "clinvar_pilot_250.parquet"
    pilot_df.to_parquet(pilot_path, index=False)
    print(f"[Pilot] Selected {len(pilot_df)} balanced variants across {pilot_df['GeneSymbol'].nunique()} genes.")

    # Extract ESM-2 35M with centered 256-aa window (fast on CPU)
    emb_path = emb_dir / "esm2_35m_pilot250_win256.npz"
    extract_esm2_features(
        df=pilot_df,
        model_name="facebook/esm2_t12_35M_UR50D",
        out_path=emb_path,
        max_context_len=256,
        device="cpu",
        save_every=0,
    )

    emb = dict(np.load(emb_path, allow_pickle=True))
    y = pilot_df["label"].to_numpy(dtype=int)
    genes = pilot_df["GeneSymbol"].to_numpy()
    fam_groups = make_gene_family_groups(pilot_df["GeneSymbol"]).to_numpy()
    seed = 42
    tag = "esm2_35m_pilot250"

    # Zero-shot baselines
    zs_summary = []
    for name, score in [
        ("ZeroShot_MaskedMarginal_LLR", -emb["llr_masked"].astype(np.float32)),
        ("ZeroShot_WTMarginal_LLR", -emb["llr_wt"].astype(np.float32)),
        ("ZeroShot_Embedding_L2", emb["l2_norm"].astype(np.float32)),
        ("ZeroShot_Cosine_Dist", emb["cos_dist"].astype(np.float32)),
    ]:
        auc = float(roc_auc_score(y, score))
        ci_lo, ci_hi = bootstrap_ci(y, score, roc_auc_score, n_resamples=500, seed=seed)
        zs_summary.append({"baseline": name, "roc_auc": auc, "ci_lo": ci_lo, "ci_hi": ci_hi})
    zs_df = pd.DataFrame(zs_summary)
    zs_df.to_csv(met_dir / f"{tag}_zeroshot_baselines.csv", index=False)
    print(f"\n=== Zero-Shot Baselines ({tag}) ===")
    print(zs_df.to_string(index=False))

    # Ablation across Leave-Gene-Out 5-fold CV
    feat_sets = build_feature_sets(pilot_df, emb, phys_cols, cons_cols if cons_cols else col_meta["cons_cols"])
    if not cons_cols:
        feat_sets = {k: v for k, v in feat_sets.items() if k != "Conservation_only"}

    lgo_rows = []
    lgo_oof: dict[str, np.ndarray] = {}
    for fs_name, X in feat_sets.items():
        use_pca = X.shape[1] > 80
        models = ["logistic_l2", "lgbm"] if fs_name in {"pLM_scalars+Phys+Cons", "Conservation_only", "Physicochem_only"} else ["logistic_l2"]
        for model_kind in models:
            exp_name = f"{fs_name}__{model_kind}"
            oof, _ = run_grouped_cv(
                X, y, genes, model_kind=model_kind, n_splits=5,
                use_pca=use_pca, pca_components=32, seed=seed,
                calibrate=(fs_name == "pLM_scalars+Phys+Cons" and model_kind == "lgbm"),
            )
            m = compute_metrics(y, oof)
            ci_lo, ci_hi = bootstrap_ci(y, oof, roc_auc_score, n_resamples=400, seed=seed)
            m.update({"experiment": exp_name, "feature_set": fs_name, "model": model_kind, "ci_lo": ci_lo, "ci_hi": ci_hi, "n_features": int(X.shape[1]), "pca_used": bool(use_pca)})
            lgo_rows.append(m)
            lgo_oof[exp_name] = oof

    lgo_df = pd.DataFrame(lgo_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    lgo_df.to_csv(met_dir / f"{tag}_lgo_ablation.csv", index=False)
    print(f"\n=== Leave-Gene-Out 5-Fold CV ({tag}) ===")
    print(lgo_df[["experiment", "roc_auc", "pr_auc", "mcc", "brier", "ece", "ci_lo", "ci_hi"]].to_string(index=False))

    # Family-clustered CV (paralog leakage audit)
    fam_rows = []
    for fs_name in ["pLM_scalars_only", "pLM_scalars+Phys+Cons", "pLM_delta_h", "pLM_h_wt_only", "pLM_full_concat"]:
        if fs_name not in feat_sets:
            continue
        X = feat_sets[fs_name]
        oof, _ = run_grouped_cv(X, y, fam_groups, model_kind="logistic_l2", n_splits=5, use_pca=X.shape[1] > 80, pca_components=32, seed=seed)
        m = compute_metrics(y, oof)
        m.update({"experiment": f"{fs_name}__logistic_l2", "split": "family_clustered"})
        fam_rows.append(m)
    fam_df = pd.DataFrame(fam_rows).sort_values("roc_auc", ascending=False)
    fam_df.to_csv(met_dir / f"{tag}_family_cv.csv", index=False)
    print(f"\n=== Family-Clustered 5-Fold CV ({tag}) ===")
    print(fam_df[["experiment", "roc_auc", "pr_auc", "mcc", "brier"]].to_string(index=False))

    # Also save classic tabular-only baseline across FULL 1,843 verified variants (instant on CPU!)
    full_y = full_feat["label"].to_numpy(dtype=int)
    full_genes = full_feat["GeneSymbol"].to_numpy()
    full_fam = make_gene_family_groups(full_feat["GeneSymbol"]).to_numpy()
    full_tab_rows = []
    for label, cols in [
        ("Physicochem_only", phys_cols),
        ("Conservation_only", cons_cols),
        ("Physicochem+Conservation", phys_cols + cons_cols),
    ]:
        if not cols:
            continue
        X_f = full_feat[cols].to_numpy(dtype=np.float32)
        for mk in ["logistic_l2", "lgbm"]:
            oof_f, _ = run_grouped_cv(X_f, full_y, full_genes, model_kind=mk, n_splits=5, use_pca=False, seed=seed)
            mf = compute_metrics(full_y, oof_f)
            mf.update({"experiment": f"{label}__{mk}", "split": "LGO_full_1843", "n_variants": int(len(full_y))})
            full_tab_rows.append(mf)
            oof_fam, _ = run_grouped_cv(X_f, full_y, full_fam, model_kind=mk, n_splits=5, use_pca=False, seed=seed)
            mf2 = compute_metrics(full_y, oof_fam)
            mf2.update({"experiment": f"{label}__{mk}", "split": "Family_full_1843", "n_variants": int(len(full_y))})
            full_tab_rows.append(mf2)
    full_tab_df = pd.DataFrame(full_tab_rows)
    full_tab_df.to_csv(met_dir / "full1843_tabular_baselines.csv", index=False)
    print("\n=== Full 1,843 Verified Variants: Non-pLM Baselines ===")
    print(full_tab_df[["experiment", "split", "roc_auc", "pr_auc", "mcc", "brier"]].to_string(index=False))

    # Few-shot curve
    fs_X = feat_sets["pLM_scalars+Phys+Cons"]
    fs_df = run_few_shot_curve(fs_X, y, genes, shot_sizes=[10, 25, 50, 100, 150], n_repeats=5, seed=seed, use_pca=False)
    fs_df.to_csv(met_dir / f"{tag}_few_shot_curve.csv", index=False)

    # Plots
    top_names = list(lgo_df["experiment"].head(5).values)
    plot_roc_prc(y, {n: lgo_oof[n] for n in top_names}, fig_dir / f"{tag}_roc_prc_lgo.png", title_suffix="(Pilot 250, ESM-2 35M, LGO)")
    plot_ablation_bar(lgo_df, fig_dir / f"{tag}_ablation_lgo.png", split_label="ESM-2 35M Pilot (n=250, LGO)")
    zs_masked_auc = float(zs_df.loc[zs_df["baseline"] == "ZeroShot_MaskedMarginal_LLR", "roc_auc"].iloc[0])
    if not fs_df.empty:
        plot_few_shot_curve(fs_df, fig_dir / f"{tag}_few_shot_curve.png", zero_shot_auc=zs_masked_auc)
    cal_keys = [k for k in ["pLM_scalars+Phys+Cons__lgbm", "pLM_scalars+Phys+Cons__logistic_l2"] if k in lgo_oof]
    if cal_keys:
        plot_calibration(y, {k: lgo_oof[k] for k in cal_keys}, fig_dir / f"{tag}_calibration.png")
    print(f"\n[Pilot] All metrics and figures saved to {res_dir}")


if __name__ == "__main__":
    main()
