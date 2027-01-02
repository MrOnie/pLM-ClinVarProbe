"""End-to-end command-line orchestration for pLM-ClinVarProbe.

Stages:
  - data: Download and curate GRCh38 ClinVar missense variants and verify UniProtKB WT residues.
  - features: Compute physicochemical substitution descriptors and UCSC vertebrate conservation scores.
  - embed: Extract frozen ESM-2 hidden states and masked-marginal log-likelihood ratios.
  - eval: Run Leave-Gene-Out and family-clustered cross-validation, few-shot curves, and diagnostic plots.
  - predict-acmg: Score external missense variants and assign calibrated ClinGen ACMG/AMP PP3/BP4 tiers.
  - all: Execute data, features, embed, and eval sequentially.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from plm_probe.clinical_inference import ClinGenThresholds, assign_acmg_pp3_bp4_tier
from plm_probe.data_clinvar import curate_clinvar, download_clinvar
from plm_probe.embeddings_esm2 import extract_esm2_features
from plm_probe.evaluation import (
    plot_ablation_bar,
    plot_calibration,
    plot_few_shot_curve,
    plot_roc_prc,
)
from plm_probe.features_conservation import fetch_ucsc_conservation
from plm_probe.features_physicochem import compute_physicochemical_features
from plm_probe.modeling import (
    bootstrap_ci,
    build_feature_sets,
    compute_metrics,
    make_gene_family_groups,
    run_few_shot_curve,
    run_grouped_cv,
)
from plm_probe.sequences_uniprot import attach_and_verify_sequences, fetch_uniprot_sequences


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_data_stage(cfg: dict, root: Path) -> Path:
    raw_path = root / "data/raw/variant_summary.txt.gz"
    proc_dir = root / "data/processed"
    download_clinvar(cfg["data"]["clinvar_url"], raw_path)
    curate_clinvar(
        raw_path=raw_path,
        out_dir=proc_dir,
        assembly=cfg["data"]["assembly"],
        min_stars=cfg["data"]["min_review_stars"],
        max_variants_local=cfg["data"].get("max_variants_local"),
        max_genes_local=cfg["data"].get("max_genes_local"),
        random_seed=cfg["project"]["random_seed"],
    )

    bench = pd.read_parquet(proc_dir / "clinvar_benchmark_subset.parquet")
    seq_df = fetch_uniprot_sequences(
        genes=bench["GeneSymbol"].unique().tolist(),
        cache_path=proc_dir / "uniprot_sequences.parquet",
        batch_size=cfg["data"].get("uniprot_batch_size", 40),
    )
    verified = attach_and_verify_sequences(bench, seq_df)
    verified_path = proc_dir / "clinvar_verified_with_seq.parquet"
    verified.to_parquet(verified_path, index=False)

    # Export a compact variant-and-sequence table for GPU feature extraction.
    colab_input = verified[[
        "variant_id", "GeneSymbol", "uniprot_id", "wt_aa", "prot_pos", "mut_aa",
        "seq_len", "label", "eval_year", "Chromosome", "pos_hg38", "sequence"
    ]].copy()
    colab_input.to_parquet(proc_dir / "colab_variants_input.parquet", index=False)
    print(f"[Pipeline] Saved Colab input table: {proc_dir / 'colab_variants_input.parquet'} ({len(colab_input):,} rows)")
    return verified_path


def run_features_stage(cfg: dict, root: Path, skip_ucsc: bool = False) -> Path:
    proc_dir = root / "data/processed"
    df = pd.read_parquet(proc_dir / "clinvar_verified_with_seq.parquet")

    phys_df = compute_physicochemical_features(df)
    phys_cols = list(phys_df.columns)
    for c in phys_cols:
        df[c] = phys_df[c].values

    cons_cols = list(cfg["data"].get("ucsc_tracks", ["phyloP100way", "phastCons100way"]))
    if skip_ucsc:
        for c in cons_cols:
            df[c] = np.nan
    else:
        cons_df = fetch_ucsc_conservation(
            df,
            cache_path=proc_dir / "ucsc_conservation_cache.json",
            genome=cfg["data"].get("ucsc_genome", "hg38"),
            tracks=tuple(cons_cols),
            max_workers=8,
        )
        for c in cons_cols:
            df[c] = cons_df[c].values

    out_path = proc_dir / "clinvar_features_table.parquet"
    df.to_parquet(out_path, index=False)
    meta = {"phys_cols": phys_cols, "cons_cols": cons_cols}
    (proc_dir / "feature_columns.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Features] Saved feature table: {out_path} ({len(df):,} rows, {len(phys_cols)} phys + {len(cons_cols)} cons)")
    return out_path


def run_eval_stage(
    cfg: dict,
    root: Path,
    emb_path: Path,
    tag: str = "esm2_35m",
) -> None:
    proc_dir = root / "data/processed"
    res_dir = root / "results"
    fig_dir = res_dir / "figures"
    met_dir = res_dir / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "clinvar_features_table.parquet")
    col_meta = json.loads((proc_dir / "feature_columns.json").read_text(encoding="utf-8"))
    phys_cols = col_meta["phys_cols"]
    cons_cols = [c for c in col_meta["cons_cols"] if df[c].notna().sum() > 20]

    emb = dict(np.load(emb_path, allow_pickle=True))
    assert np.array_equal(emb["variant_id"], df["variant_id"].values), "Variant ID alignment mismatch."

    y = df["label"].to_numpy(dtype=int)
    genes = df["GeneSymbol"].to_numpy()
    fam_groups = make_gene_family_groups(df["GeneSymbol"]).to_numpy()
    seed = cfg["project"]["random_seed"]
    n_splits = cfg["modeling"]["n_splits"]

    # 1. Zero-shot baselines (unsupervised masked-marginal and wild-type-marginal scores)
    zs_masked_score = -emb["llr_masked"].astype(np.float32)  # lower LLR indicates higher deleteriousness
    zs_wt_score = -emb["llr_wt"].astype(np.float32)
    zs_l2_score = emb["l2_norm"].astype(np.float32)
    zs_cos_score = emb["cos_dist"].astype(np.float32)

    zs_summary = []
    for name, score in [
        ("ZeroShot_MaskedMarginal_LLR", zs_masked_score),
        ("ZeroShot_WTMarginal_LLR", zs_wt_score),
        ("ZeroShot_Embedding_L2", zs_l2_score),
        ("ZeroShot_Cosine_Dist", zs_cos_score),
    ]:
        auc = float(roc_auc_score(y, score))
        ci_lo, ci_hi = bootstrap_ci(y, score, roc_auc_score, n_resamples=cfg["modeling"]["bootstrap_resamples"], seed=seed)
        zs_summary.append({"baseline": name, "roc_auc": auc, "ci_lo": ci_lo, "ci_hi": ci_hi})
    zs_df = pd.DataFrame(zs_summary)
    zs_df.to_csv(met_dir / f"{tag}_zeroshot_baselines.csv", index=False)
    print(f"\n=== Zero-Shot Baselines ({tag}) ===")
    print(zs_df.to_string(index=False))

    # 2. Build feature sets for ablation
    feat_sets = build_feature_sets(df, emb, phys_cols, cons_cols if cons_cols else col_meta["cons_cols"])
    if not cons_cols:
        feat_sets = {k: v for k, v in feat_sets.items() if k != "Conservation_only"}

    # 3. Leave-Gene-Out 5-Fold CV ablation
    lgo_rows = []
    lgo_oof: dict[str, np.ndarray] = {}
    for fs_name, X in feat_sets.items():
        use_pca = X.shape[1] > 100
        for model_kind in (["logistic_l2", "lgbm"] if fs_name in {"pLM_scalars+Phys+Cons", "pLM_delta_h+scalars+Phys+Cons", "pLM_full_concat"} else ["logistic_l2"]):
            exp_name = f"{fs_name}__{model_kind}"
            calibrate = (fs_name == "pLM_scalars+Phys+Cons" and model_kind == "lgbm")
            oof, fold_m = run_grouped_cv(
                X, y, genes, model_kind=model_kind, n_splits=n_splits,
                use_pca=use_pca, pca_components=64, seed=seed, calibrate=calibrate,
            )
            m = compute_metrics(y, oof)
            ci_lo, ci_hi = bootstrap_ci(y, oof, roc_auc_score, n_resamples=500, seed=seed)
            m.update({"experiment": exp_name, "feature_set": fs_name, "model": model_kind, "ci_lo": ci_lo, "ci_hi": ci_hi, "n_features": int(X.shape[1]), "pca_used": bool(use_pca)})
            lgo_rows.append(m)
            lgo_oof[exp_name] = oof

    lgo_df = pd.DataFrame(lgo_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    lgo_df.to_csv(met_dir / f"{tag}_lgo_ablation.csv", index=False)
    print(f"\n=== Leave-Gene-Out 5-Fold CV ({tag}) ===")
    print(lgo_df[["experiment", "roc_auc", "pr_auc", "mcc", "brier", "ece", "ci_lo", "ci_hi"]].to_string(index=False))

    # 4. Family-Clustered (Homology-Aware Proxy) 5-Fold CV for top sets
    fam_rows = []
    for fs_name in ["pLM_scalars_only", "pLM_scalars+Phys+Cons", "pLM_delta_h+scalars+Phys+Cons", "pLM_h_wt_only", "pLM_full_concat"]:
        if fs_name not in feat_sets:
            continue
        X = feat_sets[fs_name]
        use_pca = X.shape[1] > 100
        oof, _ = run_grouped_cv(X, y, fam_groups, model_kind="logistic_l2", n_splits=n_splits, use_pca=use_pca, pca_components=64, seed=seed)
        m = compute_metrics(y, oof)
        m.update({"experiment": f"{fs_name}__logistic_l2", "split": "family_clustered"})
        fam_rows.append(m)
    fam_df = pd.DataFrame(fam_rows).sort_values("roc_auc", ascending=False)
    fam_df.to_csv(met_dir / f"{tag}_family_cv.csv", index=False)
    print(f"\n=== Family-Clustered 5-Fold CV ({tag}) ===")
    print(fam_df[["experiment", "roc_auc", "pr_auc", "mcc", "brier"]].to_string(index=False))

    # 5. Few-shot cross-protein curve
    fs_X = feat_sets["pLM_scalars+Phys+Cons"]
    fs_df = run_few_shot_curve(
        fs_X, y, genes,
        shot_sizes=cfg["modeling"]["few_shot_sizes"],
        n_repeats=5, seed=seed, use_pca=False,
    )
    fs_df.to_csv(met_dir / f"{tag}_few_shot_curve.csv", index=False)

    # 6. Temporal split check (train < cutoff_year, test >= cutoff_year on unseen genes)
    cutoff = cfg["data"].get("temporal_cutoff_year", 2024)
    has_year = df["eval_year"].notna()
    tr_mask = (has_year & (df["eval_year"] < cutoff)).to_numpy()
    te_raw = (has_year & (df["eval_year"] >= cutoff)).to_numpy()
    train_genes = set(genes[tr_mask])
    te_unseen_mask = te_raw & (~np.isin(genes, list(train_genes)))
    temp_info = {
        "cutoff_year": cutoff,
        "n_train": int(tr_mask.sum()),
        "n_test_unseen_genes": int(te_unseen_mask.sum()),
        "n_test_genes": int(len(np.unique(genes[te_unseen_mask]))),
    }
    if tr_mask.sum() >= 50 and te_unseen_mask.sum() >= 30 and len(np.unique(y[te_unseen_mask])) == 2:
        from plm_probe.modeling import make_estimator
        est = make_estimator("lgbm", use_pca=False, seed=seed)
        est.fit(fs_X[tr_mask], y[tr_mask])
        t_probs = est.predict_proba(fs_X[te_unseen_mask])[:, 1]
        tm = compute_metrics(y[te_unseen_mask], t_probs)
        temp_info["lgbm_metrics"] = tm
        zs_t = float(roc_auc_score(y[te_unseen_mask], zs_masked_score[te_unseen_mask]))
        temp_info["zeroshot_masked_roc_auc"] = zs_t
    (met_dir / f"{tag}_temporal_split.json").write_text(json.dumps(temp_info, indent=2), encoding="utf-8")
    print(f"\n=== Temporal Holdout (>={cutoff}, unseen genes) ===\n{json.dumps(temp_info, indent=2)}")

    # 7. Generate publication figures
    top_names = list(lgo_df["experiment"].head(5).values)
    roc_dict = {n: lgo_oof[n] for n in top_names}
    plot_roc_prc(y, roc_dict, fig_dir / f"{tag}_roc_prc_lgo.png", title_suffix=f"({tag}, Leave-Gene-Out)")
    plot_ablation_bar(lgo_df, fig_dir / f"{tag}_ablation_lgo.png", split_label=f"{tag} LGO 5-Fold CV")

    zs_masked_auc = float(zs_df.loc[zs_df["baseline"] == "ZeroShot_MaskedMarginal_LLR", "roc_auc"].iloc[0])
    if not fs_df.empty:
        plot_few_shot_curve(fs_df, fig_dir / f"{tag}_few_shot_curve.png", zero_shot_auc=zs_masked_auc)

    cal_keys = [k for k in ["pLM_scalars+Phys+Cons__lgbm", "pLM_scalars+Phys+Cons__logistic_l2", "pLM_delta_h+scalars+Phys+Cons__logistic_l2"] if k in lgo_oof]
    plot_calibration(y, {k: lgo_oof[k] for k in cal_keys}, fig_dir / f"{tag}_calibration.png")
    print(f"[Evaluation] Figures saved to {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="pLM-ClinVarProbe pipeline runner")
    parser.add_argument("--config", type=Path, default=Path("configs/default_config.yaml"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--stage", choices=["data", "features", "embed", "eval", "predict-acmg", "all"], default="all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-ucsc", action="store_true")
    parser.add_argument("--embeddings-path", type=Path, default=None)
    parser.add_argument("--tag", default="esm2_35m")
    parser.add_argument("--input-csv", type=Path, default=None, help="CSV/TSV with prob_pathogenic column for ACMG PP3/BP4 tier annotation")
    parser.add_argument("--output-csv", type=Path, default=None, help="Destination CSV path for annotated ACMG PP3/BP4 predictions")
    args = parser.parse_args()

    if args.stage == "predict-acmg":
        if args.input_csv is None or args.output_csv is None:
            raise ValueError("--stage predict-acmg requires both --input-csv and --output-csv.")
        in_df = pd.read_csv(args.input_csv)
        root = args.root.resolve()
        if "prob_pathogenic" not in in_df.columns:
            req_cols = {"wt_aa", "mut_aa", "llr_masked", "llr_wt", "prob_mut_masked", "phyloP100way", "phastCons100way"}
            missing = sorted(req_cols - set(in_df.columns))
            if missing:
                raise ValueError(
                    "Input CSV must provide either 'prob_pathogenic' or raw shortcut-free features "
                    f"(missing: {missing})."
                )
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.model_selection import GroupKFold

            from plm_probe.clinical_inference import validate_shortcut_free_columns
            from plm_probe.modeling import make_estimator

            tr_df = pd.read_parquet(root / "data/processed/clinvar_10k_verified_homology.parquet")
            mv_df = pd.read_parquet(root / "data/external/myvariant_dbnsfp_10k.parquet")
            emb10 = dict(np.load(root / "data/embeddings/esm2_650m_10k_embeddings.npz", allow_pickle=True))
            tr_df = tr_df.merge(mv_df[["variant_id", "phyloP100way", "phastCons100way"]], on="variant_id", how="left")
            col_meta = json.loads((root / "data/processed/feature_columns.json").read_text(encoding="utf-8"))
            phys_clean = [c for c in col_meta["phys_cols"] if c not in {"log_seq_len", "rel_prot_pos"}]
            cons_cols = ["phyloP100way", "phastCons100way"]
            feat_names = ["llr_masked", "llr_wt", "prob_mut_masked"] + phys_clean + cons_cols
            validate_shortcut_free_columns(feat_names)

            X_tr = np.hstack([
                emb10["llr_masked"].reshape(-1, 1).astype(np.float32),
                emb10["llr_wt"].reshape(-1, 1).astype(np.float32),
                emb10["prob_mut_masked"].reshape(-1, 1).astype(np.float32),
                tr_df[phys_clean].to_numpy(dtype=np.float32),
                tr_df[cons_cols].to_numpy(dtype=np.float32),
            ])
            y_tr = tr_df["label"].to_numpy(dtype=int)
            grp_tr = tr_df["homology_cluster"].to_numpy()

            tmp_in = in_df.copy()
            if "prot_pos" not in tmp_in.columns:
                tmp_in["prot_pos"] = 1
            if "seq_len" not in tmp_in.columns:
                tmp_in["seq_len"] = 500
            phys_in = compute_physicochemical_features(tmp_in)[phys_clean]
            X_in = np.hstack([
                in_df[["llr_masked", "llr_wt", "prob_mut_masked"]].to_numpy(dtype=np.float32),
                phys_in.to_numpy(dtype=np.float32),
                in_df[cons_cols].to_numpy(dtype=np.float32),
            ])

            base_est = make_estimator("lgbm", use_pca=False, seed=42)
            inner_splits = list(GroupKFold(n_splits=3).split(X_tr, y_tr, grp_tr))
            cal_est = CalibratedClassifierCV(estimator=base_est, method="sigmoid", cv=inner_splits)
            cal_est.fit(X_tr, y_tr)
            in_df["prob_pathogenic"] = np.round(cal_est.predict_proba(X_in)[:, 1], 6)

        in_df["acmg_pp3_bp4_tier"] = assign_acmg_pp3_bp4_tier(in_df["prob_pathogenic"].to_numpy(), ClinGenThresholds())
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        in_df.to_csv(args.output_csv, index=False)
        print(f"[ACMG] Saved ClinGen PP3/BP4 tier annotations ({len(in_df):,} variants) to {args.output_csv}")
        return

    cfg = load_config(args.config)
    root = args.root.resolve()
    emb_path = args.embeddings_path or (root / f"data/embeddings/{args.tag}_embeddings.npz")

    if args.stage in {"data", "all"}:
        run_data_stage(cfg, root)
    if args.stage in {"features", "all"}:
        run_features_stage(cfg, root, skip_ucsc=args.skip_ucsc)
    if args.stage in {"embed", "all"}:
        df = pd.read_parquet(root / "data/processed/clinvar_verified_with_seq.parquet")
        extract_esm2_features(
            df=df,
            model_name=cfg["esm2"]["local_model"],
            out_path=emb_path,
            max_context_len=cfg["esm2"]["max_context_len"],
            device=args.device,
        )
    if args.stage in {"eval", "all"}:
        run_eval_stage(cfg, root, emb_path=emb_path, tag=args.tag)


if __name__ == "__main__":
    main()
