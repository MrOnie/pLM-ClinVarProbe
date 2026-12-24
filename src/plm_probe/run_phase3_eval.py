"""Phase 3 Local Evaluation: Multi-Backbone (ESM-2 650M vs ProtT5-XL vs SaProt-650M) + Direct ProteinGym DMS Probe Test.

Run automatically once the 3 Phase 3 Colab outputs are placed in data/embeddings/:
  - prott5_xl_1843_embeddings.npz
  - saprot_650m_1843_embeddings.npz
  - esm2_650m_proteingym_17dms.npz
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from plm_probe.modeling import compute_metrics, make_estimator, run_grouped_cv

plt.rcParams.update({"font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def _eval_backbone(name: str, emb: dict[str, np.ndarray], df18: pd.DataFrame, phys_clean: list[str], cons_cols: list[str]) -> dict:
    y = df18["label"].to_numpy(dtype=int)
    genes = df18["GeneSymbol"].to_numpy()
    zs = -emb["llr_masked"].astype(np.float32)
    h_wt = emb["h_wt"].astype(np.float32)
    delta_h = emb["delta_h"].astype(np.float32)
    sc_mut = np.hstack([
        emb["llr_masked"].reshape(-1, 1),
        emb["llr_wt"].reshape(-1, 1),
        emb["l2_norm"].reshape(-1, 1),
        emb["cos_dist"].reshape(-1, 1),
        emb["prob_mut_masked"].reshape(-1, 1),
    ]).astype(np.float32)
    Xp = df18[phys_clean].to_numpy(dtype=np.float32)
    Xc = df18[cons_cols].to_numpy(dtype=np.float32)

    oof_hwt, _ = run_grouped_cv(h_wt, y, genes, model_kind="logistic_l2", n_splits=5, use_pca=True, pca_components=64, seed=42)
    oof_dh, _ = run_grouped_cv(delta_h, y, genes, model_kind="logistic_l2", n_splits=5, use_pca=True, pca_components=64, seed=42)
    oof_sc, _ = run_grouped_cv(sc_mut, y, genes, model_kind="logistic_l2", n_splits=5, seed=42)
    oof_mut_clean, _ = run_grouped_cv(np.hstack([sc_mut, Xp, Xc]), y, genes, model_kind="logistic_l2", n_splits=5, seed=42)

    return {
        "backbone": name,
        "hidden_dim": int(h_wt.shape[1]),
        "zeroshot_masked_auc": float(roc_auc_score(y, zs)),
        "zeroshot_l2_norm_auc": float(roc_auc_score(y, emb["l2_norm"].astype(np.float32))),
        "h_wt_shortcut_lgo_auc": float(roc_auc_score(y, oof_hwt)),
        "delta_h_lgo_auc": float(roc_auc_score(y, oof_dh)),
        "mut_scalars_only_lgo_auc": float(roc_auc_score(y, oof_sc)),
        "mut_clean_phys_cons_lgo_auc": float(roc_auc_score(y, oof_mut_clean)),
        "mut_clean_mcc": compute_metrics(y, oof_mut_clean)["mcc"],
        "_oof_mut_clean": oof_mut_clean,
        "_zs": zs,
    }


def main() -> None:
    root = Path(".").resolve()
    emb_dir = root / "data/embeddings"
    met_dir = root / "results/metrics"
    fig_dir = root / "results/figures"
    proc_dir = root / "data/processed"

    df18 = pd.read_parquet(proc_dir / "clinvar_features_table.parquet")
    col_meta = json.loads((proc_dir / "feature_columns.json").read_text(encoding="utf-8"))
    phys_clean = [c for c in col_meta["phys_cols"] if c not in {"log_seq_len", "rel_prot_pos"}]
    cons_cols = col_meta["cons_cols"]

    # 1. Multi-Backbone Universal Shortcut vs Signal Audit
    backbones = [
        ("ESM-2 650M (sequence MLM)", emb_dir / "esm2_650m_embeddings.npz"),
        ("ProtT5-XL 3B (seq enc-dec)", emb_dir / "prott5_xl_1843_embeddings.npz"),
        ("SaProt 650M (3Di structure+seq)", emb_dir / "saprot_650m_1843_embeddings.npz"),
    ]
    bb_rows = []
    bb_oofs = {}
    for bname, bpath in backbones:
        if not bpath.exists():
            print(f"[Phase3] Missing {bpath.name} — skipping {bname}")
            continue
        emb = dict(np.load(bpath, allow_pickle=True))
        assert np.array_equal(emb["variant_id"], df18["variant_id"].values), f"Mismatch in {bpath.name}"
        res = _eval_backbone(bname, emb, df18, phys_clean, cons_cols)
        bb_oofs[bname] = (res.pop("_oof_mut_clean"), res.pop("_zs"))
        bb_rows.append(res)

    if len(bb_rows) >= 2:
        bb_df = pd.DataFrame(bb_rows)
        bb_df.to_csv(met_dir / "phase3_multibackbone_comparison.csv", index=False)
        print("\n=== Phase 3A: Multi-Backbone Universal Signal vs. Shortcut Audit (n=1,843) ===")
        print(bb_df.to_string(index=False))

        fig, ax = plt.subplots(figsize=(9.6, 5.0))
        x = np.arange(len(bb_df))
        w = 0.18
        cols_plot = [
            ("zeroshot_masked_auc", "Zero-Shot Masked LLR", "#ff7f0e"),
            ("zeroshot_l2_norm_auc", "Zero-Shot ||Δh|| L2", "#7f7f7f"),
            ("h_wt_shortcut_lgo_auc", "WT-only h_wt (shortcut)", "#d62728"),
            ("mut_clean_phys_cons_lgo_auc", "pLM_mut + Phys_clean + Cons", "#1f77b4"),
        ]
        for i, (ck, lbl, cc) in enumerate(cols_plot):
            ax.bar(x + (i - 1.5) * w, bb_df[ck], width=w, label=lbl, color=cc, alpha=0.9)
        ax.axhline(0.5, color="k", ls=":", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(bb_df["backbone"], fontsize=9)
        ax.set_ylim(0.35, 1.0)
        ax.set_ylabel("ROC-AUC (Leave-Gene-Out 5-Fold CV)")
        ax.set_title("Cross-Architecture Universality: Genuine Signal vs. Wild-Type Embedding Shortcuts")
        ax.legend(loc="lower right", fontsize=8.3)
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(fig_dir / "phase3_multibackbone_universality.png")
        fig.savefig(fig_dir / "phase3_multibackbone_universality.pdf")
        plt.close(fig)

    # 2. Direct Evaluation of Our ClinVar-Trained Probe on 17 Human Clinical ProteinGym DMS Assays
    dms_emb_path = emb_dir / "esm2_650m_proteingym_17dms.npz"
    if dms_emb_path.exists():
        df_dms = pd.read_parquet(proc_dir / "colab_proteingym_17human_dms_input.parquet")
        d_emb = dict(np.load(dms_emb_path, allow_pickle=True))
        assert np.array_equal(d_emb["variant_id"], df_dms["variant_id"].values), "DMS variant_id mismatch!"

        # Train sequence-only shortcut-free probe on ClinVar 10k STRICTLY EXCLUDING each tested DMS gene!
        df10 = pd.read_parquet(proc_dir / "clinvar_10k_verified_homology.parquet")
        e10 = dict(np.load(emb_dir / "esm2_650m_10k_embeddings.npz", allow_pickle=True))
        X10_seq = np.hstack([
            e10["llr_masked"].reshape(-1, 1),
            e10["llr_wt"].reshape(-1, 1),
            e10["prob_mut_masked"].reshape(-1, 1),
            df10[phys_clean].to_numpy(dtype=np.float32),
        ]).astype(np.float32)
        y10 = df10["label"].to_numpy(dtype=int)
        g10 = df10["GeneSymbol"].to_numpy()

        Xd_seq = np.hstack([
            d_emb["llr_masked"].reshape(-1, 1),
            d_emb["llr_wt"].reshape(-1, 1),
            d_emb["prob_mut_masked"].reshape(-1, 1),
            df_dms[phys_clean].to_numpy(dtype=np.float32),
        ]).astype(np.float32)

        dms_rows = []
        for dms_id, sub in df_dms.groupby("DMS_id", sort=True):
            idx = sub.index.to_numpy()
            gene = sub["GeneSymbol"].iloc[0]
            # Exclude target gene from ClinVar 10k training!
            tr_mask = g10 != gene
            est = make_estimator("logistic_l2", seed=42)
            est.fit(X10_seq[tr_mask], y10[tr_mask])
            # Lower DMS_score = loss of function -> higher pathogenicity probability => compare -prob vs DMS_score (or |Spearman|)
            prob_path = est.predict_proba(Xd_seq[idx])[:, 1]
            fitness_pred_probe = -prob_path
            fitness_pred_zs = d_emb["llr_masked"][idx]
            y_fit = sub["DMS_score"].to_numpy(dtype=np.float64)

            rho_probe = float(spearmanr(y_fit, fitness_pred_probe).statistic)
            rho_zs = float(spearmanr(y_fit, fitness_pred_zs).statistic)
            dms_rows.append({
                "DMS_id": dms_id,
                "GeneSymbol": gene,
                "n_mutants": int(len(idx)),
                "coarse_selection_type": sub["coarse_selection_type"].iloc[0],
                "spearman_zeroshot_ESM2_650M": rho_zs,
                "spearman_trained_pLM_ClinVarProbe": rho_probe,
                "delta_spearman": rho_probe - rho_zs,
            })

        dms_res = pd.DataFrame(dms_rows)
        dms_res.to_csv(met_dir / "phase3_direct_proteingym_17dms_probe.csv", index=False)
        print("\n=== Phase 3B: Direct Evaluation of ClinVar-Trained Probe on 17 Human DMS Assays ===")
        print(dms_res.to_string(index=False))
        print(f"Mean Spearman Zero-Shot: {dms_res['spearman_zeroshot_ESM2_650M'].mean():.4f} | Trained Probe (gene-excluded): {dms_res['spearman_trained_pLM_ClinVarProbe'].mean():.4f}")

        fig, ax = plt.subplots(figsize=(10.2, 6.0))
        sub = dms_res.sort_values("spearman_trained_pLM_ClinVarProbe", ascending=True)
        yp = np.arange(len(sub))
        h = 0.36
        ax.barh(yp + h / 2, sub["spearman_trained_pLM_ClinVarProbe"], height=h, label=f"pLM-ClinVarProbe (mean ρ = {sub['spearman_trained_pLM_ClinVarProbe'].mean():.3f})", color="#1f77b4", alpha=0.9)
        ax.barh(yp - h / 2, sub["spearman_zeroshot_ESM2_650M"], height=h, label=f"Zero-Shot ESM-2 650M LLR (mean ρ = {sub['spearman_zeroshot_ESM2_650M'].mean():.3f})", color="#ff7f0e", alpha=0.9)
        ax.set_yticks(yp)
        ax.set_yticklabels(sub["DMS_id"], fontsize=8.4)
        ax.set_xlabel("Spearman Correlation (ρ) with Experimental DMS Fitness")
        ax.set_title("Direct Functional Validation: Gene-Excluded ClinVar Probe on 17 Human DMS Assays")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="x", alpha=0.25)
        fig.savefig(fig_dir / "phase3_direct_proteingym_17dms.png")
        fig.savefig(fig_dir / "phase3_direct_proteingym_17dms.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
