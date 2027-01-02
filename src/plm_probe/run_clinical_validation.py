"""Superfamily cross-validation, clinical stratification, negative controls, and ACMG/AMP PP3/BP4 calibration.

Executes downstream clinical and biophysical validation analyses:
  1. Pfam + 5-mer superfamily homology clustering (via UniProt REST API)
  2. Discovery-disjoint confirmatory evaluation (variant-disjoint and gene-disjoint subsets)
  3. Within-gene ROC-AUC distribution and outlier audit across mixed clinical genes
  4. MAF-free gnomAD allele frequency stratification
  5. Dual-criterion prospective post-2023 benchmark via monotonic ClinVar VariationID in unseen superfamilies
  6. Conservation track ablation (phyloP vs. phastCons), 5-seed stability, negative controls
     (intra-gene permutation and ClinVar synonymous SNV audit), and TreeSHAP attribution
  7. Decision Curve Analysis, sensitivity at 95%/99% specificity, Brier decomposition, and ClinGen
     ACMG/AMP PP3/BP4 local likelihood ratio calibration (Pejaver et al., 2022)
  8. AlphaFold DB per-residue pLDDT structural order / disorder stratification
"""

from __future__ import annotations

import json
import re
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMClassifier
from scipy.ndimage import gaussian_filter1d
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from plm_probe.clinical_inference import ClinGenThresholds, summarize_acmg_tiers
from plm_probe.modeling import compute_metrics, make_estimator, run_grouped_cv

plt.rcParams.update({"font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
PALETTE = ["#1f77b4", "#111111", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#7f7f7f"]


# ---------------------------------------------------------------------------
# 1. Pfam + 5-mer Superfamily Clustering
# ---------------------------------------------------------------------------
def fetch_pfam_annotations(uniprot_ids: list[str], cache_path: Path) -> dict[str, set[str]]:
    """Fetch Pfam + InterPro superfamily cross-references from UniProt REST API."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, list[str]] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    missing = [u for u in sorted(set(uniprot_ids)) if u and u not in cached]
    if missing:
        print(f"[Pfam] Fetching Pfam/InterPro domains for {len(missing)} UniProt accessions ...")
        sess = requests.Session()
        bs = 50
        for i in tqdm(range(0, len(missing), bs), desc="UniProt Pfam"):
            batch = missing[i : i + bs]
            q = " OR ".join(f"accession:{u}" for u in batch)
            try:
                r = sess.get(
                    "https://rest.uniprot.org/uniprotkb/search",
                    params={"query": q, "fields": "accession,xref_pfam,xref_interpro", "format": "json", "size": 500},
                    timeout=30,
                )
                r.raise_for_status()
                found_this = set()
                for entry in r.json().get("results", []):
                    acc = entry.get("primaryAccession", "")
                    doms = []
                    for xr in entry.get("uniProtKBCrossReferences", []):
                        if xr.get("database") in {"Pfam", "InterPro"} and xr.get("id"):
                            doms.append(f"{xr['database']}:{xr['id']}")
                    cached[acc] = sorted(set(doms))
                    found_this.add(acc)
                for u in batch:
                    if u not in found_this:
                        cached.setdefault(u, [])
            except Exception as exc:
                print(f"[Pfam] Warning batch {i}: {exc}")
            time.sleep(0.15)
        cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")

    return {u: set(cached.get(u, [])) for u in uniprot_ids}


def build_pfam_kmer_superfamilies(df: pd.DataFrame, pfam_map: dict[str, set[str]]) -> pd.Series:
    """Connected-components clustering uniting shared Pfam domains or 5-mer sequence overlap."""
    uniq = df[["GeneSymbol", "uniprot_id", "sequence"]].drop_duplicates("GeneSymbol").reset_index(drop=True)
    genes = uniq["GeneSymbol"].tolist()
    n = len(genes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Always attach larger root to smaller root so cluster IDs are 100% order-invariant
            if ra > rb:
                ra, rb = rb, ra
            parent[rb] = ra

    # Edge type 1: Any shared Pfam domain (excludes generic InterPro repeats if overly promiscuous >60 genes)
    dom_to_genes: dict[str, list[int]] = {}
    for idx, row in enumerate(uniq.itertuples(index=False)):
        for dom in sorted(pfam_map.get(row.uniprot_id, set())):
            if dom.startswith("Pfam:"):
                dom_to_genes.setdefault(dom, []).append(idx)
    pfam_edges = 0
    for dom in sorted(dom_to_genes):
        gl = dom_to_genes[dom]
        if 1 < len(gl) <= 60:
            for j in range(1, len(gl)):
                union(gl[0], gl[j])
                pfam_edges += 1

    # Edge type 2: 5-mer sequence overlap
    ksets = [set(s[i : i + 5] for i in range(max(0, len(s) - 4))) for s in uniq["sequence"].tolist()]
    inv: dict[str, list[int]] = {}
    for gi, ks in enumerate(ksets):
        for km in sorted(ks):
            inv.setdefault(km, []).append(gi)
    pair_hits = Counter()
    for km, gl in inv.items():
        if 1 < len(gl) <= 50:
            for i in range(len(gl)):
                for j in range(i + 1, len(gl)):
                    pair_hits[(gl[i], gl[j])] += 1
    for (gi, gj), sh in pair_hits.items():
        if sh >= 10:
            ml = min(len(ksets[gi]), len(ksets[gj]))
            if ml > 0 and (sh / ml) >= 0.08:
                union(gi, gj)

    g2c = {genes[i]: f"SF_{find(i):04d}" for i in range(n)}
    s = df["GeneSymbol"].map(g2c)
    print(f"[Superfamily] {n} genes -> {s.nunique()} Pfam+5mer superfamily clusters ({pfam_edges} Pfam domain links)")
    return s


# ---------------------------------------------------------------------------
# 2. Brier Decomposition, Decision Curve, and ClinGen ACMG PP3/BP4 LRs
# ---------------------------------------------------------------------------
def brier_decomposition(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Murphy (1973) Brier score decomposition: Brier = Reliability - Resolution + Uncertainty."""
    n = len(y_true)
    obar = float(np.mean(y_true))
    unc = obar * (1.0 - obar)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rel, res = 0.0, 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < (bins[i + 1] if i < n_bins - 1 else 1.01))
        nk = int(np.sum(m))
        if nk > 0:
            fk = float(np.mean(y_prob[m]))
            ok = float(np.mean(y_true[m]))
            rel += (nk / n) * (fk - ok) ** 2
            res += (nk / n) * (ok - obar) ** 2
    return {
        "brier": float(np.mean((y_prob - y_true) ** 2)),
        "reliability": rel,
        "resolution": res,
        "uncertainty": unc,
    }


def compute_clingen_lr_thresholds(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Estimate smoothed Local Likelihood Ratios lr+(s) following Pejaver et al. (2022) AJHG.

    ClinGen posterior-odds thresholds (prior = 0.10 -> c = 1124):
      PP3_Supporting: LR+ >= 2.08 | PP3_Moderate: LR+ >= 4.33 | PP3_Strong: LR+ >= 18.7
      BP4_Supporting: LR+ <= 0.48 | BP4_Moderate: LR+ <= 0.23
    """
    grid = np.linspace(float(np.min(scores)), float(np.max(scores)), 400)
    pos_s = scores[y_true == 1]
    neg_s = scores[y_true == 0]
    hp, _ = np.histogram(pos_s, bins=grid, density=True)
    hn, _ = np.histogram(neg_s, bins=grid, density=True)
    mids = 0.5 * (grid[:-1] + grid[1:])
    hp_s = gaussian_filter1d(hp + 1e-6, sigma=8)
    hn_s = gaussian_filter1d(hn + 1e-6, sigma=8)
    hp_s /= np.trapezoid(hp_s, mids)
    hn_s /= np.trapezoid(hn_s, mids)
    lr_local = hp_s / hn_s

    def _first_ge(target: float) -> float:
        idx = np.where(lr_local >= target)[0]
        return float(mids[idx[0]]) if len(idx) else float("nan")

    def _last_le(target: float) -> float:
        idx = np.where(lr_local <= target)[0]
        return float(mids[idx[-1]]) if len(idx) else float("nan")

    th = {
        "PP3_Supporting_LR2.08": _first_ge(2.08),
        "PP3_Moderate_LR4.33": _first_ge(4.33),
        "PP3_Strong_LR18.7": _first_ge(18.7),
        "BP4_Supporting_LR0.48": _last_le(0.48),
        "BP4_Moderate_LR0.23": _last_le(0.23),
        "max_achieved_LR": float(np.max(lr_local)),
        "min_achieved_LR": float(np.min(lr_local)),
    }
    # Fraction of variants reaching actionable PP3 or BP4
    p_cut = th["PP3_Supporting_LR2.08"]
    b_cut = th["BP4_Supporting_LR0.48"]
    th["pct_reaching_PP3_Sup"] = round(100.0 * float(np.mean(scores >= p_cut)), 1) if not np.isnan(p_cut) else 0.0
    th["pct_reaching_BP4_Sup"] = round(100.0 * float(np.mean(scores <= b_cut)), 1) if not np.isnan(b_cut) else 0.0
    th["_mids"] = mids
    th["_lr"] = lr_local
    return th


def sens_at_spec(y_true: np.ndarray, scores: np.ndarray, target_spec: float = 0.95) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where((1.0 - fpr) >= target_spec)[0]
    return float(np.max(tpr[valid])) if len(valid) else 0.0


# ---------------------------------------------------------------------------
# 3. AlphaFold DB Per-Residue pLDDT Fetcher (244 proteins in 1.8k)
# ---------------------------------------------------------------------------
def fetch_alphafold_plddt(df18: pd.DataFrame, cache_path: Path) -> pd.Series:
    """Fetch per-residue pLDDT from AlphaFold EBI API (.pdb B-factor column) for 1.8k proteins."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, list[float]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    uids = sorted(df18["uniprot_id"].dropna().unique().tolist())
    missing = [u for u in uids if u not in cache]
    if missing:
        print(f"[AlphaFold] Fetching per-residue pLDDT for {len(missing)} canonical UniProt proteins ...")

        def _one(uid: str) -> tuple[str, list[float]]:
            try:
                r = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{uid}", timeout=15)
                if r.status_code != 200 or not r.json():
                    return uid, []
                entry = r.json()[0]
                pdb_url = entry.get("pdbUrl")
                if not pdb_url:
                    return uid, []
                pr = requests.get(pdb_url, timeout=20)
                if pr.status_code != 200:
                    return uid, []
                res_b: dict[int, float] = {}
                for line in pr.text.splitlines():
                    if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                        rnum = int(line[22:26].strip())
                        bfac = float(line[60:66].strip())
                        res_b[rnum] = bfac
                if not res_b:
                    return uid, []
                mx = max(res_b.keys())
                return uid, [res_b.get(i, -1.0) for i in range(1, mx + 1)]
            except Exception:
                return uid, []

        with ThreadPoolExecutor(max_workers=10) as pool:
            for uid, arr in tqdm(pool.map(_one, missing), total=len(missing), desc="AlphaFold pLDDT"):
                cache[uid] = arr
        cache_path.write_text(json.dumps(cache), encoding="utf-8")

    vals = []
    for r in df18.itertuples(index=False):
        arr = cache.get(r.uniprot_id, [])
        pos0 = int(r.prot_pos) - 1
        if 0 <= pos0 < len(arr) and arr[pos0] >= 0:
            vals.append(float(arr[pos0]))
        else:
            vals.append(np.nan)
    return pd.Series(vals, index=df18.index, name="af_plddt")


# ---------------------------------------------------------------------------
# 4. Synonymous ClinVar Shortcut Control
# ---------------------------------------------------------------------------
def run_synonymous_shortcut_control(raw_clinvar_gz: Path, seq_cache: Path) -> dict[str, float]:
    """Extract >=2-star ClinVar GRCh38 synonymous SNVs and quantify length/position shortcut signal."""
    if not raw_clinvar_gz.exists():
        return {}
    syn_re_eq = re.compile(r"\(p\.[A-Z][a-z]{2}(\d+)=\)")
    syn_re_same = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)\1\)")
    usecols = ["Type", "Name", "GeneSymbol", "ClinicalSignificance", "Assembly", "ReviewStatus"]
    stars_map = {
        "practice guideline": 4,
        "reviewed by expert panel": 3,
        "criteria provided, multiple submitters, no conflicts": 2,
    }
    chunks = []
    for ch in pd.read_csv(raw_clinvar_gz, sep="\t", compression="gzip", usecols=lambda c: c in usecols, dtype=str, chunksize=300_000, low_memory=False):
        s = ch[(ch["Assembly"] == "GRCh38") & (ch["Type"] == "single nucleotide variant")].copy()
        if s.empty:
            continue
        st = s["ReviewStatus"].str.strip().str.lower().map(stars_map).fillna(0)
        s = s[st >= 2]
        if s.empty:
            continue
        m1 = s["Name"].str.extract(syn_re_eq)[0]
        m2 = s["Name"].str.extract(syn_re_same)[1]
        pos = m1.fillna(m2)
        s = s[pos.notna()].copy()
        if s.empty:
            continue
        s["prot_pos"] = pos[pos.notna()].astype(int)
        cs = s["ClinicalSignificance"].str.strip().str.lower()
        is_p = cs.isin({"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"})
        is_b = cs.isin({"benign", "likely benign", "benign/likely benign"})
        s = s[is_p | is_b].copy()
        s["label"] = is_p[is_p | is_b].astype(int)
        chunks.append(s[["GeneSymbol", "prot_pos", "label"]])

    if not chunks:
        return {}
    syn = pd.concat(chunks, ignore_index=True).drop_duplicates()
    seq_df = pd.read_parquet(seq_cache)
    syn = syn.merge(seq_df[["GeneSymbol", "seq_len"]], on="GeneSymbol", how="inner")
    syn = syn[(syn["prot_pos"] >= 1) & (syn["prot_pos"] <= syn["seq_len"])].reset_index(drop=True)
    n_p = int((syn["label"] == 1).sum())
    n_b = int((syn["label"] == 0).sum())
    if n_p < 15 or n_b < 50:
        return {"n_syn": int(len(syn)), "n_pathogenic": n_p, "n_benign": n_b}

    syn["log_seq_len"] = np.log1p(syn["seq_len"].astype(float))
    syn["rel_prot_pos"] = syn["prot_pos"].astype(float) / syn["seq_len"].astype(float)
    X_sc = syn[["log_seq_len", "rel_prot_pos"]].to_numpy(dtype=np.float32)
    y_s = syn["label"].to_numpy(dtype=int)
    oof_sc, _ = run_grouped_cv(X_sc, y_s, syn["GeneSymbol"].to_numpy(), model_kind="logistic_l2", n_splits=5, seed=42)
    return {
        "n_synonymous_verified_genes": int(len(syn)),
        "n_pathogenic_splice_syn": n_p,
        "n_benign_syn": n_b,
        "algebraic_esm2_llr_auc": 0.5000,
        "length_pos_shortcut_lgo_auc_on_synonymous": float(roc_auc_score(y_s, oof_sc)),
    }


def main() -> None:
    root = Path(".").resolve()
    met_dir = root / "results/metrics"
    fig_dir = root / "results/figures"
    proc_dir = root / "data/processed"

    df18 = pd.read_parquet(proc_dir / "clinvar_features_table.parquet")
    df10 = pd.read_parquet(proc_dir / "clinvar_10k_verified_homology.parquet")
    mv10 = pd.read_parquet(root / "data/external/myvariant_dbnsfp_10k.parquet")
    am10 = pd.read_parquet(root / "data/external/alphamissense_matched_10k.parquet")
    am18 = pd.read_parquet(root / "data/external/alphamissense_matched_1843.parquet")
    emb10 = dict(np.load(root / "data/embeddings/esm2_650m_10k_embeddings.npz", allow_pickle=True))
    emb18 = dict(np.load(root / "data/embeddings/esm2_650m_embeddings.npz", allow_pickle=True))

    df10 = df10.merge(am10[["variant_id", "am_score"]], on="variant_id", how="left")
    df10 = df10.merge(mv10, on="variant_id", how="left")
    df18 = df18.merge(am18[["variant_id", "am_score"]], on="variant_id", how="left")

    col_meta = json.loads((proc_dir / "feature_columns.json").read_text(encoding="utf-8"))
    phys_all = col_meta["phys_cols"]
    phys_clean = [c for c in phys_all if c not in {"log_seq_len", "rel_prot_pos"}]
    cons_cols = ["phyloP100way", "phastCons100way"]

    # --- 1. Pfam + 5-mer Superfamily Clusters ---
    all_uids = sorted(set(df10["uniprot_id"].tolist() + df18["uniprot_id"].tolist()))
    pfam_map = fetch_pfam_annotations(all_uids, proc_dir / "uniprot_pfam_domains.json")
    df10["superfamily_cluster"] = build_pfam_kmer_superfamilies(df10, pfam_map)

    y10 = df10["label"].to_numpy(dtype=int)
    sf10 = df10["superfamily_cluster"].to_numpy()
    plm_mut10 = np.hstack([
        emb10["llr_masked"].reshape(-1, 1),
        emb10["llr_wt"].reshape(-1, 1),
        emb10["prob_mut_masked"].reshape(-1, 1),
    ]).astype(np.float32)
    plm_all10 = np.hstack([
        plm_mut10,
        emb10["entropy_wt"].reshape(-1, 1),
        emb10["prob_wt_masked"].reshape(-1, 1),
    ]).astype(np.float32)
    X10_mut_clean = np.hstack([plm_mut10, df10[phys_clean].to_numpy(dtype=np.float32), df10[cons_cols].to_numpy(dtype=np.float32)])
    X10_all_full = np.hstack([plm_all10, df10[phys_all].to_numpy(dtype=np.float32), df10[cons_cols].to_numpy(dtype=np.float32)])
    X10_phys_cons = np.hstack([df10[phys_clean].to_numpy(dtype=np.float32), df10[cons_cols].to_numpy(dtype=np.float32)])

    oof10_mut_sf, _ = run_grouped_cv(X10_mut_clean, y10, sf10, model_kind="logistic_l2", n_splits=5, seed=42)
    oof10_mut_lgbm_sf, _ = run_grouped_cv(X10_mut_clean, y10, sf10, model_kind="lgbm", n_splits=5, seed=42, calibrate=True)
    oof10_full_lgbm_sf, _ = run_grouped_cv(X10_all_full, y10, sf10, model_kind="lgbm", n_splits=5, seed=42, calibrate=True)
    oof10_pc_sf, _ = run_grouped_cv(X10_phys_cons, y10, sf10, model_kind="logistic_l2", n_splits=5, seed=42)

    # --- 2. 100% Disjoint Confirmatory Check (Variant-disjoint AND Gene-disjoint from 1.8k) ---
    vars18 = set(df18["variant_id"])
    genes18 = set(df18["GeneSymbol"])
    m_vdis = (~df10["variant_id"].isin(vars18)).to_numpy()
    m_gdis = (~df10["GeneSymbol"].isin(genes18)).to_numpy()
    disjoint_summary = {
        "full_10k_n": int(len(df10)),
        "full_10k_pfam_superfamilies": int(df10["superfamily_cluster"].nunique()),
        "mut_clean_logreg_sf_auc": float(roc_auc_score(y10, oof10_mut_sf)),
        "mut_clean_lgbm_sf_auc": float(roc_auc_score(y10, oof10_mut_lgbm_sf)),
        "all_full_lgbm_sf_auc": float(roc_auc_score(y10, oof10_full_lgbm_sf)),
        "variant_disjoint_n": int(m_vdis.sum()),
        "variant_disjoint_mut_clean_auc": float(roc_auc_score(y10[m_vdis], oof10_mut_lgbm_sf[m_vdis])),
        "gene_disjoint_n": int(m_gdis.sum()),
        "gene_disjoint_genes": int(df10.loc[m_gdis, "GeneSymbol"].nunique()),
        "gene_disjoint_mut_clean_auc": float(roc_auc_score(y10[m_gdis], oof10_mut_lgbm_sf[m_gdis])),
    }
    (met_dir / "phase1_disjoint_and_pfam_superfamily.json").write_text(json.dumps(disjoint_summary, indent=2), encoding="utf-8")
    print("\n=== 1. Pfam+5mer Superfamily & Disjoint Confirmatory Audit ===")
    print(json.dumps(disjoint_summary, indent=2))

    # --- 3. Within-Gene ROC-AUC Distribution + Boxplot ---
    df10["oof_mut_clean"] = oof10_mut_lgbm_sf
    df10["oof_full"] = oof10_full_lgbm_sf
    df10["oof_pc"] = oof10_pc_sf
    df10["zs_llr"] = -emb10["llr_masked"].astype(np.float32)

    wg_rows = []
    for g, sub in df10.groupby("GeneSymbol"):
        sc = sub.dropna(subset=["am_score", "revel", "cadd_phred"])
        if (sc["label"] == 1).sum() >= 3 and (sc["label"] == 0).sum() >= 3:
            yt = sc["label"].to_numpy()
            wg_rows.append({
                "GeneSymbol": g,
                "n_variants": int(len(sc)),
                "n_pos": int((yt == 1).sum()),
                "n_neg": int((yt == 0).sum()),
                "REVEL": float(roc_auc_score(yt, sc["revel"])),
                "AlphaMissense": float(roc_auc_score(yt, sc["am_score"])),
                "pLM_MutClean_LGBM": float(roc_auc_score(yt, sc["oof_mut_clean"])),
                "ESM2_650M_ZS_LLR": float(roc_auc_score(yt, sc["zs_llr"])),
                "CADD": float(roc_auc_score(yt, sc["cadd_phred"])),
                "Phys_clean+Cons": float(roc_auc_score(yt, sc["oof_pc"])),
                "phyloP100way": float(roc_auc_score(yt, sc["phyloP100way"])),
            })
    wg_df = pd.DataFrame(wg_rows).sort_values("pLM_MutClean_LGBM", ascending=True).reset_index(drop=True)
    wg_df.to_csv(met_dir / "within_gene_auc_157genes.csv", index=False)
    print(f"\n=== 2. Within-Gene ROC-AUC Across {len(wg_df)} Genes (>=3 P & >=3 B) ===")
    for col in ["AlphaMissense", "REVEL", "pLM_MutClean_LGBM", "ESM2_650M_ZS_LLR", "CADD", "Phys_clean+Cons", "phyloP100way"]:
        print(f"  {col:20s}: mean={wg_df[col].mean():.4f} ± {wg_df[col].std():.4f} | median={wg_df[col].median():.4f}")
    print("  Lowest 5 genes for pLM_MutClean_LGBM:", wg_df[["GeneSymbol", "n_variants", "pLM_MutClean_LGBM", "AlphaMissense"]].head(5).to_dict(orient="records"))

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    cols_wg = ["AlphaMissense", "REVEL", "pLM_MutClean_LGBM", "CADD", "ESM2_650M_ZS_LLR", "Phys_clean+Cons", "phyloP100way"]
    bp = ax.boxplot([wg_df[c].values for c in cols_wg], tick_labels=cols_wg, patch_artist=True, showmeans=True)
    bcols = ["#111111", "#444444", "#1f77b4", "#8c8c8c", "#ff7f0e", "#aec7e8", "#c7c7c7"]
    for patch, c in zip(bp["boxes"], bcols):
        patch.set_facecolor(c)
        patch.set_alpha(0.78)
    ax.set_xticklabels(cols_wg, rotation=18, ha="right", fontsize=8.8)
    ax.set_ylabel(f"Within-Gene ROC-AUC (n = {len(wg_df)} genes, ≥3 P & ≥3 B)")
    ax.set_title("Within-Gene Variant Discrimination (Immune to Gene-Level Priors)")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(fig_dir / "within_gene_auc_boxplot.png")
    fig.savefig(fig_dir / "within_gene_auc_boxplot.pdf")
    plt.close(fig)

    # --- 4. MAF-Free gnomAD Rare-Variant Stratification + Separate Triage Ablation ---
    af = df10["gnomad_exome_af"]
    strata = [
        ("All (shared AM+REVEL)", df10["am_score"].notna() & df10["revel"].notna()),
        ("Absent in gnomAD", af.isna() & df10["am_score"].notna() & df10["revel"].notna()),
        ("Ultra-rare (0 < AF < 1e-4)", (af > 0) & (af < 1e-4) & df10["am_score"].notna() & df10["revel"].notna()),
        ("Rare (1e-4 <= AF < 1e-3)", (af >= 1e-4) & (af < 1e-3) & df10["am_score"].notna() & df10["revel"].notna()),
        ("Clinically rare (Absent or AF < 1e-3)", (af.isna() | (af < 1e-3)) & df10["am_score"].notna() & df10["revel"].notna()),
        ("Low/Common (AF >= 1e-3)", (af >= 1e-3) & df10["am_score"].notna() & df10["revel"].notna()),
    ]
    g_rows = []
    for sname, sm in strata:
        m = sm.to_numpy()
        if m.sum() < 30 or len(np.unique(y10[m])) < 2:
            continue
        g_rows.append({
            "stratum": sname,
            "n": int(m.sum()),
            "pct_pathogenic": round(100.0 * float(y10[m].mean()), 1),
            "AlphaMissense": float(roc_auc_score(y10[m], df10["am_score"].to_numpy()[m])),
            "REVEL": float(roc_auc_score(y10[m], df10["revel"].to_numpy()[m])),
            "pLM_MutClean_LGBM": float(roc_auc_score(y10[m], oof10_mut_lgbm_sf[m])),
            "ESM2_650M_ZS_LLR": float(roc_auc_score(y10[m], df10["zs_llr"].to_numpy()[m])),
            "Phys_clean+Cons": float(roc_auc_score(y10[m], oof10_pc_sf[m])),
        })
    gdf = pd.DataFrame(g_rows)
    gdf.to_csv(met_dir / "gnomad_frequency_stratified_10k.csv", index=False)
    print("\n=== 3. MAF-Free gnomAD Frequency-Stratified Benchmark (10k) ===")
    print(gdf.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    x = np.arange(len(gdf))
    w = 0.2
    for i, (col, col_c) in enumerate([("AlphaMissense", "#111111"), ("pLM_MutClean_LGBM", "#1f77b4"), ("ESM2_650M_ZS_LLR", "#ff7f0e"), ("Phys_clean+Cons", "#8c8c8c")]):
        ax.bar(x + (i - 1.5) * w, gdf[col], width=w, label=col, color=col_c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.stratum}\n(n={r.n}, {r.pct_pathogenic}% P)" for r in gdf.itertuples()], rotation=16, ha="right", fontsize=8.2)
    ax.set_ylim(0.50, 1.0)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("MAF-Free Performance Stratified by gnomAD Population Allele Frequency")
    ax.legend(loc="lower left", fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(fig_dir / "gnomad_frequency_stratified.png")
    fig.savefig(fig_dir / "gnomad_frequency_stratified.pdf")
    plt.close(fig)

    # --- 5. Dual-Criterion Prospective Benchmark (LastEvaluated >= 2024 AND Monotonic VariationID) ---
    vid_num = pd.to_numeric(df10["VariationID"], errors="coerce").to_numpy()
    eval_yr = pd.to_numeric(df10["eval_year"], errors="coerce").to_numpy()
    gkf_prosp = GroupKFold(n_splits=5)
    dual_prospective_results: dict[str, dict] = {}
    for label_cut, vid_cut in [
        ("post_2023_strict_VID_ge_2500000", 2_500_000),
        ("post_2022_broad_VID_ge_1700000", 1_700_000),
    ]:
        oof_prosp_lgbm = np.full(len(df10), np.nan, dtype=np.float64)
        oof_prosp_logreg = np.full(len(df10), np.nan, dtype=np.float64)
        for tr_idx, te_idx in gkf_prosp.split(X10_mut_clean, y10, groups=sf10):
            # Train strictly on pre-cutoff historical entries in disjoint training superfamilies
            tr_hist = tr_idx[vid_num[tr_idx] < vid_cut]
            # Test strictly on dual-criterion newly created and recently evaluated entries in held-out superfamilies
            te_new = te_idx[(eval_yr[te_idx] >= 2024) & (vid_num[te_idx] >= vid_cut)]
            if len(te_new) == 0 or len(np.unique(y10[tr_hist])) < 2:
                continue
            base_lgb = make_estimator("lgbm", seed=42)
            tr_groups = sf10[tr_hist]
            if len(np.unique(tr_groups)) >= 3:
                inner_cv = list(GroupKFold(n_splits=3).split(X10_mut_clean[tr_hist], y10[tr_hist], tr_groups))
                est_lgb = CalibratedClassifierCV(base_lgb, method="sigmoid", cv=inner_cv)
            else:
                est_lgb = CalibratedClassifierCV(base_lgb, method="sigmoid", cv=3)
            est_lgb.fit(X10_mut_clean[tr_hist], y10[tr_hist])
            oof_prosp_lgbm[te_new] = est_lgb.predict_proba(X10_mut_clean[te_new])[:, 1]

            est_lr = make_estimator("logistic_l2", seed=42)
            est_lr.fit(X10_mut_clean[tr_hist], y10[tr_hist])
            oof_prosp_logreg[te_new] = est_lr.predict_proba(X10_mut_clean[te_new])[:, 1]

        m_eval_all = np.isfinite(oof_prosp_lgbm)
        m_eval_shared = (
            m_eval_all
            & df10["am_score"].notna().to_numpy()
            & df10["revel"].notna().to_numpy()
            & df10["cadd_phred"].notna().to_numpy()
        )
        dual_prospective_results[label_cut] = {
            "criteria": f"eval_year >= 2024 AND VariationID >= {vid_cut:,} (out-of-superfamily, trained strictly on VariationID < {vid_cut:,})",
            "variation_id_cutoff": int(vid_cut),
            "n_prospective_all": int(m_eval_all.sum()),
            "n_prospective_superfamilies": int(pd.Series(sf10[m_eval_all]).nunique()),
            "pLM_MutClean_LGBM_all_AUC": float(roc_auc_score(y10[m_eval_all], oof_prosp_lgbm[m_eval_all])),
            "pLM_MutClean_LogReg_all_AUC": float(roc_auc_score(y10[m_eval_all], oof_prosp_logreg[m_eval_all])),
            "ESM2_650M_ZS_LLR_all_AUC": float(roc_auc_score(y10[m_eval_all], df10["zs_llr"].to_numpy()[m_eval_all])),
            "n_prospective_shared_SOTA": int(m_eval_shared.sum()),
            "pct_pathogenic_shared": round(100.0 * float(y10[m_eval_shared].mean()), 1),
            "shared_AlphaMissense_AUC": float(roc_auc_score(y10[m_eval_shared], df10["am_score"].to_numpy()[m_eval_shared])),
            "shared_REVEL_AUC": float(roc_auc_score(y10[m_eval_shared], df10["revel"].to_numpy()[m_eval_shared])),
            "shared_pLM_MutClean_LGBM_AUC": float(roc_auc_score(y10[m_eval_shared], oof_prosp_lgbm[m_eval_shared])),
            "shared_pLM_MutClean_LogReg_AUC": float(roc_auc_score(y10[m_eval_shared], oof_prosp_logreg[m_eval_shared])),
            "shared_ESM2_650M_ZS_LLR_AUC": float(roc_auc_score(y10[m_eval_shared], df10["zs_llr"].to_numpy()[m_eval_shared])),
            "shared_CADD_AUC": float(roc_auc_score(y10[m_eval_shared], df10["cadd_phred"].to_numpy()[m_eval_shared])),
        }
    (met_dir / "clinvar10k_dual_temporal_prospective.json").write_text(
        json.dumps(dual_prospective_results, indent=2), encoding="utf-8"
    )
    print("\n=== 4. Dual-Criterion Prospective Benchmark (LastEvaluated>=2024 & VariationID Post-2023, Unseen Superfamilies) ===")
    print(json.dumps(dual_prospective_results, indent=2))

    # --- 6. Conservation Track Ablation + 5-Seed Stability + Negative Controls + TreeSHAP ---
    cons_abl = []
    for cname, Xc in [
        ("phyloP100way_only", df10[["phyloP100way"]].to_numpy(dtype=np.float32)),
        ("phastCons100way_only", df10[["phastCons100way"]].to_numpy(dtype=np.float32)),
        ("phyloP+phastCons", df10[cons_cols].to_numpy(dtype=np.float32)),
        ("pLM_mut+Phys_clean (NO Cons)", np.hstack([plm_mut10, df10[phys_clean].to_numpy(dtype=np.float32)])),
        ("pLM_mut+Phys_clean+phyloP", np.hstack([plm_mut10, df10[phys_clean].to_numpy(dtype=np.float32), df10[["phyloP100way"]].to_numpy(dtype=np.float32)])),
        ("pLM_mut+Phys_clean+phastCons", np.hstack([plm_mut10, df10[phys_clean].to_numpy(dtype=np.float32), df10[["phastCons100way"]].to_numpy(dtype=np.float32)])),
        ("pLM_mut+Phys_clean+BothCons", X10_mut_clean),
    ]:
        oc, _ = run_grouped_cv(Xc, y10, sf10, model_kind="logistic_l2", n_splits=5, seed=42)
        mc = compute_metrics(y10, oc)
        mc["experiment"] = cname
        cons_abl.append(mc)
    pd.DataFrame(cons_abl).to_csv(met_dir / "conservation_track_ablation_10k.csv", index=False)

    # 5-seed stability (randomizing fold assignment via shuffled group labels + model seed)
    seed_rows = []
    uniq_sf = np.unique(sf10)
    for s in [42, 123, 456, 789, 999]:
        rng = np.random.default_rng(s)
        # Permute superfamily IDs so GroupKFold creates distinct balanced 5-fold partitions
        perm_map = dict(zip(uniq_sf, rng.permutation(uniq_sf)))
        sf_perm = np.array([perm_map[g] for g in sf10])
        o_lr, _ = run_grouped_cv(X10_mut_clean, y10, sf_perm, model_kind="logistic_l2", n_splits=5, seed=s)
        o_lgb, _ = run_grouped_cv(X10_mut_clean, y10, sf_perm, model_kind="lgbm", n_splits=5, seed=s, calibrate=True)
        seed_rows.append({
            "seed": s,
            "mut_clean_logreg_auc": float(roc_auc_score(y10, o_lr)),
            "mut_clean_lgbm_auc": float(roc_auc_score(y10, o_lgb)),
            "mut_clean_lgbm_ece": compute_metrics(y10, o_lgb)["ece"],
        })
    sdf = pd.DataFrame(seed_rows)
    sdf.to_csv(met_dir / "multi_seed_stability_10k.csv", index=False)
    print("\n=== 5. Multi-Seed Stability (5 Seeds, Pfam+5mer Superfamily CV) ===")
    print(sdf.describe().loc[["mean", "std"]].to_string())

    # Negative Controls: (A) Within-gene label permutation + (B) ClinVar synonymous shortcut audit
    rng = np.random.default_rng(42)
    y_perm = y10.copy()
    for g in np.unique(df10["GeneSymbol"]):
        idx = np.where(df10["GeneSymbol"].to_numpy() == g)[0]
        if len(idx) > 1:
            y_perm[idx] = rng.permutation(y_perm[idx])
    oof_perm, _ = run_grouped_cv(X10_mut_clean, y_perm, sf10, model_kind="logistic_l2", n_splits=5, seed=42)
    syn_ctrl = run_synonymous_shortcut_control(root / "data/raw/variant_summary.txt.gz", proc_dir / "uniprot_sequences.parquet")
    neg_ctrl = {
        "within_gene_permuted_labels_mut_clean_auc": float(roc_auc_score(y_perm, oof_perm)),
        "within_gene_permuted_labels_zs_llr_auc": float(roc_auc_score(y_perm, df10["zs_llr"].to_numpy())),
        "synonymous_clinvar_control": syn_ctrl,
    }
    (met_dir / "negative_controls_audit.json").write_text(json.dumps(neg_ctrl, indent=2), encoding="utf-8")
    print("\n=== 6. Negative Controls Audit ===")
    print(json.dumps(neg_ctrl, indent=2))

    # TreeSHAP on LightGBM (shortcut-free feature names)
    import shap

    feat_names = ["llr_masked", "llr_wt", "prob_mut_masked"] + phys_clean + cons_cols
    X_imp = SimpleImputer(strategy="median").fit_transform(X10_mut_clean)
    lgb_full = LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15, max_depth=4, min_child_samples=20, reg_alpha=1.0, reg_lambda=2.0, random_state=42, verbose=-1)
    lgb_full.fit(X_imp, y10)
    explainer = shap.TreeExplainer(lgb_full)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sv = explainer.shap_values(X_imp)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    shap_df = pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs_shap}).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(met_dir / "treeshap_importance_10k.csv", index=False)

    top_s = shap_df.head(12).sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.barh(top_s["feature"], top_s["mean_abs_shap"], color="#1f77b4", alpha=0.9)
    ax.set_xlabel("Mean |TreeSHAP Value| (Log-Odds Impact, n = 10,000)")
    ax.set_title("Shortcut-Free Feature Attribution (ESM-2 650M + Clean Phys + Cons)")
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(fig_dir / "shap_summary_10k.png")
    fig.savefig(fig_dir / "shap_summary_10k.pdf")
    plt.close(fig)

    # --- 7. Clinical Utility: Decision Curve, Sens@95/99% Spec, Brier Decomp, ACMG PP3/BP4 ---
    m_am = df10["am_score"].notna().to_numpy() & df10["revel"].notna().to_numpy()
    yc = y10[m_am]
    brier_dec = brier_decomposition(yc, oof10_mut_lgbm_sf[m_am])
    lr_mine = compute_clingen_lr_thresholds(yc, oof10_mut_lgbm_sf[m_am])
    lr_am = compute_clingen_lr_thresholds(yc, df10["am_score"].to_numpy()[m_am])

    clin_table = {
        "n_evaluated": int(m_am.sum()),
        "brier_decomposition_pLM_MutClean_LGBM": brier_dec,
        "pLM_MutClean_sens_at_95spec": sens_at_spec(yc, oof10_mut_lgbm_sf[m_am], 0.95),
        "pLM_MutClean_sens_at_99spec": sens_at_spec(yc, oof10_mut_lgbm_sf[m_am], 0.99),
        "AlphaMissense_sens_at_95spec": sens_at_spec(yc, df10["am_score"].to_numpy()[m_am], 0.95),
        "AlphaMissense_sens_at_99spec": sens_at_spec(yc, df10["am_score"].to_numpy()[m_am], 0.99),
        "clingen_PP3_BP4_pLM_MutClean": {k: v for k, v in lr_mine.items() if not k.startswith("_")},
        "clingen_PP3_BP4_AlphaMissense": {k: v for k, v in lr_am.items() if not k.startswith("_")},
    }
    (met_dir / "clinical_utility_acmg_pp3_bp4.json").write_text(json.dumps(clin_table, indent=2), encoding="utf-8")
    print("\n=== 7. Clinical Utility & ClinGen ACMG/AMP PP3/BP4 Calibration ===")
    print(json.dumps(clin_table, indent=2))

    # Operational ClinGen ACMG/AMP Evidence Tier Table (full cohort n=9,294 AND clinically rare AF<1e-3 n=7,463)
    cg_thresh = ClinGenThresholds(
        pp3_supporting=float(lr_mine["PP3_Supporting_LR2.08"]),
        pp3_moderate=float(lr_mine["PP3_Moderate_LR4.33"]),
        pp3_strong=float(lr_mine["PP3_Strong_LR18.7"]),
        bp4_supporting=float(lr_mine["BP4_Supporting_LR0.48"]),
        bp4_moderate=float(lr_mine["BP4_Moderate_LR0.23"]),
    )
    tier_full = summarize_acmg_tiers(yc, oof10_mut_lgbm_sf[m_am], thresholds=cg_thresh)
    tier_full.insert(0, "cohort_scope", f"All shared ClinVar-10k (n={int(m_am.sum()):,})")
    m_rare_clin = m_am & (df10["gnomad_exome_af"].isna() | (df10["gnomad_exome_af"] < 1e-3)).to_numpy()
    tier_rare = summarize_acmg_tiers(y10[m_rare_clin], oof10_mut_lgbm_sf[m_rare_clin], thresholds=cg_thresh)
    tier_rare.insert(0, "cohort_scope", f"Clinically rare / absent AF<1e-3 (n={int(m_rare_clin.sum()):,})")
    tier_op_df = pd.concat([tier_full, tier_rare], ignore_index=True)
    tier_op_df.to_csv(met_dir / "clingen_acmg_tier_operational_table.csv", index=False)
    print("\n=== 7B. Operational ClinGen ACMG/AMP PP3/BP4 Tier Lookup Table ===")
    print(tier_op_df.to_string(index=False))

    # Multi-panel Figure: Decision Curve (Left) + ClinGen Local LR+ Curve (Right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    thresholds = np.linspace(0.02, 0.95, 94)
    prev = float(yc.mean())
    ax1.plot(thresholds, np.zeros_like(thresholds), "k--", lw=1.2, label="Classify none")
    ax1.plot(thresholds, prev - (1.0 - prev) * (thresholds / (1.0 - thresholds)), "k:", lw=1.2, label="Classify all pathogenic")
    for lbl, pr, col in [
        ("AlphaMissense", df10["am_score"].to_numpy()[m_am], "#111111"),
        ("pLM-ClinVarProbe (mut+clean LGBM)", oof10_mut_lgbm_sf[m_am], "#1f77b4"),
        ("Phys_clean + Cons (no pLM)", oof10_pc_sf[m_am], "#8c8c8c"),
    ]:
        nb = []
        for t in thresholds:
            yp_t = (pr >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(yc, yp_t).ravel()
            nb.append((tp / len(yc)) - (fp / len(yc)) * (t / (1.0 - t)))
        ax1.plot(thresholds, nb, label=lbl, color=col, lw=2.0)
    ax1.set_ylim(-0.05, prev + 0.05)
    ax1.set_xlabel("Clinical Probability Threshold")
    ax1.set_ylabel("Net Benefit")
    ax1.set_title(f"Decision Curve Analysis (n = {len(yc):,})")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.plot(lr_mine["_mids"], lr_mine["_lr"], color="#1f77b4", lw=2.2, label="pLM-ClinVarProbe (mut+clean)")
    for y_lr, lbl_lr, col_lr in [
        (18.7, "PP3_Strong (LR+ ≥ 18.7)", "#d62728"),
        (4.33, "PP3_Moderate (LR+ ≥ 4.33)", "#ff7f0e"),
        (2.08, "PP3_Supporting (LR+ ≥ 2.08)", "#2ca02c"),
        (0.48, "BP4_Supporting (LR+ ≤ 0.48)", "#9467bd"),
        (0.23, "BP4_Moderate (LR+ ≤ 0.23)", "#17becf"),
    ]:
        ax2.axhline(y_lr, color=col_lr, ls="--", lw=1.2, label=lbl_lr)
    ax2.set_yscale("log")
    ax2.set_xlabel("Calibrated Pathogenicity Probability")
    ax2.set_ylabel("Local Likelihood Ratio LR+(s) (log scale)")
    ax2.set_title("ClinGen ACMG/AMP PP3/BP4 Evidence Calibration")
    ax2.legend(loc="upper left", fontsize=7.5)
    ax2.grid(alpha=0.25)
    fig.savefig(fig_dir / "clinical_decision_and_pp3.png")
    fig.savefig(fig_dir / "clinical_decision_and_pp3.pdf")
    plt.close(fig)

    # --- 8. AlphaFold DB Per-Residue pLDDT Structural Disorder (IDP) Stratification on 1.8k ---
    df18["af_plddt"] = fetch_alphafold_plddt(df18, proc_dir / "alphafold_plddt_244_cache.json")
    y18 = df18["label"].to_numpy(dtype=int)
    g18 = df18["GeneSymbol"].to_numpy()
    sc18_mut = np.hstack([
        emb18["llr_masked"].reshape(-1, 1),
        emb18["llr_wt"].reshape(-1, 1),
        emb18["l2_norm"].reshape(-1, 1),
        emb18["cos_dist"].reshape(-1, 1),
        emb18["prob_mut_masked"].reshape(-1, 1),
    ]).astype(np.float32)
    X18_mut = np.hstack([sc18_mut, df18[phys_clean].to_numpy(dtype=np.float32), df18[cons_cols].to_numpy(dtype=np.float32)])
    oof18_mut, _ = run_grouped_cv(X18_mut, y18, g18, model_kind="logistic_l2", n_splits=5, seed=42)
    zs18 = -emb18["llr_masked"].astype(np.float32)

    plddt = df18["af_plddt"]
    am_ok18 = df18["am_score"].notna() & plddt.notna()
    p_strata = [
        ("Disordered / IDP (pLDDT < 50)", am_ok18 & (plddt < 50)),
        ("Low/Flexible (pLDDT < 70)", am_ok18 & (plddt < 70)),
        ("Confident (70 <= pLDDT < 90)", am_ok18 & (plddt >= 70) & (plddt < 90)),
        ("Structured Core (pLDDT >= 90)", am_ok18 & (plddt >= 90)),
        ("All AlphaFold-mapped", am_ok18),
    ]
    p_rows = []
    for sname, sm in p_strata:
        m = sm.to_numpy()
        if m.sum() < 20 or len(np.unique(y18[m])) < 2:
            continue
        p_rows.append({
            "structural_regime": sname,
            "n": int(m.sum()),
            "pct_pathogenic": round(100.0 * float(y18[m].mean()), 1),
            "AlphaMissense": float(roc_auc_score(y18[m], df18["am_score"].to_numpy()[m])),
            "pLM_MutClean_650M": float(roc_auc_score(y18[m], oof18_mut[m])),
            "ESM2_650M_ZS_LLR": float(roc_auc_score(y18[m], zs18[m])),
        })
    pdf_out = pd.DataFrame(p_rows)
    pdf_out.to_csv(met_dir / "alphafold_plddt_disorder_stratification.csv", index=False)
    print("\n=== 8. AlphaFold pLDDT Structural Disorder (IDP) Stratification (1.8k) ===")
    print(pdf_out.to_string(index=False))

    if not pdf_out.empty:
        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        x = np.arange(len(pdf_out))
        w = 0.25
        for i, (col, cc) in enumerate([("AlphaMissense", "#111111"), ("pLM_MutClean_650M", "#1f77b4"), ("ESM2_650M_ZS_LLR", "#ff7f0e")]):
            ax.bar(x + (i - 1) * w, pdf_out[col], width=w, label=col, color=cc, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.structural_regime}\n(n={r.n}, {r.pct_pathogenic}% P)" for r in pdf_out.itertuples()], rotation=14, ha="right", fontsize=8.4)
        ax.set_ylim(0.70, 1.0)
        ax.set_ylabel("ROC-AUC")
        ax.set_title("Performance Across Structural Order & Intrinsically Disordered Regions (AlphaFold pLDDT)")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(fig_dir / "alphafold_plddt_stratification.png")
        fig.savefig(fig_dir / "alphafold_plddt_stratification.pdf")
        plt.close(fig)

    print("\n[Clinical Validation] Saved all tables and figures.")


if __name__ == "__main__":
    main()
