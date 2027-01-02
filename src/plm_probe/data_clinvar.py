"""Download, audit, and curate ClinVar GRCh38 missense variants."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}

REVIEW_STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, conflicting interpretations": 1,
    "criteria provided, single submitter": 1,
    "no assertion for the individual variant": 0,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "no classification for the individual variant": 0,
    "no classification for the single variant": 0,
}

# Match standard HGVS protein missense in ClinVar Name column, e.g. "(p.Arg123Cys)"
MISSENSE_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")


def download_clinvar(url: str, dest: Path) -> Path:
    """Download ClinVar variant_summary.txt.gz if not cached locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"[ClinVar] Using cached file: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    print(f"[ClinVar] Downloading {url} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="ClinVar") as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    return dest


def _map_clinsig_category(val: str) -> str:
    if not isinstance(val, str):
        return "other"
    s = val.strip().lower()
    if s in {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}:
        return "pathogenic"
    if s in {"benign", "likely benign", "benign/likely benign"}:
        return "benign"
    if "uncertain significance" in s:
        return "vus"
    if "conflicting" in s:
        return "conflicting"
    return "other"


def _parse_year(val: str) -> float:
    if not isinstance(val, str) or val.strip() in {"", "-"}:
        return np.nan
    m = re.search(r"(19|20)\d{2}", val)
    return float(m.group(0)) if m else np.nan


def curate_clinvar(
    raw_path: Path,
    out_dir: Path,
    assembly: str = "GRCh38",
    min_stars: int = 2,
    max_variants_local: int | None = 2000,
    max_genes_local: int | None = 250,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Parse ClinVar, compute exact empirical VUS/class stats, and save curated datasets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    usecols = [
        "#AlleleID", "Type", "Name", "GeneSymbol", "ClinicalSignificance",
        "LastEvaluated", "Assembly", "Chromosome", "Start", "Stop",
        "ReferenceAlleleVCF", "AlternateAlleleVCF", "ReviewStatus",
        "VariationID",
    ]

    print("[ClinVar] Reading variant_summary.txt.gz in chunks ...")
    total_assembly_snv = 0
    total_missense = 0
    missense_cat_counts: dict[str, int] = {"pathogenic": 0, "benign": 0, "vus": 0, "conflicting": 0, "other": 0}
    filtered_chunks: list[pd.DataFrame] = []

    reader = pd.read_csv(
        raw_path,
        sep="\t",
        compression="gzip",
        usecols=lambda c: c in usecols,
        dtype=str,
        chunksize=250_000,
        low_memory=False,
    )

    for chunk in tqdm(reader, desc="Filtering ClinVar chunks"):
        sub = chunk[(chunk["Assembly"] == assembly) & (chunk["Type"] == "single nucleotide variant")].copy()
        if sub.empty:
            continue
        total_assembly_snv += len(sub)

        # Extract missense HGVS from Name
        extracted = sub["Name"].str.extract(MISSENSE_RE)
        valid_mask = extracted[0].isin(AA3_TO_1) & extracted[2].isin(AA3_TO_1) & (extracted[0] != extracted[2])
        sub = sub[valid_mask].copy()
        if sub.empty:
            continue

        extracted = extracted[valid_mask]
        sub["wt_aa"] = extracted[0].map(AA3_TO_1)
        sub["prot_pos"] = extracted[1].astype(int)
        sub["mut_aa"] = extracted[2].map(AA3_TO_1)

        total_missense += len(sub)
        cats = sub["ClinicalSignificance"].map(_map_clinsig_category)
        for k, v in cats.value_counts().items():
            missense_cat_counts[k] = missense_cat_counts.get(k, 0) + int(v)

        sub["clinsig_cat"] = cats
        sub["review_stars"] = sub["ReviewStatus"].str.strip().str.lower().map(REVIEW_STARS).fillna(0).astype(int)

        keep = (
            sub["clinsig_cat"].isin(["pathogenic", "benign"])
            & (sub["review_stars"] >= min_stars)
            & sub["GeneSymbol"].notna()
            & (sub["GeneSymbol"] != "-")
            & (~sub["GeneSymbol"].str.contains(";", na=False))
            & sub["Chromosome"].isin([str(i) for i in range(1, 23)] + ["X", "Y"])
        )
        kept = sub[keep].copy()
        if not kept.empty:
            kept["label"] = (kept["clinsig_cat"] == "pathogenic").astype(int)
            kept["eval_year"] = kept["LastEvaluated"].map(_parse_year)
            kept["pos_hg38"] = pd.to_numeric(kept["Start"], errors="coerce")
            filtered_chunks.append(
                kept[[
                    "VariationID", "GeneSymbol", "Chromosome", "pos_hg38",
                    "ReferenceAlleleVCF", "AlternateAlleleVCF",
                    "wt_aa", "prot_pos", "mut_aa", "label",
                    "ClinicalSignificance", "ReviewStatus", "review_stars",
                    "eval_year", "Name",
                ]]
            )

    if not filtered_chunks:
        raise RuntimeError("No ClinVar missense variants passed filtering.")

    full_df = pd.concat(filtered_chunks, ignore_index=True)
    # Deduplicate per protein variant keeping highest review stars then latest year
    full_df = (
        full_df.sort_values(["review_stars", "eval_year"], ascending=[False, False], na_position="last")
        .drop_duplicates(subset=["GeneSymbol", "wt_aa", "prot_pos", "mut_aa"], keep="first")
        .reset_index(drop=True)
    )
    full_df["variant_id"] = (
        full_df["GeneSymbol"] + "_" + full_df["wt_aa"] + full_df["prot_pos"].astype(str) + full_df["mut_aa"]
    )

    stats = {
        "assembly": assembly,
        "total_assembly_snvs": int(total_assembly_snv),
        "total_missense_snvs": int(total_missense),
        "missense_category_counts": missense_cat_counts,
        "missense_vus_pct": round(100.0 * missense_cat_counts["vus"] / max(total_missense, 1), 2),
        "missense_conflicting_pct": round(100.0 * missense_cat_counts["conflicting"] / max(total_missense, 1), 2),
        "missense_vus_or_conflicting_pct": round(
            100.0 * (missense_cat_counts["vus"] + missense_cat_counts["conflicting"]) / max(total_missense, 1), 2
        ),
        "curated_min_stars": int(min_stars),
        "curated_total_variants": int(len(full_df)),
        "curated_pathogenic": int((full_df["label"] == 1).sum()),
        "curated_benign": int((full_df["label"] == 0).sum()),
        "curated_unique_genes": int(full_df["GeneSymbol"].nunique()),
        "curated_temporal_2024_plus": int((full_df["eval_year"] >= 2024).sum()),
    }

    full_path = out_dir / "clinvar_missense_full.parquet"
    full_df.to_parquet(full_path, index=False)
    stats_path = out_dir / "clinvar_empirical_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[ClinVar] Saved full curated dataset: {full_path} ({len(full_df):,} variants, {stats['curated_unique_genes']:,} genes)")
    print(f"[ClinVar] Empirical VUS%: {stats['missense_vus_pct']}% | VUS+Conflicting%: {stats['missense_vus_or_conflicting_pct']}%")

    # Create balanced stratified gene-aware subset for local CPU ESM-2 runs
    rng = np.random.default_rng(random_seed)
    bench_df = full_df.copy()
    if max_genes_local is not None and bench_df["GeneSymbol"].nunique() > max_genes_local:
        # Prefer genes that have BOTH pathogenic and benign variants (minimizes gene-prior confounding)
        gene_stats = bench_df.groupby("GeneSymbol").agg(
            n_total=("label", "size"),
            n_pos=("label", "sum"),
            n_neg=("label", lambda s: int((s == 0).sum())),
        )
        mixed_genes = gene_stats[(gene_stats["n_pos"] >= 1) & (gene_stats["n_neg"] >= 1)].sort_values(
            "n_total", ascending=False
        )
        selected_genes = list(mixed_genes.index[:max_genes_local])
        if len(selected_genes) < max_genes_local:
            remaining = [g for g in gene_stats.sort_values("n_total", ascending=False).index if g not in selected_genes]
            selected_genes.extend(remaining[: max_genes_local - len(selected_genes)])
        bench_df = bench_df[bench_df["GeneSymbol"].isin(selected_genes)].copy()

    if max_variants_local is not None and len(bench_df) > max_variants_local:
        half = max_variants_local // 2
        pos = bench_df[bench_df["label"] == 1]
        neg = bench_df[bench_df["label"] == 0]
        n_pos = min(half, len(pos))
        n_neg = min(max_variants_local - n_pos, len(neg))
        pos_s = pos.sample(n=n_pos, random_state=random_seed)
        neg_s = neg.sample(n=n_neg, random_state=random_seed)
        bench_df = pd.concat([pos_s, neg_s], ignore_index=True).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    bench_path = out_dir / "clinvar_benchmark_subset.parquet"
    bench_df.to_parquet(bench_path, index=False)
    print(f"[ClinVar] Saved benchmark subset: {bench_path} ({len(bench_df):,} variants, {bench_df['GeneSymbol'].nunique()} genes, "
          f"P={(bench_df['label']==1).sum()}, B={(bench_df['label']==0).sum()})")

    stats["subset_total"] = int(len(bench_df))
    stats["subset_genes"] = int(bench_df["GeneSymbol"].nunique())
    stats["subset_pathogenic"] = int((bench_df["label"] == 1).sum())
    stats["subset_benign"] = int((bench_df["label"] == 0).sum())
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
