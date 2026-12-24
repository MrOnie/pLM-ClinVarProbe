"""Fetch canonical human UniProtKB protein sequences and verify variant WT residue match."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"


def fetch_uniprot_sequences(
    genes: list[str],
    cache_path: Path,
    batch_size: int = 40,
) -> pd.DataFrame:
    """Fetch reviewed canonical human sequences for HGNC gene symbols with disk caching."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict] = {}
    if cache_path.exists():
        cdf = pd.read_parquet(cache_path)
        for row in cdf.to_dict(orient="records"):
            cached[row["GeneSymbol"]] = row

    missing = [g for g in sorted(set(genes)) if g not in cached]
    if missing:
        print(f"[UniProt] Fetching {len(missing)} canonical human sequences (cached: {len(cached)}) ...")
        session = requests.Session()
        for i in tqdm(range(0, len(missing), batch_size), desc="UniProt batches"):
            batch = missing[i : i + batch_size]
            gene_clause = " OR ".join(f"gene_exact:{g}" for g in batch)
            query = f"(organism_id:9606) AND (reviewed:true) AND ({gene_clause})"
            params = {
                "query": query,
                "fields": "accession,gene_primary,length,sequence,protein_name",
                "format": "json",
                "size": 500,
            }
            try:
                r = session.get(UNIPROT_SEARCH_URL, params=params, timeout=30)
                r.raise_for_status()
                results = r.json().get("results", [])
                for entry in results:
                    genes_info = entry.get("genes", [])
                    if not genes_info:
                        continue
                    gname = genes_info[0].get("geneName", {}).get("value")
                    if not gname:
                        continue
                    seq = entry.get("sequence", {}).get("value", "")
                    acc = entry.get("primaryAccession", "")
                    # Prefer first/longest reviewed entry per gene
                    if gname not in cached or len(seq) > len(cached[gname].get("sequence", "")):
                        cached[gname] = {
                            "GeneSymbol": gname,
                            "uniprot_id": acc,
                            "seq_len": len(seq),
                            "sequence": seq,
                        }
            except Exception as exc:
                print(f"[UniProt] Warning on batch {i}: {exc}")
            time.sleep(0.2)

        out_df = pd.DataFrame(list(cached.values()))
        if not out_df.empty:
            out_df.to_parquet(cache_path, index=False)
    else:
        print(f"[UniProt] All {len(genes)} gene sequences loaded from cache.")

    return pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame()


def attach_and_verify_sequences(df: pd.DataFrame, seq_df: pd.DataFrame) -> pd.DataFrame:
    """Attach canonical UniProt sequences and strictly filter to exact WT residue matches."""
    merged = df.merge(seq_df[["GeneSymbol", "uniprot_id", "seq_len", "sequence"]], on="GeneSymbol", how="inner")
    n_before = len(df)
    n_mapped = len(merged)

    def _matches(row) -> bool:
        pos = int(row["prot_pos"]) - 1
        seq = row["sequence"]
        return 0 <= pos < len(seq) and seq[pos] == row["wt_aa"]

    valid = merged.apply(_matches, axis=1)
    verified = merged[valid].copy().reset_index(drop=True)
    print(
        f"[UniProt] Sequence verification: {len(verified):,}/{n_before:,} variants matched exact WT residue "
        f"({100.0 * len(verified) / max(n_before, 1):.1f}%; gene-mapped: {n_mapped:,})."
    )
    return verified
