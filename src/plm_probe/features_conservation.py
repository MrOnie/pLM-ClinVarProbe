"""Fetch UCSC Genome Browser hg38 phyloP100way and phastCons100way scores with caching."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

UCSC_API = "https://api.genome.ucsc.edu/getData/track"


def _fetch_single_pos(genome: str, track: str, chrom: str, pos_1based: int) -> float:
    """Query UCSC REST API for a single hg38 genomic coordinate (1-based)."""
    c = chrom if chrom.startswith("chr") else f"chr{chrom}"
    start = pos_1based - 1  # UCSC API uses 0-based half-open
    end = pos_1based
    params = {"genome": genome, "track": track, "chrom": c, "start": start, "end": end}
    try:
        r = requests.get(UCSC_API, params=params, timeout=15)
        if r.status_code != 200:
            return float("nan")
        data = r.json().get(track, [])
        if not data:
            return float("nan")
        vals = [float(item["value"]) for item in data if "value" in item]
        return float(np.mean(vals)) if vals else float("nan")
    except Exception:
        return float("nan")


def fetch_ucsc_conservation(
    df: pd.DataFrame,
    cache_path: Path,
    genome: str = "hg38",
    tracks: tuple[str, ...] = ("phyloP100way", "phastCons100way"),
    max_workers: int = 8,
) -> pd.DataFrame:
    """Fetch phyloP100way / phastCons100way for variant positions with persistent JSON cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict[str, float]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    keys = [
        f"{r.Chromosome}:{int(r.pos_hg38)}"
        for r in df.itertuples(index=False)
        if pd.notna(r.pos_hg38)
    ]
    missing = sorted(set(k for k in keys if k not in cache or any(t not in cache[k] for t in tracks)))

    if missing:
        print(f"[UCSC] Querying {len(missing):,} genomic coordinates for {list(tracks)} (cached: {len(cache):,}) ...")
        tasks = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for k in missing:
                chrom, pos_s = k.split(":")
                pos_i = int(pos_s)
                for t in tracks:
                    tasks.append((k, t, pool.submit(_fetch_single_pos, genome, t, chrom, pos_i)))
            for k, t, fut in tqdm(tasks, desc="UCSC conservation"):
                val = fut.result()
                cache.setdefault(k, {})[t] = val
        # Replace NaN with None for valid JSON
        serializable = {
            k: {t: (None if (v is None or (isinstance(v, float) and np.isnan(v))) else v) for t, v in d.items()}
            for k, d in cache.items()
        }
        cache_path.write_text(json.dumps(serializable), encoding="utf-8")
    else:
        print(f"[UCSC] All {len(set(keys)):,} coordinates loaded from cache.")

    rows = []
    for r in df.itertuples(index=False):
        entry = {}
        if pd.notna(r.pos_hg38):
            k = f"{r.Chromosome}:{int(r.pos_hg38)}"
            raw = cache.get(k, {})
            for t in tracks:
                v = raw.get(t)
                entry[t] = np.nan if v is None else float(v)
        else:
            for t in tracks:
                entry[t] = np.nan
        rows.append(entry)
    return pd.DataFrame(rows, index=df.index)
