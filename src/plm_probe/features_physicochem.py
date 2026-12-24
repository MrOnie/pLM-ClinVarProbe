"""Physicochemical, BLOSUM62, and Grantham (1974) substitution features."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Grantham (1974) Science 185:862-864 amino acid properties: (composition c, polarity p, volume v)
GRANTHAM_PROPS = {
    "S": (1.42, 9.2, 32.0),  "R": (0.65, 10.5, 124.0), "L": (0.00, 4.9, 111.0),
    "P": (0.39, 8.0, 32.5),  "T": (0.71, 8.6, 61.0),   "A": (0.00, 8.1, 31.0),
    "V": (0.00, 5.9, 84.0),  "G": (0.74, 9.0, 3.0),    "I": (0.00, 5.2, 111.0),
    "F": (0.00, 5.2, 132.0), "Y": (0.20, 6.2, 136.0),  "C": (2.75, 5.5, 55.0),
    "H": (0.58, 10.4, 96.0), "Q": (0.89, 10.5, 85.0),  "N": (1.33, 11.6, 56.0),
    "K": (0.33, 11.3, 119.0),"D": (1.38, 13.0, 54.0),  "E": (0.92, 12.3, 83.0),
    "M": (0.00, 5.7, 105.0), "W": (0.13, 5.4, 170.0),
}

# Kyte-Doolittle hydrophobicity index
HYDROPHOBICITY = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Approximate net sidechain charge at pH 7.4
CHARGE = {aa: 0.0 for aa in GRANTHAM_PROPS}
CHARGE.update({"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0})

AROMATIC = {"F", "W", "Y"}

# Standard BLOSUM62 matrix (Henikoff & Henikoff 1992, PNAS)
_BLOSUM62_AA = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
BLOSUM62 = {
    (a1, a2): _BLOSUM62_ROWS[i][j]
    for i, a1 in enumerate(_BLOSUM62_AA)
    for j, a2 in enumerate(_BLOSUM62_AA)
}


def grantham_distance(aa1: str, aa2: str) -> float:
    """Compute Grantham (1974) physicochemical distance between two amino acids."""
    c1, p1, v1 = GRANTHAM_PROPS[aa1]
    c2, p2, v2 = GRANTHAM_PROPS[aa2]
    return 50.723 * math.sqrt(1.833 * (c1 - c2) ** 2 + 0.1018 * (p1 - p2) ** 2 + 0.000399 * (v1 - v2) ** 2)


def compute_physicochemical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of physicochemical and substitution features aligned with df."""
    rows = []
    for r in df.itertuples(index=False):
        wt, mut = r.wt_aa, r.mut_aa
        c1, p1, v1 = GRANTHAM_PROPS[wt]
        c2, p2, v2 = GRANTHAM_PROPS[mut]
        rows.append({
            "grantham": grantham_distance(wt, mut),
            "blosum62": float(BLOSUM62[(wt, mut)]),
            "delta_hydrophobicity": HYDROPHOBICITY[mut] - HYDROPHOBICITY[wt],
            "abs_delta_hydrophobicity": abs(HYDROPHOBICITY[mut] - HYDROPHOBICITY[wt]),
            "delta_charge": CHARGE[mut] - CHARGE[wt],
            "abs_delta_charge": abs(CHARGE[mut] - CHARGE[wt]),
            "delta_volume": v2 - v1,
            "abs_delta_volume": abs(v2 - v1),
            "delta_polarity": p2 - p1,
            "delta_composition": c2 - c1,
            "wt_is_gly": float(wt == "G"),
            "mut_is_pro": float(mut == "P"),
            "pro_or_gly_change": float((wt in {"P", "G"}) != (mut in {"P", "G"})),
            "cys_change": float((wt == "C") != (mut == "C")),
            "aromatic_change": float((wt in AROMATIC) != (mut in AROMATIC)),
            "rel_prot_pos": float(r.prot_pos) / max(float(r.seq_len), 1.0),
            "log_seq_len": math.log1p(float(r.seq_len)),
        })
    return pd.DataFrame(rows, index=df.index)
