"""Unit tests verifying core biological, statistical, and anti-leakage invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plm_probe.features_physicochem import BLOSUM62, compute_physicochemical_features, grantham_distance
from plm_probe.modeling import (
    compute_metrics,
    expected_calibration_error,
    make_gene_family_groups,
    run_grouped_cv,
)
from plm_probe.sequences_uniprot import attach_and_verify_sequences


def test_grantham_published_reference_values():
    """Verify Grantham (1974) Science Table 1 exact distances."""
    assert grantham_distance("A", "A") == pytest.approx(0.0, abs=1e-6)
    # Classic published Grantham pairs: Cys-Trp = 215 (214.36 continuous), Leu-Ile = 5, Arg-Lys = 26
    assert grantham_distance("C", "W") == pytest.approx(215.0, abs=1.0)
    assert grantham_distance("L", "I") == pytest.approx(5.0, abs=1.0)
    assert grantham_distance("R", "K") == pytest.approx(26.0, abs=1.0)
    # Symmetry invariant
    assert grantham_distance("G", "D") == pytest.approx(grantham_distance("D", "G"), abs=1e-6)


def test_sliding_window_crop_invariants():
    """Verify centered sliding-window cropping preserves target amino acid at returned index."""
    from plm_probe.embeddings_esm2 import crop_window

    # Short protein (<1022): unchanged
    seq_short = "ACDEFGHIKLMNPQRSTVWY" * 10  # 200 aa
    w, idx = crop_window(seq_short, 73, max_len=1022)
    assert w == seq_short and idx == 73 and w[idx] == seq_short[73]

    # Giant protein (>1022, e.g. BRCA2/TTN): test N-terminus, middle, and C-terminus
    rng = np.random.default_rng(42)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    giant = "".join(rng.choice(alphabet, size=3500))
    for pos in [0, 15, 511, 1750, 3480, 3499]:
        win, wpos = crop_window(giant, pos, max_len=1022)
        assert len(win) == 1022
        assert 0 <= wpos < 1022
        assert win[wpos] == giant[pos]


def test_uniprot_wt_verification_rejects_isoform_mismatch():
    """Verify attach_and_verify_sequences strictly drops off-by-one/isoform WT mismatches."""
    variants = pd.DataFrame({
        "GeneSymbol": ["TP53", "TP53"],
        "prot_pos": [3, 3],
        "wt_aa": ["E", "A"],  # Only 'E' matches MEEPQ... at 1-based pos 3
        "mut_aa": ["K", "V"],
    })
    seqs = pd.DataFrame({
        "GeneSymbol": ["TP53"],
        "uniprot_id": ["P04637"],
        "seq_len": [10],
        "sequence": ["MEEPQSDPSV"],
    })
    out = attach_and_verify_sequences(variants, seqs)
    assert len(out) == 1
    assert out.iloc[0]["wt_aa"] == "E"


def test_grouped_cv_zero_gene_leakage_and_calibrated_inner_groups():
    """Verify GroupKFold never leaks genes and calibrated LightGBM runs cleanly with inner GroupKFold."""
    rng = np.random.default_rng(7)
    genes = np.repeat([f"GENE_{i}" for i in range(15)], 8)
    X = rng.normal(size=(len(genes), 6)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.5, size=len(genes)) > 0).astype(int)

    oof, folds = run_grouped_cv(X, y, genes, model_kind="lgbm", n_splits=5, seed=42, calibrate=True)
    assert oof.shape == (len(genes),)
    assert np.all((oof >= 0.0) & (oof <= 1.0))
    assert sum(f["n_test_genes"] for f in folds) == 15  # Disjoint partition of 15 genes!
    m = compute_metrics(y, oof)
    assert 0.65 < m["roc_auc"] <= 1.0
    assert 0.0 <= expected_calibration_error(y, oof) <= 1.0


def test_physicochemical_features_shape_and_finiteness():
    df = pd.DataFrame({
        "wt_aa": ["R", "G", "C"],
        "mut_aa": ["W", "P", "Y"],
        "prot_pos": [50, 100, 200],
        "seq_len": [400, 400, 400],
    })
    feats = compute_physicochemical_features(df)
    assert len(feats) == 3
    assert "grantham" in feats.columns and "blosum62" in feats.columns
    assert not feats.isna().any().any()
    assert feats.loc[1, "wt_is_gly"] == 1.0 and feats.loc[1, "mut_is_pro"] == 1.0
