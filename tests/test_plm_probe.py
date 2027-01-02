"""Unit tests verifying core biological, statistical, clinical ACMG, and anti-leakage invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plm_probe.clinical_inference import (
    ClinGenThresholds,
    assign_acmg_pp3_bp4_tier,
    gate_3di_scalars,
    summarize_acmg_tiers,
    validate_shortcut_free_columns,
)
from plm_probe.features_physicochem import BLOSUM62, compute_physicochemical_features, grantham_distance
from plm_probe.modeling import (
    compute_metrics,
    expected_calibration_error,
    run_grouped_cv,
)
from plm_probe.sequences_uniprot import attach_and_verify_sequences
from plm_probe.stats_delong import delong_paired_test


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
    assert sum(f["n_test_genes"] for f in folds) == 15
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
    assert BLOSUM62[("W", "W")] == 11


def test_delong_paired_roc_auc_analytical_properties():
    """Verify exact DeLong test identity, antisymmetry, and statistical significance."""
    rng = np.random.default_rng(123)
    y = np.array([0] * 120 + [1] * 120)
    strong = y * 2.0 + rng.normal(scale=0.8, size=len(y))
    weak = y * 0.4 + rng.normal(scale=1.2, size=len(y))

    same = delong_paired_test(y, strong, strong)
    assert same["delta_auc"] == pytest.approx(0.0, abs=1e-12)
    assert same["p_value"] == pytest.approx(1.0, abs=1e-12)

    ab = delong_paired_test(y, strong, weak)
    ba = delong_paired_test(y, weak, strong)
    assert ab["delta_auc"] > 0.15
    assert ab["z_score"] == pytest.approx(-ba["z_score"], rel=1e-9)
    assert ab["p_value"] == pytest.approx(ba["p_value"], rel=1e-9)
    assert 0.0 < ab["p_value"] < 1e-6


def test_acmg_pp3_bp4_tier_assignment_monotonicity():
    """Verify ClinGen SVI PP3/BP4 tier assignment and operational summary invariants."""
    th = ClinGenThresholds()
    probs = np.array([0.05, 0.34, 0.55, 0.75, 0.88, 0.97])
    tiers = assign_acmg_pp3_bp4_tier(probs, thresholds=th)
    assert list(tiers) == [
        "BP4_Moderate",
        "BP4_Supporting",
        "Indeterminate",
        "PP3_Supporting",
        "PP3_Moderate",
        "PP3_Strong",
    ]
    assert assign_acmg_pp3_bp4_tier(0.99, thresholds=th) == "PP3_Strong"
    with pytest.raises(ValueError):
        assign_acmg_pp3_bp4_tier(1.2, thresholds=th)

    y = np.array([0, 0, 0, 1, 1, 1])
    tbl = summarize_acmg_tiers(y, probs, thresholds=th)
    assert tbl["n_variants"].sum() == 6
    assert tbl.loc[tbl["acmg_tier"] == "PP3_Strong", "empirical_interval_lr"].iloc[0] > 1.0


def test_3di_confidence_gating_zeros_out_missing_structure_fallback():
    """Verify 3Di confidence gating masks out '#' fallback entries where has_3di == 0."""
    saprot_sc = np.array([[1.5, -0.8, 0.2], [9.9, -9.9, 0.5], [2.1, -1.1, 0.04]], dtype=np.float32)
    has_3di = np.array([1, 0, 1], dtype=np.int32)
    gated = gate_3di_scalars(saprot_sc, has_3di)
    assert np.allclose(gated[1], 0.0)
    assert np.allclose(gated[0], saprot_sc[0])
    assert np.allclose(gated[2], saprot_sc[2])


def test_shortcut_free_column_guard_rejects_length_position_and_maf():
    """Regression guard: forbidden ascertainment shortcuts and MAF must raise ValueError."""
    clean_cols = ["llr_masked", "llr_wt", "prob_mut_masked", "grantham", "blosum62", "phyloP100way"]
    validate_shortcut_free_columns(clean_cols)  # Must pass silently

    for forbidden in ["log_seq_len", "rel_prot_pos", "entropy_wt", "prob_wt_masked", "gnomad_exome_af", "h_wt_0"]:
        with pytest.raises(ValueError):
            validate_shortcut_free_columns(clean_cols + [forbidden])


def test_pfam_superfamily_clustering_is_order_invariant():
    """Verify connected-component superfamily IDs are strictly deterministic regardless of set ordering."""
    from plm_probe.run_master_q1_enhancements import build_pfam_kmer_superfamilies

    df_toy = pd.DataFrame({
        "GeneSymbol": ["SCN1A", "SCN5A", "BRCA1"],
        "uniprot_id": ["P35498", "Q14524", "P38398"],
        "sequence": ["ACDEFGHIKLMNPQR", "ACDEFGHIKLMNPQS", "WWWWWWWWWWWWWWW"],
    })
    pfam_a = {"P35498": {"Pfam:PF00520", "Pfam:PF06512"}, "Q14524": {"Pfam:PF06512", "Pfam:PF00520"}, "P38398": {"Pfam:PF00533"}}
    pfam_b = {"P35498": {"Pfam:PF06512", "Pfam:PF00520"}, "Q14524": {"Pfam:PF00520"}, "P38398": {"Pfam:PF00533"}}
    sf_a = build_pfam_kmer_superfamilies(df_toy, pfam_a)
    sf_b = build_pfam_kmer_superfamilies(df_toy, pfam_b)
    assert list(sf_a) == list(sf_b) == ["SF_0000", "SF_0000", "SF_0002"]
