"""Clinical ACMG/AMP PP3/BP4 evidence tier assignment and shortcut-free inference helpers.

Implements ClinGen Sequence Variant Interpretation (SVI) local likelihood ratio
calibration tiers following Pejaver et al. (AJHG 2022; 109:2163-2177).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SHORTCUT_FORBIDDEN_FEATURES = frozenset({
    "log_seq_len",
    "rel_prot_pos",
    "entropy_wt",
    "prob_wt_masked",
    "gnomad_exome_af",
    "af",
    "maf",
})


@dataclass(frozen=True)
class ClinGenThresholds:
    """Calibrated probability cutoffs for ACMG/AMP PP3 and BP4 evidence tiers."""

    pp3_supporting: float = 0.7135
    pp3_moderate: float = 0.8129
    pp3_strong: float = 0.9520
    bp4_supporting: float = 0.3980
    bp4_moderate: float = 0.2415
    bp4_strong: float | None = None


def validate_shortcut_free_columns(feature_names: list[str]) -> None:
    """Raise ValueError if any ascertainment-shortcut or MAF column is present."""
    leaked = [c for c in feature_names if c in SHORTCUT_FORBIDDEN_FEATURES or c.startswith("h_wt")]
    if leaked:
        raise ValueError(
            f"Shortcut/MAF features forbidden in ACMG PP3/BP4-compliant mode: {leaked}"
        )


def gate_3di_scalars(saprot_scalars: np.ndarray, has_3di: np.ndarray) -> np.ndarray:
    """Confidence-gate structure-aware 3Di scalars so missing-structure '#' fallbacks never enter."""
    sc = np.asarray(saprot_scalars, dtype=np.float32)
    mask = np.asarray(has_3di, dtype=np.float32).reshape(-1, 1)
    if sc.ndim == 1:
        sc = sc.reshape(-1, 1)
    if len(sc) != len(mask):
        raise ValueError("saprot_scalars and has_3di must have identical row counts.")
    return sc * mask


def assign_acmg_pp3_bp4_tier(
    prob_pathogenic: float | np.ndarray,
    thresholds: ClinGenThresholds = ClinGenThresholds(),
) -> str | np.ndarray:
    """Map calibrated pathogenicity probability to ClinGen ACMG/AMP PP3/BP4 tier."""
    scalar_input = np.ndim(prob_pathogenic) == 0
    p = np.atleast_1d(np.asarray(prob_pathogenic, dtype=np.float64))
    if np.any((p < 0.0) | (p > 1.0) | np.isnan(p)):
        raise ValueError("Calibrated probabilities must be finite values in [0, 1].")

    tiers = np.full(len(p), "Indeterminate", dtype=object)
    tiers[p >= thresholds.pp3_supporting] = "PP3_Supporting"
    tiers[p >= thresholds.pp3_moderate] = "PP3_Moderate"
    tiers[p >= thresholds.pp3_strong] = "PP3_Strong"

    tiers[p <= thresholds.bp4_supporting] = "BP4_Supporting"
    tiers[p <= thresholds.bp4_moderate] = "BP4_Moderate"
    if thresholds.bp4_strong is not None:
        tiers[p <= thresholds.bp4_strong] = "BP4_Strong"

    return str(tiers[0]) if scalar_input else tiers


def summarize_acmg_tiers(
    y_true: np.ndarray,
    prob_pathogenic: np.ndarray,
    thresholds: ClinGenThresholds = ClinGenThresholds(),
    prior_prevalence: float = 0.10,
) -> pd.DataFrame:
    """Build operational ClinGen ACMG/AMP tier breakdown with empirical LR+ and PPV/NPV."""
    yt = np.asarray(y_true, dtype=int)
    pr = np.asarray(prob_pathogenic, dtype=np.float64)
    tiers = assign_acmg_pp3_bp4_tier(pr, thresholds=thresholds)

    n_pos_tot = max(int((yt == 1).sum()), 1)
    n_neg_tot = max(int((yt == 0).sum()), 1)
    prior_odds = prior_prevalence / (1.0 - prior_prevalence)

    ordered_tiers = [
        ("PP3_Strong", f">= {thresholds.pp3_strong:.3f}", ">= 18.7"),
        ("PP3_Moderate", f"[{thresholds.pp3_moderate:.3f}, {thresholds.pp3_strong:.3f})", "[4.33, 18.7)"),
        ("PP3_Supporting", f"[{thresholds.pp3_supporting:.3f}, {thresholds.pp3_moderate:.3f})", "[2.08, 4.33)"),
        ("Indeterminate", f"({thresholds.bp4_supporting:.3f}, {thresholds.pp3_supporting:.3f})", "(0.48, 2.08)"),
        ("BP4_Supporting", f"({thresholds.bp4_moderate:.3f}, {thresholds.bp4_supporting:.3f}]", "(0.23, 0.48]"),
        ("BP4_Moderate", f"<= {thresholds.bp4_moderate:.3f}", "<= 0.23"),
    ]

    rows = []
    for tname, p_range, target_lr in ordered_tiers:
        m = tiers == tname
        n_t = int(m.sum())
        n_p = int((yt[m] == 1).sum())
        n_b = int((yt[m] == 0).sum())
        # Haldane-Anscombe 0.5 continuity correction only if a bin has 0 benign/pathogenic
        tpr_bin = (n_p + (0.5 if n_p == 0 else 0.0)) / n_pos_tot
        fpr_bin = (n_b + (0.5 if n_b == 0 else 0.0)) / n_neg_tot
        emp_lr = tpr_bin / fpr_bin
        post_odds = prior_odds * emp_lr
        post_prob_10pct_prior = post_odds / (1.0 + post_odds)
        rows.append({
            "acmg_tier": tname,
            "prob_interval": p_range,
            "clingen_target_lr": target_lr,
            "n_variants": n_t,
            "pct_of_cohort": round(100.0 * n_t / max(len(yt), 1), 2),
            "n_pathogenic": n_p,
            "n_benign": n_b,
            "observed_pct_pathogenic": round(100.0 * n_p / max(n_t, 1), 2) if n_t > 0 else float("nan"),
            "empirical_interval_lr": round(float(emp_lr), 3),
            "posterior_path_at_10pct_prior": round(float(post_prob_10pct_prior), 4),
        })
    return pd.DataFrame(rows)
