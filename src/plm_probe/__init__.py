"""pLM-ClinVarProbe: Shortcut-free missense variant classification with frozen protein language models."""

from plm_probe.clinical_inference import (
    ClinGenThresholds,
    assign_acmg_pp3_bp4_tier,
    gate_3di_scalars,
    summarize_acmg_tiers,
    validate_shortcut_free_columns,
)
from plm_probe.stats_delong import delong_paired_test

__version__ = "0.2.0"

__all__ = [
    "ClinGenThresholds",
    "__version__",
    "assign_acmg_pp3_bp4_tier",
    "delong_paired_test",
    "gate_3di_scalars",
    "summarize_acmg_tiers",
    "validate_shortcut_free_columns",
]
