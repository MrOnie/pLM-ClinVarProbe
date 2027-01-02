<div align="center">

# pLM-ClinVarProbe

**Disentangling Evolutionary Signal from Ascertainment Shortcuts in Frozen Protein Language Model Probes for Clinical Missense Variant Classification**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-2ea44f.svg?logo=pytest&logoColor=white)](.github/workflows/ci.yml)
[![ACMG/AMP](https://img.shields.io/badge/ACMG%2FAMP-PP3__Strong%20(LR%2B%20%3D%2048.4)-d9534f.svg)](#clinical-utility--key-benchmarks)
[![Compute](https://img.shields.io/badge/Colab%20T4-31%20min%20(10k%20variants)-F9AB00.svg?logo=googlecolab&logoColor=white)](#google-colab-notebooks)

*A strictly anti-leakage, allele-frequency-independent (MAF-free) benchmarking and ClinGen `PP3/BP4` calibration framework for frozen protein language models (`ESM-2`, `ProtT5-XL`, and `SaProt-650M-AF2`).*

[Key Results](#clinical-utility--key-benchmarks) · [Visual Gallery](#visual-results) · [Pipeline](#pipeline-overview) · [Quick Start](#quick-start) · [Colab Notebooks](#google-colab-notebooks) · [Citation](#citation)

</div>

---

## Why `pLM-ClinVarProbe`?

In the GRCh38 NCBI ClinVar archive analyzed in this study (`4,295,841` SNVs; `2,575,714` missense SNVs), **`84.33%` (`2,171,984`) of missense variants remain Variants of Uncertain Significance (VUS)** (`89.09%` including `122,840` conflicting interpretations).

Although frozen protein language model (pLM) probes promise lightweight transfer learning, we show that **standard Leave-Gene-Out cross-validation is necessary but insufficient**: mutant-blind wild-type embeddings ($\mathbf{h}_{\text{wt}}$) and protein length (`log_seq_len`) exploit gene-level clinical ascertainment priors across unseen genes and even unseen paralogs.

<table>
  <thead>
    <tr>
      <th align="center">Discovery</th>
      <th align="center">Shortcut-Free Lift</th>
      <th align="center">Superfamily CV (10k)</th>
      <th align="center">Within-Gene AUC</th>
      <th align="center">Post-2023 Holdout</th>
      <th align="center">ACMG/AMP Strength</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>0.919 → 0.938</strong><br><sub>Mutant-blind <code>h_wt</code> AUC</sub></td>
      <td align="center"><strong>+0.061 AUC</strong><br><sub><em>p</em> = 0.0005 (<code>phyloP &lt; 2</code>: +0.116)</sub></td>
      <td align="center"><strong>0.9394 ± 0.0002</strong><br><sub>451 Pfam+5-mer superfamilies</sub></td>
      <td align="center"><strong>0.9583 mean</strong><br><sub>0.9907 median (157 genes)</sub></td>
      <td align="center"><strong>0.9524 AUC</strong><br><sub><code>n = 757</code>, 150 unseen superfamilies</sub></td>
      <td align="center"><strong>PP3_Strong</strong><br><sub>LR<sup>+</sup> = 48.4 (86.9% yield)</sub></td>
    </tr>
  </tbody>
</table>

<p align="center">
  <img src="results/figures/esm2_scaling_law_35m_150m_650m.png" alt="ESM-2 Scaling Law: Genuine Evolutionary Signal vs. Wild-Type Embedding Shortcuts" width="92%">
  <br>
  <sub><b>Matched ESM-2 scaling law (<code>n = 1,843</code>, 244 genes).</b> Genuine zero-shot masked-marginal LLR grows <b>+0.165 ROC-AUC</b> (0.748 → 0.841 → 0.913), whereas mutant-blind <code>h_wt</code> already reaches 0.919 at 35M and saturates by 650M.</sub>
</p>

---

## Clinical Utility & Key Benchmarks

### Highlights
- **Universal Wild-Type Shortcut Across Architectures:** Mutant-blind $\mathbf{h}_{\text{wt}}$ achieves `0.9376` (`ESM-2 650M`), `0.9317` (`ProtT5-XL 3B`), and `0.9300` (`SaProt-650M-AF2`) Leave-Gene-Out ROC-AUC.
- **Negative Controls Prove Ascertainment Confounding:** Protein length + position (`log_seq_len`, `rel_prot_pos`) achieves **`0.6045` LGO-AUC on `102,038` ClinVar synonymous SNVs** (where no amino acid changes; `ESM-2 LLR = 0.5000` identically), and within-gene label permutation still yields `0.725–0.736` pooled AUC.
- **Matches or Slightly Outperforms AlphaMissense Where It Matters Most:** Strictly MAF-free `pLM-ClinVarProbe` exceeds AlphaMissense on:
  - **Ultra-rare variants** (`0 < AF < 1e-4`, `n = 2,499`): **`0.9296`** vs. `0.9261`
  - **Rare variants** (`1e-4 ≤ AF < 1e-3`, `n = 1,599`): **`0.8934`** vs. `0.8901`
  - **Intrinsically disordered regions** (`AlphaFold pLDDT < 50`, `n = 167`): **`0.9585`** vs. `0.9549`
- **Validated Confidence-Gated 3Di Structural Router (`ESM-2 650M + 1[has_3di]·SaProt-650M`):** `SaProt-650M-AF2` improves zero-shot discrimination by **`+0.0425` AUC** when AlphaFold `3Di` tokens exist (`n = 646`), but drops by **`-0.1657` AUC** when absent in giant proteins (`n = 1,197`). Gating `SaProt-650M` mutation scalars by `has_3di` boosts strictly shortcut-free LGO-CV to **`0.9542`** (`p = 3.0 × 10⁻⁶`) and matches AlphaMissense on `n = 1,816` (**`0.9561` vs. `0.9606`**, paired DeLong *p* = `0.283`; **`0.9477` vs. `0.9443`** inside structured `3Di` proteins) with **zero** wild-type, length, positional, or MAF shortcuts.
- **Independent ProteinGym v1.3 DMS Validation:** Direct gene-excluded evaluation on `6,758` mutants across `17` human clinical DMS assays preserves **`99.6%`** of zero-shot rank correlation (`ρ = 0.4729` vs. `0.4747`, beating zero-shot on `10/17` assays). Across all `96` human DMS assays, `ESM-2 650M` (`ρ = 0.463`) outperforms `ESM-2 3B` (`0.447`), `ESM-2 15B` (`0.437`), `EVE` (`0.457`), and `ESM-1b` (`0.439`).

### Shared-Intersection SOTA Benchmark (`n = 8,849`, 1,012 Homology Clusters)

| Predictor | `n = 1,650` AUC | `n = 8,849` AUC (95% CI) | `n = 8,849` PR-AUC | Δ vs. AlphaMissense | DeLong *p*-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| REVEL (meta-ensemble)\* | 0.9688 | 0.9706 (0.967–0.974) | 0.9693 | +0.0116 | 3.3 × 10⁻¹⁰ |
| AlphaMissense | 0.9597 | 0.9590 (0.955–0.963) | 0.9615 | 0.0000 | — |
| **ESM-2 650M + Phys\_all + Cons (LGBM)** | — | **0.9456** (0.941–0.950) | **0.9473** | −0.0133 | 9.5 × 10⁻¹¹ |
| **ESM-2 650M + Phys\_all + Cons (LogReg)** | **0.9551**† | 0.9455 (0.941–0.950) | 0.9459 | −0.0135 | 1.1 × 10⁻¹⁰ |
| **ESM-2 650M mut + Phys\_clean + Cons** | 0.9460 | **0.9388** (0.934–0.943) | 0.9408 | −0.0202 | 7.5 × 10⁻²² |
| CADD (Phred) | 0.9130 | 0.9126 (0.907–0.918) | 0.8981 | −0.0464 | 1.6 × 10⁻⁵⁹ |
| PolyPhen-2 (HVAR) | 0.9075 | 0.9102 (0.904–0.916) | 0.8987 | −0.0488 | 8.3 × 10⁻⁷⁵ |
| **ESM-2 650M Zero-Shot LLR** | 0.9130 | 0.9040 (0.897–0.910) | **0.9196** | −0.0550 | 2.9 × 10⁻⁷¹ |
| SIFT (`1 - score`) | 0.8988 | 0.8932 (0.886–0.900) | 0.8746 | −0.0658 | 5.4 × 10⁻¹⁰⁶ |
| `Phys_clean + Cons` (no pLM) | 0.8889 | 0.8874 (0.881–0.894) | 0.8806 | −0.0716 | 6.2 × 10⁻¹¹³ |

<sub>\*Supervised meta-ensemble trained on historical clinical databases (potential Type 1 circularity). †Statistically indistinguishable from AlphaMissense on `n = 1,650` (*p* = 0.328) and `n = 1,816` (*p* = 0.634; 100% shortcut-free 3Di-gated router: `0.9561` vs. `0.9606`, *p* = 0.283). On the strictly discovery-disjoint subset (`n = 9,526`) and unseen-gene subset (`n = 4,256`), shortcut-free `pLM-ClinVarProbe` achieved `0.9385` and `0.9307` ROC-AUC, respectively.</sub>

---

## Visual Results

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/figures/esm2_650m_shortcut_free_audit.png" alt="Shortcut-Free Audit"><br>
      <sub><b>Shortcut-Free Ablation</b> (<code>n = 1,843</code>, LGO-CV)</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/figures/clinvar10k_sota_benchmark.png" alt="Confirmatory 10k SOTA Benchmark"><br>
      <sub><b>Confirmatory 10k Benchmark</b> (<code>n = 8,849</code>, Homology CV)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="results/figures/within_gene_auc_boxplot.png" alt="Within-Gene ROC-AUC Boxplot"><br>
      <sub><b>Within-Gene Discrimination</b> (157 mixed genes)</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/figures/clinical_decision_and_pp3.png" alt="Decision Curve Analysis and ClinGen PP3/BP4"><br>
      <sub><b>Decision Curve &amp; ClinGen <code>PP3/BP4</code> Calibration</b> (<code>n = 9,294</code>)</sub>
    </td>
  </tr>
</table>

---

## Pipeline Overview

```mermaid
flowchart LR
    A["NCBI ClinVar GRCh38<br/>(4.3M SNVs → ≥2-star)"] --> B["UniProtKB Verification<br/>& Pfam + 5-mer Clustering"]
    B --> C["Frozen pLM Extraction<br/>(Colab T4 GPU, fp16)<br/>ESM-2 · ProtT5 · SaProt"]
    B --> D["Clean Features (CPU)<br/>phyloP100way · Grantham · BLOSUM62"]
    C --> E["Shortcut-Free Probe<br/>451-Superfamily GroupKFold<br/>Inner-Grouped Platt Scaling"]
    D --> E
    E --> F["Clinical Calibration & Validation<br/>ACMG PP3/BP4 · gnomAD · pLDDT<br/>Post-2023 Holdout · ProteinGym DMS"]
```

---

## Quick Start

### 1. Install
Requires **Python 3.11+**.

```bash
git clone https://github.com/MrOnie/pLM-ClinVarProbe.git
cd pLM-ClinVarProbe

# Core modeling, evaluation, and plotting (CPU)
pip install -e ".[dev]"

# Optional: include PyTorch + Transformers for local pLM extraction
pip install -e ".[plm,dev]"
```

### 2. Run Unit Tests
```bash
pytest -v
```

### 3. Reproduce Benchmarks & Figures
Pre-extracted frozen embeddings and curated processed tables are included under `data/`, so all downstream evaluations run directly on a standard CPU in a few minutes:

```bash
python -m plm_probe.run_scaling_and_sota_benchmark   # ESM-2 scaling law & AlphaMissense (n = 1,843)
python -m plm_probe.run_shortcut_free_audit          # Shortcut-free ablation & paired bootstrap tests
python -m plm_probe.run_full_sota_suite              # Multi-predictor shared SOTA benchmark
python -m plm_probe.run_10k_confirmatory             # 10k homology-clustered & DeLong evaluation
python -m plm_probe.run_clinical_validation          # Pfam CV, within-gene, gnomAD, pLDDT, PP3/BP4, SHAP
python -m plm_probe.run_phase3_eval                  # ProtT5-XL, SaProt-650M, 3Di router & 17 DMS assays
```

Outputs are written to `results/metrics/` (`.csv` / `.json`) and `results/figures/` (vector TrueType `.pdf` and 300 DPI `.png`). For full data provenance, raw download instructions, and module architecture, see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### 4. Score Custom Variants with ACMG/AMP `PP3/BP4` Evidence Tiers
Given a CSV containing either precomputed `prob_pathogenic` values or raw shortcut-free features (`wt_aa`, `mut_aa`, `llr_masked`, `llr_wt`, `prob_mut_masked`, `phyloP100way`, and `phastCons100way`), assign calibrated pathogenicity probabilities and ClinGen `PP3/BP4` tiers via the CLI:

```bash
plm-probe --stage predict-acmg --input-csv my_variants.csv --output-csv my_variants_acmg.csv
```

---

## Google Colab Notebooks

All GPU feature extraction is self-contained and runs on a free Google Colab **T4 GPU**:

| Notebook | Cohort / Task | Models | Approx. T4 Time |
| :--- | :--- | :--- | :---: |
| [`colab_esm2_650m_and_prott5_extraction.ipynb`](notebooks/colab_esm2_650m_and_prott5_extraction.ipynb) | Discovery (`n = 1,843`) | `ESM-2 650M` (3 passes) | ~9.3 min |
| [`colab_step2_scaling_35m_150m.ipynb`](notebooks/colab_step2_scaling_35m_150m.ipynb) | Scaling law (`n = 1,843`) | `ESM-2 35M` & `150M` | ~5.3 min |
| [`colab_scaled_10k_esm2_650m.ipynb`](notebooks/colab_scaled_10k_esm2_650m.ipynb) | Confirmatory (`n = 10,000`) | `ESM-2 650M` (2 passes, checkpointed) | ~31.0 min |
| [`colab_phase3_prott5_saprot_and_dms.ipynb`](notebooks/colab_phase3_prott5_saprot_and_dms.ipynb) | Cross-architecture & DMS | `ProtT5-XL 3B`, `SaProt-650M-AF2`, 17 DMS | ~25.0 min |

---

## Repository Structure

```text
pLM-ClinVarProbe/
├── configs/default_config.yaml      # Pipeline & hyperparameter defaults
├── data/
│   ├── embeddings/                  # Frozen .npz representations (ESM-2, ProtT5, SaProt, DMS)
│   ├── external/                    # Matched coordinate scores & ProteinGym v1.3 metadata
│   └── processed/                   # UniProt-verified ClinVar cohorts & Pfam domain caches
├── docs/
│   ├── ARCHITECTURE.md              # Package architecture, feature schemas & ACMG cutoffs
│   └── REPRODUCIBILITY.md           # Complete hardware, data source & reproduction guide
├── notebooks/                       # Self-contained Google Colab T4 GPU notebooks
├── results/
│   ├── figures/                     # Publication-ready vector PDF (TrueType) & PNG figures
│   └── metrics/                     # Quantitative benchmark CSV/JSON tables & DeLong tests
├── src/plm_probe/                   # Core Python package (CLI: `plm-probe`)
├── tests/test_plm_probe.py          # Pytest invariants & anti-leakage CV test suite
├── .github/workflows/ci.yml         # Automated CI workflow
├── CITATION.cff                     # Citation metadata (CFF 1.2.0)
├── pyproject.toml                   # Package metadata & dependencies
└── LICENSE                          # MIT License
```

---

## Citation

```bibtex
@article{martinez2026plmclinvarprobe,
  author  = {Mart{\'i}nez, Ronie},
  title   = {Disentangling Evolutionary Signal from Ascertainment Shortcuts in Frozen Protein Language Model Probes for Clinical Missense Variant Classification},
  year    = {2026},
  url     = {https://github.com/MrOnie/pLM-ClinVarProbe},
  note    = {Departamento de Inform{\'a}tica y Ciencias de la Computaci{\'o}n (DICC), Escuela Polit{\'e}cnica Nacional, Quito, Ecuador}
}
```

---

<div align="center">
  <sub>Released under the <a href="LICENSE">MIT License</a> · Copyright © 2026 Ronie Martínez · Escuela Politécnica Nacional, Quito, Ecuador</sub>
</div>
