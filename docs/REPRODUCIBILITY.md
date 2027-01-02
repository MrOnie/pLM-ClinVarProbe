# Reproducibility Guide

This document describes the complete computational workflow to reproduce all datasets, embeddings, statistical benchmarks, and publication figures in `pLM-ClinVarProbe`.

---

## 1. Environment Setup

- **Python:** 3.11+
- **Core dependencies:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `matplotlib`, `seaborn`, `pyarrow`, `requests`, `tqdm`, `pyyaml`, `shap`, `pytest`.
- **GPU extraction dependencies (Google Colab T4):** `torch`, `transformers`, `sentencepiece`.

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
pytest -v
```

---

## 2. Computational Requirements

| Pipeline Stage | Hardware | Wall Time | Peak Memory | Notes |
| :--- | :--- | :---: | :---: | :--- |
| ClinVar GRCh38 curation (`4.3M` SNVs) | Local CPU (8 threads) | 2.8 min | ~4 GB RAM | Downloads `variant_summary.txt.gz` (~460 MB) |
| UniProtKB + Pfam API mapping (`1,145` genes) | Local CPU | 0.6 min | <1 GB RAM | Cached locally in `data/processed/` |
| `ESM-2 35M / 150M / 650M` (`n = 1,843`) | Colab T4 GPU (fp16) | 1.5 / 3.8 / 9.3 min | 2–6 GB VRAM | 3 passes, centered window $L \le 1022$ |
| `ESM-2 650M` scalars (`n = 10,000`) | Colab T4 GPU (fp16) | 31.0 min | ~6 GB VRAM | 2 passes, checkpointed every 1,000 variants |
| `ProtT5-XL` + `SaProt-650M-AF2` + 17 DMS | Colab T4 GPU (fp16) | ~25 min | ~10 GB VRAM | Foldseek `3Di` + SentencePiece encoder |
| 5-Fold Superfamily CV + Platt + TreeSHAP | Local CPU (8 threads) | 1.9 min | ~3 GB RAM | Strict inner `GroupKFold(3)` calibration |
| Paired bootstrap suite (`2,000` resamples) | Local CPU | 0.8 min | ~2 GB RAM | Exact shared-mask comparisons |

---

## 3. External Data Sources

All external datasets are publicly available (records verified through December 2026):

1. **NCBI ClinVar (GRCh38):** `https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz`
2. **UniProtKB/Swiss-Prot (Reviewed Human Canonical Proteome & Pfam domains):** `https://rest.uniprot.org/`
3. **UCSC Genome Browser (`hg38` conservation tracks):** `phyloP100way` and `phastCons100way` via `https://api.genome.ucsc.edu/`
4. **AlphaMissense (hg38 precomputed scores, Zenodo v1):** DOI `10.5281/zenodo.8208688` (`AlphaMissense_hg38.tsv.gz`)
5. **dbNSFP v4 / gnomAD exome AF via MyVariant.info (`hg38`):** REVEL, CADD Phred, PolyPhen-2 HVAR, SIFT, PrimateAI, gnomAD exome AF (`https://myvariant.info/`)
6. **AlphaFold Protein Structure Database v4 (`AF-*-F1-model_v4`):** `https://alphafold.ebi.ac.uk/` (per-residue `pLDDT` and monomeric structures for Foldseek `3Di` extraction)
7. **ProteinGym v1.3 (`217` total / `96` human DMS substitution assays):** `https://proteingym.org/`

---

## 4. Step-by-Step Execution

### Step A — GPU Feature Extraction (Google Colab T4)
Run the four self-contained notebooks in `notebooks/` on a Google Colab T4 runtime and place the resulting `.npz` archives into `data/embeddings/`:

1. `notebooks/colab_esm2_650m_and_prott5_extraction.ipynb` → `esm2_650m_embeddings.npz`
2. `notebooks/colab_step2_scaling_35m_150m.ipynb` → `esm2_35m_full_embeddings.npz`, `esm2_150m_full_embeddings.npz`
3. `notebooks/colab_scaled_10k_esm2_650m.ipynb` → `esm2_650m_10k_embeddings.npz`
4. `notebooks/colab_phase3_prott5_saprot_and_dms.ipynb` → `prott5_xl_1843_embeddings.npz`, `saprot_650m_1843_embeddings.npz`, `esm2_650m_proteingym_17dms.npz`

### Step B — Local CPU Evaluation & Figure Generation
Run the modular benchmark scripts from the repository root:

```bash
python -m plm_probe.run_scaling_and_sota_benchmark
python -m plm_probe.run_shortcut_free_audit
python -m plm_probe.run_full_sota_suite
python -m plm_probe.run_10k_confirmatory
python -m plm_probe.run_master_q1_enhancements
python -m plm_probe.run_phase3_eval
```

All scripts write:
- Quantitative tables (`CSV` and `JSON`, including exact analytical DeLong tests via `plm_probe.stats_delong` and operational ACMG/AMP `PP3/BP4` tier breakdowns via `plm_probe.clinical_inference`) to `results/metrics/`
- Publication-ready vector figures (`PDF` with embedded TrueType fonts, `pdf.fonttype = 42`, plus 300 DPI `PNG`) to `results/figures/`

### Step C — Operational ACMG/AMP `PP3/BP4` Variant Scoring CLI
To train the shortcut-free 10k superfamily-calibrated LightGBM probe and annotate an external CSV of missense variants (`wt_aa`, `mut_aa`, `llr_masked`, `llr_wt`, `prob_mut_masked`, `phyloP100way`, `phastCons100way`) with calibrated pathogenicity probabilities and ClinGen SVI `PP3/BP4` tiers (`PP3_Strong`, `PP3_Moderate`, `PP3_Supporting`, `Indeterminate`, `BP4_Supporting`, `BP4_Moderate`):

```bash
plm-probe --stage predict-acmg --input-csv input_variants.csv --output-csv scored_variants.csv
```

---

## 5. Automated Verification

The 10-test unit suite in `tests/test_plm_probe.py` verifies:
- Published Grantham (1974) amino acid distance reference values
- Centered sliding-window cropping invariants for proteins $> 1{,}022$ residues
- Strict canonical UniProtKB wild-type residue verification
- Zero gene leakage in outer `GroupKFold` splits and inner grouped Platt calibration
- Physicochemical feature matrix finiteness and dimensionality
- Exact analytical paired DeLong ROC-AUC variance and $p$-value invariants (`stats_delong.py`)
- Order-invariant (`PYTHONHASHSEED`-independent) Pfam + 5-mer superfamily clustering
- Monotonic ClinGen ACMG/AMP `PP3/BP4` tier assignment and operational empirical $\text{LR}^+$ summaries
- Anti-shortcut / MAF column validation and confidence-gated `3Di` structural routing (`gate_3di_scalars`)

```bash
pytest -v
```
