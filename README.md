# pLM-ClinVarProbe

**Disentangling Evolutionary Signal from Ascertainment Shortcuts in Frozen Protein Language Model Probes for Clinical Missense Variant Classification**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![CI](https://img.shields.io/badge/tests-pytest-brightgreen.svg)](.github/workflows/ci.yml)

`pLM-ClinVarProbe` is a strictly anti-leakage benchmarking, interpretability, and ClinGen ACMG/AMP `PP3/BP4` calibration framework for clinical missense variant pathogenicity prediction using frozen protein language models (`ESM-2`, `ProtT5-XL`, and structure-aware `SaProt-650M-AF2`).

---

## Overview & Key Scientific Findings

- **Live NCBI ClinVar GRCh38 Landscape:** Across `4,295,841` GRCh38 SNVs and `2,575,714` missense SNVs, **`84.33%` (`2,171,984`) are Variants of Uncertain Significance (VUS)** (`89.09%` including `122,840` conflicting interpretations), with `67,079` unambiguous $\ge 2$-star binary variants across `7,357` genes.
- **Universal Wild-Type Embedding & Length Ascertainment Shortcuts:**
  - Across matched `ESM-2` scaling laws (`35M → 150M → 650M`, `n = 1,843` UniProt-verified variants, `244` genes), zero-shot masked-marginal LLR improves by **`+0.165` ROC-AUC** (`0.748 → 0.841 → 0.913`), whereas a probe fed *exclusively* mutant-blind wild-type embeddings ($\mathbf{h}_{\text{wt}}$) already reaches `0.919 → 0.925 → 0.938` under Leave-Gene-Out CV.
  - This $\mathbf{h}_{\text{wt}}$ shortcut generalizes universally across architectures: `ESM-2 650M` (`0.9376`), `ProtT5-XL 3B` (`0.9317`), and `SaProt-650M-AF2` (`0.9300`).
  - Protein length (`log_seq_len`, $\beta = -1.221$) inflates physicochemical baselines by **`+0.107` AUC** (*p* = `0.0005`) and achieves **`0.6045` LGO-AUC on `102,038` ClinVar synonymous SNVs**, where `ESM-2` masked LLR is identically `0.5000`.
- **Shortcut-Free Mutation-Centric Signal:**
  - Stripping all length, positional, wild-type hidden state, and allele-frequency (`MAF`) features, `pLM_mut + Phys_clean + Cons` lifts clean physicochemical + conservation baselines by **`+0.061` AUC** (`0.948` vs. `0.887`, *p* = `0.0005`) and by **`+0.116` AUC** on non-conserved sites (`phyloP < 2`, `n = 495`).
- **Confirmatory 10,000-Variant Benchmark (`451` Pfam+5-mer Superfamilies, 5 Seeds):**
  - Strictly MAF-free `pLM-ClinVarProbe` (`pLM_MutClean_LGBM`) achieves **`0.9394 ± 0.0002` ROC-AUC** (`ECE = 0.0180 ± 0.0010`), maintaining **`0.9387`** on the strictly discovery-disjoint subset (`n = 9,526`) and **`0.9310`** on the gene-disjoint subset (`n = 4,256`).
  - **Dual-Criterion Prospective Benchmark (`LastEvaluated >= 2024` AND `VariationID >= 2,500,000`, `n = 757` post-2023 variants across `150` unseen superfamilies):** **`0.9530` ROC-AUC** (`0.9538` on `n = 709` shared SOTA vs. AlphaMissense `0.9657`, Zero-Shot LLR `0.9395`, and CADD `0.9125`; `0.9522` at `VariationID >= 1,700,000`, `n = 1,278`).
  - **Within-Gene ROC-AUC (`157` genes with $\ge 3$ P and $\ge 3$ B):** Mean **`0.9576`**, median **`0.9908`** (vs. AlphaMissense `0.9712`, REVEL `0.9671`, CADD `0.9244`, `phyloP` `0.8394`).
  - **Shared SOTA Intersection (`n = 8,849`):** REVEL `0.9706` (meta-ensemble), AlphaMissense `0.9590`, `ESM-2 650M + Phys_all + Cons (LGBM)` **`0.9459`**, shortcut-free `mut+clean` **`0.9388`**, CADD `0.9126`, PolyPhen-2 `0.9102`, Zero-Shot LLR `0.9040` (PR-AUC **`0.9196`**), SIFT `0.8932`, PrimateAI `0.8475` (`n = 9,658`).
- **Ultra-Rare Variants & Intrinsically Disordered Regions (IDPs):**
  - Strictly MAF-free `pLM-ClinVarProbe` outperforms **AlphaMissense** on **ultra-rare (`0 < AF < 1e-4`, `n = 2,499`: `0.9297` vs. `0.9261`)** and **rare (`1e-4 <= AF < 1e-3`, `n = 1,599`: `0.8960` vs. `0.8901`)** gnomAD strata, as well as **disordered regions (`AlphaFold pLDDT < 50`, `n = 167`: `0.9585` vs. `0.9549`)**.
- **ClinGen ACMG/AMP `PP3/BP4` Calibration & Structure-Aware Routing:**
  - Under Pejaver et al. (2022) local likelihood ratio thresholds, `pLM-ClinVarProbe` reaches **`PP3_Strong` ($\text{LR}^+ \ge 18.7$, peak `49.7`)** with **`85.6%` actionable clinical yield** and Brier reliability error `0.00073`.
  - Structure-aware `SaProt-650M-AF2` improves zero-shot discrimination by **`+0.0425` AUC** (`0.9360` vs. `0.8935`) when AlphaFold `3Di` tokens are available (`n = 646`), but drops by **`-0.1657` AUC** (`0.7591` vs. `0.9248`) when absent (`n = 1,197`), motivating confidence-gated structural routing.
- **Independent ProteinGym v1.3 Human DMS Validation:**
  - Direct gene-excluded evaluation on `6,758` mutants across `17` human clinical DMS assays yields mean Spearman **`ρ = 0.4729`** vs. zero-shot `ESM-2 650M` (`0.4747`), outperforming zero-shot on `10/17` assays. Across all `96` human DMS assays, `ESM-2 650M` (`ρ = 0.463`) outperforms `ESM-2 3B` (`0.447`), `ESM-2 15B` (`0.437`), `EVE` (`0.457`), and `ESM-1b` (`0.439`).

---

## Repository Structure

```text
transfer-learning-plms/
├── configs/
│   └── default_config.yaml                  # Pipeline & hyperparameter configuration
├── docs/
│   └── REPRODUCIBILITY.md                   # End-to-end local CPU + Colab GPU guide
├── notebooks/
│   ├── colab_esm2_650m_and_prott5_extraction.ipynb  # Discovery ESM-2 650M extraction (n = 1,843)
│   ├── colab_step2_scaling_35m_150m.ipynb           # Scaling-law ESM-2 35M & 150M (n = 1,843)
│   ├── colab_scaled_10k_esm2_650m.ipynb             # Confirmatory ESM-2 650M scalars (n = 10,000)
│   └── colab_phase3_prott5_saprot_and_dms.ipynb     # ProtT5-XL, SaProt-650M-AF2 & 17 DMS assays
├── results/
│   ├── figures/                             # Publication-ready vector PDF (TrueType) & PNG figures
│   └── metrics/                             # Benchmark CSV/JSON tables & bootstrap statistics
├── src/plm_probe/
│   ├── data_clinvar.py                      # NCBI ClinVar GRCh38 curation & empirical stats
│   ├── sequences_uniprot.py                 # Canonical human UniProtKB mapping & WT verification
│   ├── features_physicochem.py              # Grantham (1974), BLOSUM62 & biophysical descriptors
│   ├── features_conservation.py             # UCSC hg38 phyloP100way & phastCons100way fetcher
│   ├── embeddings_esm2.py                   # Frozen ESM-2 extractor with centered sliding window
│   ├── modeling.py                          # Anti-leakage GroupKFold CV & inner-grouped Platt calibration
│   ├── evaluation.py                        # ROC/PRC, calibration, few-shot & bootstrap plotting
│   ├── run_pipeline.py                      # End-to-end CLI entrypoint (`plm-probe`)
│   ├── run_pilot.py                         # Fast local CPU pilot benchmark
│   ├── run_shortcut_free_audit.py           # Shortcut-free ablation & paired bootstrap suite
│   ├── run_scaling_and_sota_benchmark.py    # ESM-2 scaling law & AlphaMissense comparison
│   ├── run_full_sota_suite.py               # Multi-predictor shared-intersection SOTA benchmark
│   ├── run_10k_confirmatory.py              # 10,000-variant homology-clustered & temporal evaluation
│   ├── run_master_q1_enhancements.py        # Pfam superfamilies, within-gene, gnomAD, pLDDT, ACMG & SHAP
│   └── run_phase3_eval.py                   # Multi-backbone universality & direct 17-assay DMS evaluation
├── tests/
│   └── test_plm_probe.py                    # Unit tests for invariants, anti-leakage CV & features
├── .github/workflows/ci.yml                 # Automated pytest CI workflow
├── pyproject.toml                           # Package definition & CLI entrypoints
└── LICENSE                                  # MIT License
```

---

## Installation

Python 3.11+ is required. Using [`uv`](https://docs.astral.sh/uv/) or standard `pip`:

```bash
git clone https://github.com/MrOnie/pLM-ClinVarProbe.git
cd pLM-ClinVarProbe

# Core package (local CPU modeling, evaluation, and plotting)
pip install -e ".[dev]"

# Optional: include PyTorch + Transformers for local pLM feature extraction
pip install -e ".[plm,dev]"
```

Verify the installation with the unit test suite:

```bash
pytest -v
```

---

## Reproducing the Benchmarks

All heavy GPU feature extraction (`ESM-2`, `ProtT5-XL`, `SaProt-650M-AF2`) is packaged into self-contained Google Colab T4 notebooks under `notebooks/` (requiring ~31 minutes for the full 10,000-variant cohort on a free T4 GPU). All downstream modeling, statistical testing, calibration, and figure generation run on a standard local CPU in minutes.

```bash
# 1. Discovery scaling law & AlphaMissense benchmark (n = 1,843)
python -m plm_probe.run_scaling_and_sota_benchmark

# 2. Shortcut-free ablation & paired bootstrap significance tests
python -m plm_probe.run_shortcut_free_audit

# 3. Full shared-intersection SOTA benchmark (REVEL, AlphaMissense, CADD, PolyPhen-2, SIFT, PrimateAI)
python -m plm_probe.run_full_sota_suite

# 4. Confirmatory 10,000-variant homology-clustered & temporal holdout benchmark
python -m plm_probe.run_10k_confirmatory

# 5. Superfamily CV, within-gene AUC, gnomAD, AlphaFold pLDDT, ClinGen PP3/BP4 & TreeSHAP
python -m plm_probe.run_master_q1_enhancements

# 6. Multi-backbone universality (ESM-2, ProtT5-XL, SaProt) & direct 17-assay ProteinGym DMS
python -m plm_probe.run_phase3_eval
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for detailed hardware requirements, external data download links, and step-by-step instructions.

---

## Citation

If you use `pLM-ClinVarProbe` or its benchmarks in your research, please cite:

```bibtex
@article{martinez2026plmclinvarprobe,
  author  = {Mart{\'i}nez, Ronie},
  title   = {Disentangling Evolutionary Signal from Ascertainment Shortcuts in Frozen Protein Language Model Probes for Clinical Missense Variant Classification},
  year    = {2026},
  note    = {Departamento de Inform{\'a}tica y Ciencias de la Computaci{\'o}n (DICC), Escuela Polit{\'e}cnica Nacional, Quito, Ecuador}
}
```

---

## License

This project is released under the [MIT License](LICENSE). Copyright (c) 2026 Ronie Martínez.
