# Package Architecture & Technical Reference

This document details the software architecture, module responsibilities, feature schemas, anti-leakage cross-validation design, and calibrated ClinGen ACMG/AMP `PP3/BP4` thresholds implemented in `pLM-ClinVarProbe`.

---

## 1. Module Overview (`src/plm_probe/`)

| Module | Responsibility |
| :--- | :--- |
| `__init__.py` | Package version (`0.2.0`) and public clinical/statistical API exports. |
| `data_clinvar.py` | Streaming parser for GRCh38 NCBI ClinVar `variant_summary.txt.gz`, empirical VUS accounting, $\ge 2$-star binary filtering, and deduplication. |
| `sequences_uniprot.py` | Reviewed canonical human (`organism_id:9606 AND reviewed:true`) UniProtKB fetcher and strict wild-type residue identity verification (`sequence[prot_pos - 1] == wt_aa`). |
| `features_physicochem.py` | Continuous Grantham (1974) distance, BLOSUM62, Kyte–Doolittle hydrophobicity, side-chain charge (pH 7.4), volume, polarity, composition, and structural residue indicators. |
| `features_conservation.py` | Multi-threaded UCSC Genome Browser `hg38` REST client with persistent JSON caching for `phyloP100way` and `phastCons100way`. |
| `embeddings_esm2.py` | Centered sliding-window cropping ($L_{\max} = 1{,}022$) and frozen `ESM-2` extraction (`h_wt`, `delta_h`, `llr_masked`, `llr_wt`, `entropy_wt`, `prob_wt_masked`, `prob_mut_masked`). |
| `modeling.py` | Leakage-safe `scikit-learn` `Pipeline` builders (`SimpleImputer` → `StandardScaler` → optional `PCA` → `LogisticRegression` / `LGBMClassifier`), `GroupKFold` outer splits, nested `GroupKFold(3)` Platt calibration, and few-shot learning curves. |
| `stats_delong.py` | Exact analytical Fast DeLong paired ROC-AUC test (`delong_paired_test`) for correlated predictors (DeLong et al., 1988; Sun & Xu, 2014). |
| `clinical_inference.py` | Shortcut-free column validation (`validate_shortcut_free_columns`), confidence-gated `3Di` routing (`gate_3di_scalars`), and calibrated ClinGen ACMG/AMP `PP3/BP4` tier assignment (`ClinGenThresholds`, `assign_acmg_pp3_bp4_tier`, `summarize_acmg_tiers`). |
| `evaluation.py` | Vector TrueType PDF (`pdf.fonttype = 42`) and 300 DPI PNG plotting utilities for ROC/PR curves, ablations, few-shot adaptation, and reliability diagrams. |
| `run_pipeline.py` | Entry-point CLI (`plm-probe`) supporting `--stage {data,features,embed,eval,predict-acmg,all}`. |
| `run_pilot.py` | Fast 250-variant local CPU smoke benchmark (`ESM-2 35M`, 256-aa centered window) and discovery tabular baselines. |
| `run_shortcut_free_audit.py` | Discovery cohort (`n = 1,843`) shortcut-free ablation, 2,000-resample paired bootstrap tests, and hard-subset stratification. |
| `run_scaling_and_sota_benchmark.py` | Matched `ESM-2` scaling law (`35M → 150M → 650M`) and coordinate-matched AlphaMissense benchmark (`n = 1,816`). |
| `run_full_sota_suite.py` | Discovery shared-intersection comparison (`n = 1,650`) across AlphaMissense, REVEL, CADD, PolyPhen-2, SIFT, and PrimateAI. |
| `run_10k_confirmatory.py` | Confirmatory `10,000`-variant homology-clustered benchmark (`1,012` 5-mer clusters; `n = 8,849` shared intersection) with exact paired DeLong tests. |
| `run_clinical_validation.py` | Deterministic `451`-superfamily Pfam + 5-mer CV, discovery-disjoint checks, within-gene ROC-AUC (`157` genes), MAF-free `gnomAD` and AlphaFold `pLDDT` stratifications, dual-criterion `VariationID` prospective splits, `102,038` synonymous negative controls, TreeSHAP, Decision Curve Analysis, and ClinGen `PP3/BP4` calibration. |
| `run_phase3_eval.py` | Cross-architecture universality (`ESM-2 650M`, `ProtT5-XL`, `SaProt-650M-AF2`), confidence-gated `3Di` structural router, and gene-excluded evaluation on `17` human clinical ProteinGym v1.3 DMS assays (`6,758` mutants). |

---

## 2. Feature Set Taxonomy & Anti-Shortcut Guarantees

To prevent **Type 2 circularity** (gene-identity memorization) and **ACMG/AMP double-counting** (confounding computational `PP3/BP4` evidence with population frequency `PM2/BA1/BS1` criteria), features are partitioned strictly into mutation-centric versus context-proxy subsets:

1. **Shortcut-Free Mutation Scalars (`pLM_mut` — 3 features in 10k; 5 in 1.8k):**
   - `llr_masked`: Masked-marginal log-likelihood ratio $\log P(a_{\text{mut}} \mid \mathbf{x}_{\setminus i_0}) - \log P(a_{\text{wt}} \mid \mathbf{x}_{\setminus i_0})$.
   - `llr_wt`: Unmasked wild-type marginal log-likelihood ratio.
   - `prob_mut_masked`: Masked-marginal probability assigned to the mutant residue $P(a_{\text{mut}} \mid \mathbf{x}_{\setminus i_0})$.
   - *(Discovery 3-pass only)* `l2_norm` ($\|\Delta\mathbf{h}\|_2$) and `cos_dist` ($1 - \cos(\mathbf{h}_{\text{wt}}, \mathbf{h}_{\text{mut}})$).
2. **Confidence-Gated Structure-Aware Scalars (`gate_3di_scalars`):**
   - $\mathbb{I}[\text{has\_3di}] \cdot [\text{llr\_masked}^{\text{SaProt}}, \text{llr\_wt}^{\text{SaProt}}, \text{prob\_mut\_masked}^{\text{SaProt}}]$, zeroing out `#` structure-masked fallback entries in proteins without single-fragment AlphaFold DB structures.
3. **Clean Physicochemical Descriptors (`Phys_clean` — 15 features):**
   - `grantham`, `blosum62`, `delta_hydrophobicity`, `abs_delta_hydrophobicity`, `delta_charge`, `abs_delta_charge`, `delta_volume`, `abs_delta_volume`, `delta_polarity`, `delta_composition`, `wt_is_gly`, `mut_is_pro`, `pro_or_gly_change`, `cys_change`, `aromatic_change`.
4. **Phylogenetic Conservation (`Cons` — 2 features):**
   - `phyloP100way` and `phastCons100way`.
5. **Excluded Context / Shortcut / Population Features (`SHORTCUT_FORBIDDEN_FEATURES`):**
   - `h_wt` ($\mathbb{R}^d$ wild-type embedding), `log_seq_len`, `rel_prot_pos`, `entropy_wt`, `prob_wt_masked`, and all `gnomAD` allele frequencies (`gnomad_exome_af`, `af`, `maf`).

---

## 3. Embedding Archive Schemas (`data/embeddings/*.npz`)

- **Discovery full 3-pass archives (`esm2_{35m_full,150m_full,650m}_embeddings.npz`, `prott5_xl_1843_embeddings.npz`, `saprot_650m_1843_embeddings.npz`):**
  - `variant_id` (`(1843,)` string), `model_name` (`(1,)` string), `h_wt` (`(1843, d)` `float16`), `delta_h` (`(1843, d)` `float16`), `llr_masked`, `llr_wt`, `l2_norm`, `cos_dist`, `entropy_wt`, `prob_wt_masked`, `prob_mut_masked` (`(1843,)` `float32`), plus `has_3di` (`(1843,)` `int32` in `saprot_650m_1843_embeddings.npz`).
- **Confirmatory & DMS compact 2-pass archives (`esm2_650m_10k_embeddings.npz`, `esm2_650m_proteingym_17dms.npz`):**
  - `variant_id` (`(N,)` string), `model_name` (`(1,)` string), `llr_masked`, `llr_wt`, `entropy_wt`, `prob_wt_masked`, `prob_mut_masked` (`(N,)` `float32`).

---

## 4. Operational ClinGen ACMG/AMP `PP3/BP4` Thresholds

Calibrated on out-of-superfamily predictions (`n = 9,294`; nested inner 3-fold `GroupKFold` Platt sigmoid scaling; 10% prior prevalence following Pejaver et al., *AJHG* 2022):

| ACMG/AMP Tier | Calibrated Probability Interval | Target $\text{LR}^+$ | Empirical $\text{LR}^+$ (`AF < 1e-3`, `n = 7,463`) | Observed % Pathogenic (`AF < 1e-3`) |
| :--- | :---: | :---: | :---: | :---: |
| `PP3_Strong` | $p \ge 0.952$ | $\ge 18.7$ | **38.52** | **98.45%** (`1,966 / 1,997`) |
| `PP3_Moderate` | $0.813 \le p < 0.952$ | $[4.33, 18.7)$ | **8.24** | **93.13%** (`1,261 / 1,354`) |
| `PP3_Supporting` | $0.713 \le p < 0.813$ | $[2.08, 4.33)$ | **3.33** | **84.58%** (`395 / 467`) |
| `Indeterminate` | $0.398 < p < 0.713$ | $(0.48, 2.08)$ | 1.05 | 63.32% (`637 / 1,006`) |
| `BP4_Supporting` | $0.241 < p \le 0.398$ | $(0.23, 0.48]$ | **0.32** | **34.60%** (`182 / 526`) |
| `BP4_Moderate` | $p \le 0.241$ | $\le 0.23$ | **0.064** | **9.56%** (`202 / 2,113`) |
