"""Anti-leakage splitting, ablation studies, few-shot curves, and model training."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_gene_family_groups(genes: pd.Series) -> pd.Series:
    """Create conservative gene-family prefix groups to reduce paralog leakage (e.g. MYH6/MYH7 -> MYH)."""
    def _prefix(g: str) -> str:
        if not isinstance(g, str):
            return "UNK"
        m = re.match(r"^([A-Z]+)", g.upper())
        if not m:
            return g.upper()
        p = m.group(1)
        return p[:4] if len(p) >= 4 else p
    return genes.map(_prefix)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute ECE across equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < (bins[i + 1] if i < n_bins - 1 else 1.01))
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute comprehensive classification and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(metric_fn(y_true[idx], y_prob[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def build_feature_sets(
    tabular_df: pd.DataFrame,
    emb_npz: dict[str, np.ndarray],
    phys_cols: list[str],
    cons_cols: list[str],
) -> dict[str, np.ndarray]:
    """Build named feature matrices for systematic ablation."""
    llr_masked = emb_npz["llr_masked"].reshape(-1, 1).astype(np.float32)
    llr_wt = emb_npz["llr_wt"].reshape(-1, 1).astype(np.float32)
    l2_norm = emb_npz["l2_norm"].reshape(-1, 1).astype(np.float32)
    cos_dist = emb_npz["cos_dist"].reshape(-1, 1).astype(np.float32)
    entropy_wt = emb_npz["entropy_wt"].reshape(-1, 1).astype(np.float32)
    prob_wt = emb_npz["prob_wt_masked"].reshape(-1, 1).astype(np.float32)
    prob_mut = emb_npz["prob_mut_masked"].reshape(-1, 1).astype(np.float32)

    h_wt = emb_npz["h_wt"].astype(np.float32)
    delta_h = emb_npz["delta_h"].astype(np.float32)

    phys = tabular_df[phys_cols].to_numpy(dtype=np.float32)
    cons = tabular_df[cons_cols].to_numpy(dtype=np.float32)
    plm_scalars = np.hstack([llr_masked, llr_wt, l2_norm, cos_dist, entropy_wt, prob_wt, prob_mut])

    return {
        "Physicochem_only": phys,
        "Conservation_only": cons,
        "pLM_scalars_only": plm_scalars,
        "pLM_delta_h": delta_h,
        "pLM_h_wt_only": h_wt,
        "pLM_scalars+Phys+Cons": np.hstack([plm_scalars, phys, cons]),
        "pLM_delta_h+scalars+Phys+Cons": np.hstack([delta_h, plm_scalars, phys, cons]),
        "pLM_full_concat": np.hstack([h_wt, delta_h, plm_scalars, phys, cons]),
    }


def make_estimator(kind: str, use_pca: bool = False, seed: int = 42, pca_components: int = 64):
    """Create a regularized tabular estimator with leakage-safe preprocessing inside Pipeline."""
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_components, random_state=seed)))

    if kind == "logistic_l2":
        steps.append(("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)))
    elif kind == "logistic_l1":
        steps.append(("clf", LogisticRegression(penalty="l1", solver="saga", C=0.2, max_iter=1000, random_state=seed)))
    elif kind == "lgbm":
        steps.append(("clf", LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=4,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )))
    else:
        raise ValueError(f"Unknown estimator kind: {kind}")
    return Pipeline(steps)


def run_grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_kind: str = "lgbm",
    n_splits: int = 5,
    use_pca: bool = False,
    pca_components: int = 64,
    seed: int = 42,
    calibrate: bool = False,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Run out-of-fold GroupKFold CV and return OOF predicted probabilities and per-fold metrics."""
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=np.float32)
    fold_metrics = []

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups)):
        actual_pca = min(pca_components, X.shape[1], len(tr_idx) - 1) if use_pca else pca_components
        est = make_estimator(model_kind, use_pca=use_pca and X.shape[1] > actual_pca, seed=seed + fold, pca_components=actual_pca)
        if calibrate:
            tr_groups = groups[tr_idx]
            if len(np.unique(tr_groups)) >= 3:
                inner_cv = list(GroupKFold(n_splits=3).split(X[tr_idx], y[tr_idx], tr_groups))
                est = CalibratedClassifierCV(est, method="sigmoid", cv=inner_cv)
            else:
                est = CalibratedClassifierCV(est, method="sigmoid", cv=3)
        est.fit(X[tr_idx], y[tr_idx])
        probs = est.predict_proba(X[te_idx])[:, 1]
        oof[te_idx] = probs
        fm = compute_metrics(y[te_idx], probs)
        fm["fold"] = fold
        fm["n_test"] = int(len(te_idx))
        fm["n_test_genes"] = int(len(np.unique(groups[te_idx])))
        fold_metrics.append(fm)

    return oof, fold_metrics


def run_few_shot_curve(
    X: np.ndarray,
    y: np.ndarray,
    genes: np.ndarray,
    shot_sizes: list[int],
    n_repeats: int = 5,
    seed: int = 42,
    use_pca: bool = True,
) -> pd.DataFrame:
    """Evaluate few-shot cross-protein adaptation using disjoint gene pools."""
    rng = np.random.default_rng(seed)
    unique_genes = np.unique(genes)
    records = []

    for rep in range(n_repeats):
        perm = rng.permutation(unique_genes)
        n_test_genes = max(1, int(0.30 * len(unique_genes)))
        test_genes = set(perm[:n_test_genes])
        pool_genes = perm[n_test_genes:]

        te_mask = np.isin(genes, list(test_genes))
        pool_idx = np.where(~te_mask)[0]
        if len(np.unique(y[te_mask])) < 2:
            continue

        for k in shot_sizes:
            if k > len(pool_idx):
                continue
            # Stratified subsampling from disjoint training genes
            pos_pool = pool_idx[y[pool_idx] == 1]
            neg_pool = pool_idx[y[pool_idx] == 0]
            half = k // 2
            if len(pos_pool) < half or len(neg_pool) < (k - half):
                continue
            tr_pos = rng.choice(pos_pool, size=half, replace=False)
            tr_neg = rng.choice(neg_pool, size=k - half, replace=False)
            tr_idx = np.concatenate([tr_pos, tr_neg])

            actual_pca = min(32, X.shape[1], max(2, k // 2))
            est = make_estimator(
                "logistic_l2",
                use_pca=use_pca and X.shape[1] > 40,
                seed=seed + rep,
                pca_components=actual_pca,
            )
            est.fit(X[tr_idx], y[tr_idx])
            probs = est.predict_proba(X[te_mask])[:, 1]
            m = compute_metrics(y[te_mask], probs)
            m.update({"k_train": k, "repeat": rep, "n_train_genes": int(len(np.unique(genes[tr_idx])))})
            records.append(m)

    return pd.DataFrame(records)
