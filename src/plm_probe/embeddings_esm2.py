"""Frozen ESM-2 embedding perturbation and masked-marginal LLR extractor.

Supports centered sliding-window cropping for proteins > max_context_len (1022 aa)
and saves compact .npz archives usable across local CPU and Google Colab GPU runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer


def crop_window(seq: str, pos_0based: int, max_len: int = 1022) -> tuple[str, int]:
    """Return a centered window of length <= max_len around pos_0based and the adjusted index."""
    n = len(seq)
    if n <= max_len:
        return seq, pos_0based
    half = max_len // 2
    start = max(0, pos_0based - half)
    end = start + max_len
    if end > n:
        end = n
        start = n - max_len
    return seq[start:end], pos_0based - start


def _aa_token_id(tokenizer, aa: str) -> int:
    tid = tokenizer.convert_tokens_to_ids(aa)
    if tid is None or tid == tokenizer.unk_token_id:
        raise ValueError(f"Unknown amino acid token: {aa}")
    return tid


@torch.inference_mode()
def extract_esm2_features(
    df: pd.DataFrame,
    model_name: str,
    out_path: Path,
    max_context_len: int = 1022,
    device: str = "cpu",
    save_every: int = 250,
    compute_mut_embedding: bool = True,
) -> Path:
    """Extract frozen ESM-2 representations and masked-marginal LLRs for each variant row."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = np.load(out_path, allow_pickle=True)
        if len(existing["variant_id"]) == len(df) and np.array_equal(existing["variant_id"], df["variant_id"].values):
            print(f"[ESM-2] Loaded cached embeddings: {out_path} (n={len(df)})")
            return out_path

    print(f"[ESM-2] Loading model '{model_name}' on device='{device}' ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.to(device)
    model.eval()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    hidden_dim = model.config.hidden_size
    n = len(df)
    h_wt = np.zeros((n, hidden_dim), dtype=np.float32)
    delta_h = np.zeros((n, hidden_dim), dtype=np.float32)
    llr_masked = np.zeros(n, dtype=np.float32)
    llr_wt = np.zeros(n, dtype=np.float32)
    l2_norm = np.zeros(n, dtype=np.float32)
    cos_dist = np.zeros(n, dtype=np.float32)
    entropy_wt = np.zeros(n, dtype=np.float32)
    prob_wt_masked = np.zeros(n, dtype=np.float32)
    prob_mut_masked = np.zeros(n, dtype=np.float32)

    # Cache unmasked WT forward passes per cropped sequence window to avoid redundant inference on multi-variant genes.
    wt_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    max_cache_items = 300

    aa_ids = [_aa_token_id(tokenizer, a) for a in "ACDEFGHIKLMNPQRSTVWY"]
    mask_token_id = tokenizer.mask_token_id

    for idx, row in enumerate(tqdm(df.itertuples(index=False), total=n, desc=f"ESM-2 ({model_name.split('/')[-1]})")):
        seq = row.sequence
        pos0 = int(row.prot_pos) - 1
        wt_aa = row.wt_aa
        mut_aa = row.mut_aa

        win_seq, wpos = crop_window(seq, pos0, max_len=max_context_len)
        wt_tid = _aa_token_id(tokenizer, wt_aa)
        mut_tid = _aa_token_id(tokenizer, mut_aa)

        # 1. Wild-type unmasked pass (cached per cropped sequence window)
        if win_seq in wt_cache:
            wt_hs_all, wt_logits_all = wt_cache[win_seq]
        else:
            enc_wt = tokenizer(win_seq, return_tensors="pt", add_special_tokens=True)
            input_ids_wt = enc_wt["input_ids"].to(device)
            out_wt = model(input_ids=input_ids_wt, output_hidden_states=True)
            # Strip <cls> (0) and <eos> (-1)
            wt_hs_all = out_wt.hidden_states[-1][0, 1:-1, :].float().cpu().numpy().astype(np.float16)
            wt_logits_all = out_wt.logits[0, 1:-1, :].float().cpu().numpy().astype(np.float16)
            if len(wt_cache) < max_cache_items:
                wt_cache[win_seq] = (wt_hs_all, wt_logits_all)

        hw = wt_hs_all[wpos].astype(np.float32)
        h_wt[idx] = hw

        lw_vec = wt_logits_all[wpos].astype(np.float32)
        lw_sub = lw_vec[aa_ids]
        lw_logp = lw_vec - np.log(np.sum(np.exp(lw_sub - np.max(lw_sub)))) - np.max(lw_sub)
        llr_wt[idx] = lw_logp[mut_tid] - lw_logp[wt_tid]

        # 2. Masked-marginal pass (Meier et al., 2021)
        enc_m = tokenizer(win_seq, return_tensors="pt", add_special_tokens=True)
        input_ids_m = enc_m["input_ids"].to(device)
        input_ids_m[0, wpos + 1] = mask_token_id
        out_m = model(input_ids=input_ids_m, output_hidden_states=False)
        lm_vec = out_m.logits[0, wpos + 1, :].float().cpu().numpy()
        lm_sub = lm_vec[aa_ids]
        lm_log_z = np.max(lm_sub) + np.log(np.sum(np.exp(lm_sub - np.max(lm_sub))))
        lm_logp_aa = lm_sub - lm_log_z
        lm_probs_aa = np.exp(lm_logp_aa)
        entropy_wt[idx] = -float(np.sum(lm_probs_aa * lm_logp_aa))
        p_wt = float(lm_vec[wt_tid] - lm_log_z)
        p_mut = float(lm_vec[mut_tid] - lm_log_z)
        prob_wt_masked[idx] = np.exp(p_wt)
        prob_mut_masked[idx] = np.exp(p_mut)
        llr_masked[idx] = p_mut - p_wt

        # 3. Mutant pass for delta_h = h_mut(i) - h_wt(i)
        if compute_mut_embedding:
            mut_seq = win_seq[:wpos] + mut_aa + win_seq[wpos + 1 :]
            enc_mut = tokenizer(mut_seq, return_tensors="pt", add_special_tokens=True)
            input_ids_mut = enc_mut["input_ids"].to(device)
            out_mut = model(input_ids=input_ids_mut, output_hidden_states=True)
            hm = out_mut.hidden_states[-1][0, wpos + 1, :].float().cpu().numpy()
            dh = hm - hw
            delta_h[idx] = dh
            l2_norm[idx] = float(np.linalg.norm(dh))
            denom = (float(np.linalg.norm(hw)) * float(np.linalg.norm(hm))) + 1e-8
            cos_dist[idx] = float(1.0 - np.dot(hw, hm) / denom)

        if save_every and (idx + 1) % save_every == 0:
            np.savez_compressed(
                out_path.with_suffix(".partial.npz"),
                last_idx=idx + 1,
                variant_id=df["variant_id"].values,
            )

    np.savez_compressed(
        out_path,
        model_name=np.array([model_name]),
        variant_id=df["variant_id"].values,
        h_wt=h_wt.astype(np.float16),
        delta_h=delta_h.astype(np.float16),
        llr_masked=llr_masked,
        llr_wt=llr_wt,
        l2_norm=l2_norm,
        cos_dist=cos_dist,
        entropy_wt=entropy_wt,
        prob_wt_masked=prob_wt_masked,
        prob_mut_masked=prob_mut_masked,
    )
    partial = out_path.with_suffix(".partial.npz")
    if partial.exists():
        partial.unlink()
    print(f"[ESM-2] Saved embeddings to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path
