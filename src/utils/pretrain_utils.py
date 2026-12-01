"""
src/utils/pretrain_utils.py

Shared utilities for pretraining validation.

Each pretrain script keeps its own model forward call (signatures differ between
MAE-only and contrastive variants), then calls compute_pretrain_metrics() to get
per-channel metrics and log_pretrain_metrics() to display them.
"""

import logging
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from src.utils.metrics import pearson_cc_masked, snr_masked

# Channel ID → human-readable name (fixed ordering from process_ecg.py)
CHANNEL_NAMES = {0: 'ECG1w', 1: 'ECG2w', 2: 'ECG3w', 3: 'PPGw', 4: 'AR1w'}


def compute_pretrain_metrics(recons, targets, masks, channel_ids, channel_mask,
                              channel_weights=None):
    """
    Compute per-channel MAE, RMSE, PCC, SNR on masked positions only.

    Args:
        recons        : list of tensors, len = n_channel_slots, each (B, L)
        targets       : (B, n_channel_slots, L)
        masks         : (B, n_channel_slots, L) — True = masked position
        channel_ids   : (B, n_channel_slots)    — channel type 0-4 per slot
        channel_mask  : (B, n_channel_slots) bool — True = slot has real data
        channel_weights: dict {ch_id: float} for weighted mean. Default: uniform 1.0.

    Returns dict with:
        per_channel: {ch_id: {'name', 'mae', 'rmse', 'pcc', 'snr'}}
        mae_mean / rmse_mean / pcc_mean / snr_mean  (weighted across present channels)
        per-channel flat keys for backward compat: mae_ecg2w, pcc_ecg2w, etc.
    """
    if channel_weights is None:
        channel_weights = {i: 1.0 for i in range(5)}

    per_ch_mae  = defaultdict(list)
    per_ch_rmse = defaultdict(list)
    per_ch_pcc  = defaultdict(list)
    per_ch_snr  = defaultdict(list)

    for c_idx, rec in enumerate(recons):
        # Which batch items have this slot populated?
        valid = channel_mask[:, c_idx].bool()   # (B,)
        if not valid.any():
            continue
        # Channel type from first valid batch item (consistent by collation order)
        ch_id = int(channel_ids[valid][0, c_idx].item())

        rec_v  = rec[valid]                   # (n_valid, L)
        tgt_v  = targets[valid, c_idx, :]     # (n_valid, L)
        msk_v  = masks[valid, c_idx, :]       # (n_valid, L) bool

        # Flattened MAE/RMSE across all valid samples × masked positions
        flat_mask = msk_v.reshape(-1).bool()
        pf = rec_v.reshape(-1)[flat_mask]
        tf = tgt_v.reshape(-1)[flat_mask]
        if pf.numel() > 0:
            per_ch_mae[ch_id].append(F.l1_loss(pf, tf).item())
            per_ch_rmse[ch_id].append(float(torch.sqrt(F.mse_loss(pf, tf)).item()))

        # Per-sample PCC/SNR (require signal structure; can't flatten)
        rec_np = rec_v.detach().cpu().float().numpy()
        tgt_np = tgt_v.detach().cpu().float().numpy()
        msk_np = msk_v.detach().cpu().numpy()
        for b in range(rec_np.shape[0]):
            per_ch_pcc[ch_id].append(pearson_cc_masked(rec_np[b], tgt_np[b], msk_np[b]))
            per_ch_snr[ch_id].append(snr_masked(rec_np[b], tgt_np[b], msk_np[b]))

    # Aggregate per channel
    present = sorted(set(per_ch_pcc.keys()) | set(per_ch_mae.keys()))
    per_channel = {}
    for ch_id in present:
        name = CHANNEL_NAMES.get(ch_id, f'ch{ch_id}')
        per_channel[ch_id] = {
            'name': name,
            'mae':  float(np.mean(per_ch_mae[ch_id]))  if per_ch_mae[ch_id]  else 0.0,
            'rmse': float(np.mean(per_ch_rmse[ch_id])) if per_ch_rmse[ch_id] else 0.0,
            'pcc':  float(np.mean(per_ch_pcc[ch_id]))  if per_ch_pcc[ch_id]  else 0.0,
            'snr':  float(np.mean(per_ch_snr[ch_id]))  if per_ch_snr[ch_id]  else 0.0,
        }

    # Weighted mean across present channels
    def _wmean(key):
        vals = [per_channel[c][key] * channel_weights.get(c, 1.0) for c in present]
        wts  = [channel_weights.get(c, 1.0) for c in present]
        return float(np.sum(vals) / np.sum(wts)) if wts else 0.0

    result = {
        'per_channel': per_channel,
        'mae_mean':  _wmean('mae'),
        'rmse_mean': _wmean('rmse'),
        'pcc_mean':  _wmean('pcc'),
        'snr_mean':  _wmean('snr'),
    }
    # Flat backward-compat keys (e.g. mae_ecg2w, pcc_ecg2w)
    for ch_id, stats in per_channel.items():
        suffix = stats['name'].lower()
        result[f'mae_{suffix}']  = stats['mae']
        result[f'rmse_{suffix}'] = stats['rmse']
        result[f'pcc_{suffix}']  = stats['pcc']
        result[f'snr_{suffix}']  = stats['snr']

    return result


def aggregate_pretrain_metrics(losses, ch_batches):
    """
    Merge per-batch outputs from compute_pretrain_metrics into a single result dict.

    Args:
        losses    : list of scalar loss values (one per batch)
        ch_batches: list of dicts returned by compute_pretrain_metrics()

    Returns the same dict format as compute_pretrain_metrics() but averaged across batches.
    """
    result = {'loss': float(np.mean(losses))}
    all_ch_ids = set()
    for m in ch_batches:
        all_ch_ids.update(m['per_channel'].keys())

    per_channel = {}
    for ch_id in sorted(all_ch_ids):
        batches_with_ch = [m for m in ch_batches if ch_id in m['per_channel']]
        if not batches_with_ch:
            continue
        name = batches_with_ch[0]['per_channel'][ch_id]['name']
        per_channel[ch_id] = {
            'name': name,
            **{k: float(np.mean([m['per_channel'][ch_id][k] for m in batches_with_ch]))
               for k in ('mae', 'rmse', 'pcc', 'snr')}
        }
    result['per_channel'] = per_channel

    for k in ('mae_mean', 'rmse_mean', 'pcc_mean', 'snr_mean'):
        vals = [m[k] for m in ch_batches if k in m]
        result[k] = float(np.mean(vals)) if vals else 0.0

    for ch_id, stats in per_channel.items():
        suffix = stats['name'].lower()
        for k in ('mae', 'rmse', 'pcc', 'snr'):
            result[f'{k}_{suffix}'] = stats[k]
    return result


def log_pretrain_metrics(logger, metrics, prefix='Val'):
    """
    Log per-channel and mean reconstruction metrics.

    metrics: output of compute_pretrain_metrics(), merged with {'loss': ...}.
    """
    logger.info(f"  {prefix} Loss: {metrics['loss']:.6f}")
    logger.info(f"  {prefix} per-channel metrics (masked positions):")
    per_ch = metrics.get('per_channel', {})
    col = f"{'Channel':<8}  {'MAE':>10}  {'RMSE':>10}  {'PCC':>8}  {'SNR(dB)':>10}"
    logger.info(f"    {col}")
    logger.info(f"    {'-' * len(col)}")
    for ch_id in sorted(per_ch.keys()):
        s = per_ch[ch_id]
        logger.info(
            f"    {s['name']:<8}  {s['mae']:>10.6f}  {s['rmse']:>10.6f}"
            f"  {s['pcc']:>8.4f}  {s['snr']:>10.2f}"
        )
    logger.info(
        f"    {'MEAN':<8}  {metrics['mae_mean']:>10.6f}  {metrics['rmse_mean']:>10.6f}"
        f"  {metrics['pcc_mean']:>8.4f}  {metrics['snr_mean']:>10.2f}"
    )
