"""
src/utils/finetune_utils.py

Shared finetuning utilities: training loops, evaluation, checkpoint saving, backbone loading.

Usage in finetune scripts:
    from src.utils.finetune_utils import (
        load_backbone, train_one_epoch, validate_multilabel,
        evaluate_binary, save_checkpoint,
    )
"""

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast


# ── Backbone loading ───────────────────────────────────────────────────────────

_SIZE_CONFIGS = {
    'tiny':  {'d_model': 256,  'num_layers': 4},
    'small': {'d_model': 512,  'num_layers': 6},
    'base':  {'d_model': 768,  'num_layers': 12},
    'large': {'d_model': 1024, 'num_layers': 24},
    'xl':    {'d_model': 2048, 'num_layers': 24},
}


def load_backbone(ckpt_path: str, size: str, patch_size: int = 8):
    """
    Load PatchMamba1MultiChannelEncoder from a pretrain checkpoint.
    Handles patch_reconstruct key mismatch automatically.
    Returns (backbone, d_model, num_layers).
    """
    from src.models.mamba1_multichannel import PatchMamba1MultiChannelEncoder
    ckpt = torch.load(ckpt_path, weights_only=False, map_location='cpu')
    cfg  = ckpt.get('config', {})
    d_model    = cfg.get('d_model',    _SIZE_CONFIGS[size]['d_model'])
    num_layers = cfg.get('num_layers', _SIZE_CONFIGS[size]['num_layers'])
    backbone   = PatchMamba1MultiChannelEncoder(
        d_model=d_model, num_layers=num_layers, patch_size=patch_size)
    state = {k: v for k, v in ckpt.get('model', ckpt).items()
             if not k.startswith('patch_reconstruct')}
    backbone.load_state_dict(state, strict=False)
    logging.getLogger(__name__).info(
        f"Backbone loaded: d_model={d_model} num_layers={num_layers} from {ckpt_path}")
    return backbone, d_model, num_layers


# ── Training loop ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scaler, scheduler, criterion,
                    device, amp_dtype, use_scaler, logger,
                    epoch, total_epochs, phase, accum_steps=1, log_interval=100):
    """
    Generic AMP training loop with gradient accumulation and grad clipping.

    Handles both 4-tuple (sigs, ch_ids, ch_mask, labels) and
    5-tuple (sigs, ch_ids, ch_mask, labels, extra) loaders.

    Scheduler is stepped per gradient update — use OneCycleLR or CosineAnnealingLR
    configured with steps_per_epoch, not epoch-level scheduling.

    Returns mean training loss.
    """
    model.train()
    total_loss = 0.0

    for i, batch in enumerate(loader):
        signals = batch[0].to(device)
        ch_ids  = batch[1].to(device)
        ch_mask = batch[2].to(device)
        labels  = batch[3].to(device)

        with autocast(device_type='cuda', dtype=amp_dtype):
            logits = model(signals, ch_ids, ch_mask)
            loss   = criterion(logits, labels) / accum_steps

        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (i + 1) % accum_steps == 0:
            if use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
            else:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step(); optimizer.zero_grad(); scheduler.step()

        total_loss += loss.item() * accum_steps
        if i % log_interval == 0:
            logger.info(
                f"Phase {phase} | Epoch [{epoch:03d}/{total_epochs:03d}] | "
                f"Step [{i:04d}/{len(loader):04d}] | "
                f"Loss: {loss.item() * accum_steps:.6f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e}"
            )

    return total_loss / len(loader)


# ── Validation loops ───────────────────────────────────────────────────────────

def validate_multilabel(model, loader, criterion, device, amp_dtype,
                         compute_metrics_fn):
    """
    Validation loop for multilabel tasks (Track A multilabel, Track D PTB-XL).

    compute_metrics_fn: callable(labels_np, probs_np) -> dict with 'macro_auroc'
    Returns (metrics_dict, labels_np, probs_np).
    """
    model.eval()
    losses, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for signals, ch_ids, ch_mask, labels in loader:
            signals = signals.to(device)
            ch_ids  = ch_ids.to(device)
            ch_mask = ch_mask.to(device)
            labels  = labels.to(device)
            with autocast(device_type='cuda', dtype=amp_dtype):
                logits = model(signals, ch_ids, ch_mask)
                loss   = criterion(logits, labels)
            losses.append(loss.item())
            all_probs.extend(torch.sigmoid(logits).cpu().float().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    labels_np = np.array(all_labels)
    probs_np  = np.array(all_probs)
    metrics = compute_metrics_fn(labels_np, probs_np)
    metrics['loss'] = float(np.mean(losses))
    return metrics, labels_np, probs_np


def evaluate_binary(model, loader, device, amp_dtype, threshold=None,
                    threshold_criterion='challenge_score', return_arrays=False):
    """
    Evaluation loop for binary classification (Track B VTaC, Track C v22vtach).

    Handles 4-tuple and 5-tuple (with event ID) loaders.
    threshold: if None, finds best threshold using threshold_criterion.
    threshold_criterion: 'challenge_score' or 'balanced'
        'challenge_score' — maximize (TP+TN)/(TP+TN+FP+5*FN)  [PhysioNet VT]
        'balanced'        — maximize (sens + spec) / 2
    return_arrays: if True, returns (metrics, labels_np, scores_np) for bootstrap CI.

    Returns metrics dict, or (metrics, labels_np, scores_np) if return_arrays=True.
    """
    from src.utils.metrics import compute_binary_metrics
    model.eval()
    all_labels, all_scores, losses = [], [], []
    loss_fn = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for batch in loader:
            signals = batch[0].to(device)
            ch_ids  = batch[1].to(device)
            ch_mask = batch[2].to(device)
            labels  = batch[3].to(device)
            with autocast(device_type='cuda', dtype=amp_dtype):
                logits = model(signals, ch_ids, ch_mask)
                loss   = loss_fn(logits, labels)
            losses.append(loss.item())
            all_scores.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    labels_np = np.array(all_labels)
    scores_np = np.array(all_scores)
    m = compute_binary_metrics(labels_np, scores_np, threshold=threshold,
                               threshold_criterion=threshold_criterion)
    m['loss'] = float(np.mean(losses))
    if return_arrays:
        return m, labels_np, scores_np
    return m


# ── Checkpoint saving ──────────────────────────────────────────────────────────

def save_checkpoint(ckpt_dir, model, optimizer, scheduler, scaler,
                    epoch, best_metric, phase, is_best=False, extra=None):
    """
    Save latest.pth; also saves best_model.pth if is_best.
    extra: optional dict of additional keys merged into the state dict
           (e.g. {'best_macro_auroc': val, 'label_names': LABEL_NAMES} for
           backward compatibility with resume logic in multilabel scripts).
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    state = {
        'epoch': epoch, 'phase': phase, 'best_metric': best_metric,
        'model':     raw.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler else None,
        'scaler':    scaler.state_dict()    if scaler    else None,
    }
    if extra:
        state.update(extra)
    torch.save(state, ckpt_dir / 'latest.pth')
    if is_best:
        torch.save(state, ckpt_dir / 'best_model.pth')
        logging.getLogger(__name__).info(
            f"  → Saved best_model.pth (metric={best_metric:.4f})")
