"""
scripts/finetune/finetune_mamba1_mc_multilabel_template.py

TRU-FM-local template for multi-label waveform classification fine-tuning on top of
PatchMamba1MultiChannelEncoder.

This implementation is vendored into TRU-FM and does not import or execute code
from the CSICU-FM repository.  Its existing ICU alarm taxonomy and default input
paths are reference behavior only.  Before use on RITMO, replace the label
adapter/taxonomy and configure a frozen, case-disjoint RITMO LSI split.

8 alarm labels (indices match LABEL_NAMES below):
    0  ventricular  — V TACH, V FIB, R-on-T
    1  asystole     — Asystole, pause
    2  bradycardia  — HR low, brady, V brady
    3  tachycardia  — HR high, ACHY (atrial tachy with HR number)
    4  spo2         — SpO2 low
    5  hemodynamic  — ART/CVP/NBP/MAP pressure alarms
    6  respiratory  — Apnea, ETCO2, RR, no breath
    7  ischemia     — ST segment changes (all leads)

Label construction:
    Each parquet row carries an alarm_name / alarm column.
    We classify the raw alarm string using the regex taxonomy from
    src/data/multilabel_labels.py. The label vector is a (8,) float32 multi-hot
    tensor — a single row CAN have multiple labels (e.g. a row can be
    both ventricular AND ischemia if both alarms fired in that window).

    In practice most rows are single-label — the multi-hot structure is
    for correctness and future expansion.

Label imbalance:
    Each label gets its own pos_weight = n_neg / n_pos (computed per label
    across the training set). Passed as a (N_LABELS,) tensor to
    BCEWithLogitsLoss. Asystole (0.8%) gets the highest weight (~120x).

Two-phase strategy:
    Phase 1 — Linear probe  (default 20 epochs): backbone frozen, head only
    Phase 2 — Full finetune (default 30 epochs): discriminative LR

Primary metric: macro-average AUROC across all 8 labels
               (requires at least one positive example per label in val)
"""

import sys
import os
import re
import argparse
import logging
import random
from datetime import datetime
import zoneinfo
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.amp import autocast, GradScaler

from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from src.models.mamba1_multichannel import (
    PatchMamba1MultiChannelEncoder, _MAMBA_SSM_AVAILABLE
)
from src.models.mamba2_multichannel import PatchMamba2MultiChannelEncoder
from src.models.mamba1_jamba_multichannel import PatchJambaMCEncoder
from src.models.downstream import MultiChannelClassifier
from src.data.multilabel_labels import (
    LABEL_NAMES, N_LABELS, MultiLabelFinetuneDataset, multilabel_collate_fn
)
from src.utils.train_utils import setup_logging, get_amp_config
from src.utils.metrics import compute_multilabel_metrics, bootstrap_multilabel_auroc_ci
from src.utils.finetune_utils import (
    train_one_epoch, validate_multilabel,
    save_checkpoint as _save_checkpoint,
)

RUN_TIMESTAMP = datetime.now(tz=zoneinfo.ZoneInfo("America/New_York")).strftime("%Y%m%d_%H%M%S")

MODEL_SIZES = {
    'tiny':  {'d_model': 256,  'num_layers': 4},
    'small': {'d_model': 512,  'num_layers': 6},
    'base':  {'d_model': 768,  'num_layers': 12},
    'large': {'d_model': 1024, 'num_layers': 24},
    'xl':    {'d_model': 2048, 'num_layers': 24},
}

# Classifier imported from src.models.downstream.MultiChannelClassifier


# ========== METRICS ===========================================================
# compute_multilabel_metrics imported from src.utils.metrics


def log_metrics(logger, metrics: dict, prefix: str):
    logger.info(f"  {prefix} Macro AUROC: {metrics['macro_auroc']:.4f} | "
                f"Macro AUPRC: {metrics['macro_auprc']:.4f}")
    for m in metrics['per_label']:
        if m['auroc'] is None:
            logger.info(f"    {m['name']:<15}: no positives in val")
        else:
            logger.info(
                f"    {m['name']:<15}: AUROC={m['auroc']:.4f}  "
                f"AUPRC={m['auprc']:.4f}  "
                f"Sens={m['sensitivity']:.3f}  Spec={m['specificity']:.3f}  "
                f"TP={m.get('tp',0)} FP={m.get('fp',0)} FN={m.get('fn',0)}"
            )


def save_roc_plots(labels, probs, epoch, phase, run_dir):
    from sklearn.metrics import roc_curve
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for i, name in enumerate(LABEL_NAMES):
        ax     = axes[i]
        y_true = labels[:, i]
        y_prob = probs[:, i]

        if y_true.sum() == 0:
            ax.text(0.5, 0.5, 'no positives', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(name)
            continue

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auroc       = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, color='crimson', lw=1.5, label=f"AUC={auroc:.3f}")
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=0.8)
        ax.set_title(f"{name} (n={int(y_true.sum())})", fontsize=10)
        ax.legend(loc='lower right', fontsize=8)
        ax.set_xlabel("FPR", fontsize=8)
        ax.set_ylabel("TPR", fontsize=8)

    plt.suptitle(f"ROC curves — Phase {phase} Epoch {epoch:03d}", fontsize=13)
    plt.tight_layout()
    plt.savefig(plot_dir / f"roc_phase{phase}_epoch{epoch:03d}.png", dpi=100)
    plt.close()


# ========== CHECKPOINT / TRAIN / VAL ==========================================
# train_one_epoch, validate_multilabel, _save_checkpoint imported from src.utils.finetune_utils

def save_checkpoint(ckpt_dir, model, optimizer, scheduler, scaler,
                    epoch, best_macro_auroc, phase, is_best=False):
    _save_checkpoint(ckpt_dir, model, optimizer, scheduler, scaler,
                     epoch=epoch, best_metric=best_macro_auroc, phase=phase,
                     is_best=is_best,
                     extra={'best_macro_auroc': best_macro_auroc, 'label_names': LABEL_NAMES})


def validate_one_epoch(model, loader, criterion, device, amp_dtype):
    def _compute(labels_np, probs_np):
        return compute_multilabel_metrics(labels_np, probs_np, LABEL_NAMES)
    return validate_multilabel(model, loader, criterion, device, amp_dtype, _compute)


# ========== CLI ===============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Multi-label ICU alarm classification finetuning (Mamba1-MC)")

    parser.add_argument("--data_dir",          type=str,
                        default="data/processed/parquet_output_v22_full")
    parser.add_argument("--output_dir",        type=str, default="experiments/finetune")
    parser.add_argument("--alarm_csv_2024",    type=str,
                        default="data/metadata/alarm_filelog_match_for2024_fileexist(Sheet1).csv")
    parser.add_argument("--alarm_csv_2025",    type=str,
                        default="data/metadata/alarm_filelog_match_for_sampling_2025(Sheet1).csv")
    parser.add_argument("--vtach_csv",         type=str,
                        default="data/metadata/vtach_db_table_DEI(Sheet1).csv")
    parser.add_argument("--max_files",         type=int, default=-1)
    parser.add_argument("--data_seed",         type=int, default=42)
    parser.add_argument("--split_json",        type=str,
                        default="data/splits/v22_split.json",
                        help="Frozen patient split JSON from generate_data_splits.py")
    parser.add_argument("--backbone_ckpt",     type=str, default=None)
    parser.add_argument("--supervised",        action="store_true",
                        help="No pretrained backbone: random-init, skip Phase 1, "
                             "train end-to-end (lower bound for pretraining benefit)")
    parser.add_argument("--resume_dir",        type=str, default=None,
                        help="Resume Phase 2 from an existing run dir. "
                             "Loads checkpoints/latest.pth, skips Phase 1.")
    parser.add_argument("--model_type",        type=str, default="mamba1",
                        choices=["mamba1", "mamba2", "jamba"],
                        help="Backbone: mamba1 (default), mamba2 (SSD, faster), or jamba (hybrid)")
    parser.add_argument("--size",              type=str, default="base",
                        choices=MODEL_SIZES.keys())
    parser.add_argument("--patch_size",        type=int, default=8)
    parser.add_argument("--use_moe",           action='store_true', default=False)
    parser.add_argument("--num_experts",       type=int, default=8)
    parser.add_argument("--top_k",             type=int, default=2)
    parser.add_argument("--phase1_epochs",     type=int, default=20)
    parser.add_argument("--phase2_epochs",     type=int, default=30)
    parser.add_argument("--lr",                type=float, default=1e-3)
    parser.add_argument("--backbone_lr_scale", type=float, default=0.1)
    parser.add_argument("--dropout",           type=float, default=0.1)
    parser.add_argument("--accum_steps",       type=int, default=1)
    parser.add_argument("--batch_size",        type=int, default=64)
    parser.add_argument("--num_workers",       type=int, default=4)
    parser.add_argument("--device",            type=int, default=0)
    parser.add_argument("--early_stop",        action='store_true')
    parser.add_argument("--patience",          type=int, default=10)
    parser.add_argument("--cache_signals",     action='store_true', default=False)
    parser.add_argument("--min_channels",      type=int, default=1)
    parser.add_argument("--label_fraction",    type=float, default=1.0,
                        help="Fraction of training labels to use (0.0-1.0). "
                             "1.0=all, 0.1=10%%. Subsamples train_idx patient-stratified. "
                             "Val/test always use full data.")
    parser.add_argument("--label_seed",        type=int, default=42,
                        help="Random seed for label subsampling. Default: 42")

    return parser.parse_args()


def main():
    args = parse_arguments()
    torch.set_float32_matmul_precision('high')
    amp_dtype, use_scaler = get_amp_config()

    if args.resume_dir is None and args.backbone_ckpt is None and not args.supervised:
        raise ValueError("Either --backbone_ckpt or --resume_dir must be provided.")

    # Resume mode: reuse existing run dir, continue from Phase 1 or Phase 2
    resuming_p2 = False
    resuming_p1 = False
    resume_state = None
    if args.resume_dir:
        run_dir = Path(args.resume_dir)
        run_id  = run_dir.name
        resume_ckpt_path = run_dir / "checkpoints" / "latest.pth"
        if not resume_ckpt_path.exists():
            raise FileNotFoundError(f"No checkpoint found at {resume_ckpt_path}")
        resume_state = torch.load(resume_ckpt_path, map_location='cpu', weights_only=False)
        if resume_state['phase'] == 2:
            resuming_p2 = True
        elif resume_state['phase'] == 1:
            resuming_p1 = True
        else:
            raise ValueError(f"Unknown phase in checkpoint: {resume_state['phase']}")
    else:
        _frac_tag = f"_lf{int(args.label_fraction*100):03d}" if args.label_fraction < 1.0 else ""
        _seed_tag = f"_s{args.data_seed}"
        if args.supervised:
            _ck_tag = "_sup"
        else:
            _m = re.search(r'_(\d{8})_', Path(args.backbone_ckpt).parent.parent.name)
            _ck_tag = f"_ck{_m.group(1)}" if _m else ""
        _arch     = {"jamba": "JambaMC", "mamba2": "Mamba2MC"}.get(args.model_type, "Mamba1MC")
        run_id  = (f"FT_ML_{_arch}{args.size}_b{args.batch_size}{_frac_tag}{_seed_tag}{_ck_tag}_{RUN_TIMESTAMP}")
        run_dir = Path(args.output_dir) / run_id

    logger  = setup_logging(run_dir, log_filename='finetune_log.log')

    logger.info("=" * 70)
    logger.info(f"Multi-Label Finetune: {run_id}")
    logger.info(f"Backbone:       Mamba1-MC-{args.size} | patch_size={args.patch_size}")
    logger.info(f"SSM backend:    {'FAST' if _MAMBA_SSM_AVAILABLE else 'SLOW'}")
    logger.info(f"MoE:            {'ENABLED' if args.use_moe else 'DISABLED'}")
    logger.info(f"Backbone ckpt:  {args.backbone_ckpt}")
    logger.info(f"Labels ({N_LABELS}):     {LABEL_NAMES}")
    logger.info(f"Phase 1:        {args.phase1_epochs} epochs (linear probe)")
    logger.info(f"Phase 2:        {args.phase2_epochs} epochs (full finetune)")
    logger.info(f"Head LR:        {args.lr:.2e} | "
                f"Backbone LR (P2): {args.lr*args.backbone_lr_scale:.2e}")
    logger.info("=" * 70)

    device = torch.device(f'cuda:{args.device}') \
             if torch.cuda.is_available() else torch.device('cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    # --- DATA ---
    parquets = sorted(Path(args.data_dir).glob('*.parquet'))
    random.seed(args.data_seed); random.shuffle(parquets)
    if args.max_files > 0:
        parquets = parquets[:args.max_files]

    logger.info(f"Found {len(parquets)} parquet files. Building multi-label index...")
    dataset = MultiLabelFinetuneDataset(
        parquets,
        alarm_csv_2024 = Path(args.alarm_csv_2024),
        alarm_csv_2025 = Path(args.alarm_csv_2025),
        vtach_csv      = Path(args.vtach_csv),
        window_size    = 1024,
        cache_signals  = args.cache_signals,
        min_channels   = args.min_channels,
    )
    if len(dataset) == 0:
        logger.error("No valid rows. Exiting."); return

    pos_weights = dataset.get_pos_weights().to(device)

    # Load frozen patient split from JSON
    import json as _json
    _split_path = Path(args.split_json)
    if not _split_path.exists():
        logger.error(f"Split JSON not found: {_split_path}. Run generate_data_splits.py first.")
        return
    with open(_split_path) as _f:
        _split_doc = _json.load(_f)
    _patient_role = _split_doc["patient_splits"]
    train_idx = [i for i, pid in enumerate(dataset._patient_ids)
                 if _patient_role.get(pid) == "finetune_train"]
    val_idx   = [i for i, pid in enumerate(dataset._patient_ids)
                 if _patient_role.get(pid) == "finetune_val"]
    test_idx  = [i for i, pid in enumerate(dataset._patient_ids)
                 if _patient_role.get(pid) == "finetune_test"]
    logger.info(f"Split loaded from {_split_path.name}: "
                f"train={len(train_idx)} | val={len(val_idx)} | test={len(test_idx)} rows")

    # Label efficiency: subsample train_idx if label_fraction < 1.0
    if args.label_fraction < 1.0:
        import random as _random
        _rng = _random.Random(args.label_seed)
        _n_keep = max(1, int(len(train_idx) * args.label_fraction))
        train_idx = sorted(_rng.sample(train_idx, _n_keep))
        logger.info(f"Label fraction={args.label_fraction:.2f}: "
                    f"subsampled train to {len(train_idx)} rows "
                    f"(seed={args.label_seed})")
    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)
    test_ds  = Subset(dataset, test_idx)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        collate_fn=multilabel_collate_fn, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        collate_fn=multilabel_collate_fn,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        collate_fn=multilabel_collate_fn,
    )

    # --- BACKBONE ---
    conf       = MODEL_SIZES[args.size]
    EncoderCls = {"jamba": PatchJambaMCEncoder,
                  "mamba2": PatchMamba2MultiChannelEncoder}.get(
                      args.model_type, PatchMamba1MultiChannelEncoder)
    backbone = EncoderCls(
        patch_size  = args.patch_size,
        d_model     = conf['d_model'],
        num_layers  = conf['num_layers'],
        window_size = 1024,
        use_moe     = args.use_moe,
        num_experts = args.num_experts,
        top_k       = args.top_k,
    )
    if resuming_p2:
        logger.info(f"Resuming Phase 2 from: {run_dir}")
        logger.info(f"  Checkpoint: epoch={resume_state['epoch']}, "
                    f"best_macro_auroc={resume_state['best_macro_auroc']:.4f}")
    elif resuming_p1:
        logger.info(f"Resuming Phase 1 from: {run_dir}")
        logger.info(f"  Checkpoint: epoch={resume_state['epoch']}, "
                    f"best_macro_auroc={resume_state['best_macro_auroc']:.4f}")
    elif args.supervised:
        logger.info("Supervised baseline: random-init backbone (no pretrained weights)")
    else:
        logger.info(f"Loading backbone from: {args.backbone_ckpt}")
        ckpt        = torch.load(args.backbone_ckpt, map_location='cpu')
        model_state = ckpt.get('model', ckpt)
        model_state = {k: v for k, v in model_state.items()
                       if not k.startswith('recon_heads')}
        missing, unexpected = backbone.load_state_dict(model_state, strict=False)
        logger.info(f"Backbone loaded. Missing: {missing} | Unexpected: {unexpected}")

    # --- MODEL ---
    model = MultiChannelClassifier(
        backbone  = backbone,
        d_model   = conf['d_model'],
        n_classes = N_LABELS,
        dropout   = args.dropout,
    ).to(device)
    n_total = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Total params: {n_total:.1f}M")

    if resuming_p1:
        _raw = model._orig_mod if hasattr(model, '_orig_mod') else model
        missing, unexpected = _raw.load_state_dict(resume_state['model'], strict=False)
        logger.info(f"  Loaded Phase 1 weights (epoch={resume_state['epoch']}, "
                    f"macro_auroc={resume_state['best_macro_auroc']:.4f})")
        if missing:
            logger.info(f"  Missing keys (init to default): {missing}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    scaler    = GradScaler(device='cuda') if use_scaler else None
    ckpt_dir  = run_dir / "checkpoints"

    best_macro_auroc           = resume_state['best_macro_auroc'] if (resuming_p2 or resuming_p1) else 0.0
    epochs_without_improvement = 0

    # ================================================================
    # PHASE 1 — Linear Probe (skipped when resuming Phase 2)
    # ================================================================
    if resuming_p2 or args.supervised:
        logger.info("Skipping Phase 1 (resuming Phase 2)." if resuming_p2
                    else "Skipping Phase 1 (supervised baseline: no pretrained backbone).")
    else:
        logger.info("=" * 70)
        logger.info("PHASE 1: Linear probe — backbone frozen")
        logger.info("=" * 70)

    if not resuming_p2:
        model.freeze_backbone()
        head_p   = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_p = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        logger.info(f"Frozen: {frozen_p:,} | Trainable (head only): {head_p:,}")

        opt_p1 = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr, weight_decay=1e-5)
        sch_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_p1, T_max=args.phase1_epochs * len(train_loader))

        if resuming_p1:
            try:
                opt_p1.load_state_dict(resume_state['optimizer'])
                if resume_state.get('scheduler') is not None:
                    sch_p1.load_state_dict(resume_state['scheduler'])
                logger.info("  Restored optimizer + scheduler state.")
            except (ValueError, KeyError) as e:
                # Old checkpoints saved optimizer for a model with fewer head params (no norm layer).
                # Param group size mismatch — restart optimizer from scratch, keep model weights.
                logger.warning(f"  Optimizer state mismatch ({e}); restarting optimizer from scratch.")
            p1_start_epoch = resume_state['epoch'] + 1
            logger.info(f"  Resuming from epoch {p1_start_epoch}/{args.phase1_epochs}.")
        else:
            p1_start_epoch = 1

        for epoch in range(p1_start_epoch, args.phase1_epochs + 1):
            train_loss = train_one_epoch(
                model, train_loader, opt_p1, scaler, sch_p1, criterion,
                device, amp_dtype, use_scaler, logger,
                epoch, args.phase1_epochs, phase=1, accum_steps=args.accum_steps)
            val_metrics, all_labels, all_probs = validate_one_epoch(
                model, val_loader, criterion, device, amp_dtype)

            is_best   = val_metrics['macro_auroc'] > best_macro_auroc
            save_mark = ""
            if is_best:
                best_macro_auroc = val_metrics['macro_auroc']
                epochs_without_improvement = 0; save_mark = "(*)"
            else:
                epochs_without_improvement += 1

            save_checkpoint(ckpt_dir, model, opt_p1, sch_p1, scaler,
                            epoch, best_macro_auroc, phase=1, is_best=is_best)

            logger.info("-" * 70)
            logger.info(f"Phase 1 | Epoch {epoch:03d}/{args.phase1_epochs:03d} | "
                        f"Train Loss: {train_loss:.6f} | Val Loss: {val_metrics['loss']:.6f}")
            log_metrics(logger, val_metrics, save_mark)
            logger.info(f"  Patience: {epochs_without_improvement}/{args.patience}")
            logger.info("-" * 70)

            if is_best:
                save_roc_plots(all_labels, all_probs, epoch, phase=1, run_dir=run_dir)
            if args.early_stop and epochs_without_improvement >= args.patience:
                logger.info(f"Early stop at Phase 1 epoch {epoch}."); break

    # ================================================================
    # PHASE 2 — Full Finetune
    # ================================================================
    logger.info("=" * 70)
    logger.info("PHASE 2: Full finetune — backbone unfrozen")
    logger.info(f"  Backbone LR: {args.lr*args.backbone_lr_scale:.2e} | "
                f"Head LR: {args.lr:.2e}")
    logger.info("=" * 70)

    raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
    if resuming_p2:
        # Restore full model weights (backbone + head) from Phase 2 checkpoint.
        # strict=False handles old checkpoints saved before norm layer was added to head.
        missing, unexpected = raw_model.load_state_dict(resume_state['model'], strict=False)
        logger.info(f"  Loaded Phase 2 weights (epoch={resume_state['epoch']}, "
                    f"macro_auroc={resume_state['best_macro_auroc']:.4f})")
        if missing:
            logger.info(f"  Missing keys (init to default): {missing}")
    else:
        # FIX: load best Phase 1 checkpoint before unfreezing — prevents starting
        # Phase 2 from a degraded checkpoint when Phase 1 ended with patience > 0
        best_p1_ckpt = ckpt_dir / 'best_model.pth'
        if best_p1_ckpt.exists():
            state = torch.load(best_p1_ckpt, map_location='cpu', weights_only=False)
            raw_model.load_state_dict(state['model'])
            logger.info(f"  Loaded best Phase 1 weights (macro_auroc={state['best_macro_auroc']:.4f})")
        else:
            logger.warning("  best_model.pth not found — starting Phase 2 from last Phase 1 epoch")

    model.unfreeze_backbone()
    total_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable params: {total_p:,}")

    opt_p2 = torch.optim.AdamW([
        {'params': model.backbone_parameters(),
         'lr': args.lr * args.backbone_lr_scale, 'weight_decay': 1e-5},
        {'params': model.head_parameters(),
         'lr': args.lr, 'weight_decay': 1e-5},
    ])
    sch_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_p2, T_max=args.phase2_epochs * len(train_loader))

    if resuming_p2:
        try:
            opt_p2.load_state_dict(resume_state['optimizer'])
            if resume_state['scheduler'] is not None:
                sch_p2.load_state_dict(resume_state['scheduler'])
            logger.info("  Restored optimizer + scheduler state.")
        except (ValueError, KeyError) as e:
            # Old checkpoints saved optimizer for a model with fewer head params (no norm layer).
            # Param group size mismatch — restart optimizer from scratch, keep model weights.
            logger.warning(f"  Optimizer state mismatch ({e}); restarting optimizer from scratch.")
        p2_start_epoch = resume_state['epoch'] + 1
        logger.info(f"  Resuming from epoch {p2_start_epoch}/{args.phase2_epochs}.")
    else:
        p2_start_epoch = 1

    epochs_without_improvement = 0

    for epoch in range(p2_start_epoch, args.phase2_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, opt_p2, scaler, sch_p2, criterion,
            device, amp_dtype, use_scaler, logger,
            epoch, args.phase2_epochs, phase=2, accum_steps=args.accum_steps)
        val_metrics, all_labels, all_probs = validate_one_epoch(
            model, val_loader, criterion, device, amp_dtype)

        is_best   = val_metrics['macro_auroc'] > best_macro_auroc
        save_mark = ""
        if is_best:
            best_macro_auroc = val_metrics['macro_auroc']
            epochs_without_improvement = 0; save_mark = "(*)"
        else:
            epochs_without_improvement += 1

        save_checkpoint(ckpt_dir, model, opt_p2, sch_p2, scaler,
                        epoch, best_macro_auroc, phase=2, is_best=is_best)

        logger.info("-" * 70)
        logger.info(f"Phase 2 | Epoch {epoch:03d}/{args.phase2_epochs:03d} | "
                    f"Train Loss: {train_loss:.6f} | Val Loss: {val_metrics['loss']:.6f}")
        log_metrics(logger, val_metrics, save_mark)
        logger.info(f"  Patience: {epochs_without_improvement}/{args.patience}")
        logger.info("-" * 70)

        if is_best:
            save_roc_plots(all_labels, all_probs, epoch, phase=2, run_dir=run_dir)
        if args.early_stop and epochs_without_improvement >= args.patience:
            logger.info(f"Early stop at Phase 2 epoch {epoch}."); break

    logger.info("=" * 70)
    logger.info(f"Finetuning complete. Best macro-AUROC: {best_macro_auroc:.4f}")
    logger.info(f"Best model: {ckpt_dir / 'best_model.pth'}")
    logger.info("=" * 70)

    # ── FINAL TEST EVALUATION ─────────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("FINAL TEST EVALUATION")
    logger.info("=" * 70)
    best_ckpt = torch.load(ckpt_dir / 'best_model.pth', map_location='cpu', weights_only=False)
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    raw.load_state_dict(best_ckpt['model'], strict=False)
    test_metrics, test_labels, test_probs = validate_one_epoch(
        model, test_loader, criterion, device, amp_dtype)
    np.save(run_dir / 'test_labels.npy', test_labels)
    np.save(run_dir / 'test_probs.npy',  test_probs)
    ci = bootstrap_multilabel_auroc_ci(test_labels, test_probs)
    macro_lo, macro_hi = ci['macro']
    logger.info(f"Test Macro AUROC: {test_metrics['macro_auroc']:.4f}  95% CI [{macro_lo:.4f}, {macro_hi:.4f}]")
    log_metrics(logger, test_metrics, "Test")

    import json as _json2
    per_label = test_metrics.get('per_label', test_metrics.get('per_class', []))
    for i, cls in enumerate(per_label):
        lo, hi = ci['per_class'][i]
        cls['auroc_ci_95'] = [lo, hi]
    results = {
        'run_id':             run_id,
        'backbone_ckpt':      args.backbone_ckpt,
        'val_best_macro_auroc': best_macro_auroc,
        'test_macro_auroc':   test_metrics['macro_auroc'],
        'macro_auroc_ci_95':  [macro_lo, macro_hi],
        'per_label':          per_label,
    }
    results_path = run_dir / 'test_results.json'
    with open(results_path, 'w') as fp:
        _json2.dump(results, fp, indent=2)
    logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
