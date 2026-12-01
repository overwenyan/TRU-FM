"""
scripts/pretrain/pretrain_mamba1_multichannel.py

Pretraining script for PatchMamba1MultiChannelEncoder.

Multi-channel masked patch reconstruction on ICU waveforms.
Handles variable channel availability per row — ECG1-3w, PPGw, AR1w.
Supports Mamba1 (default) and Mamba2 backbones via --model_type.

Key features:
    - MultiChannelParquetDataset + multichannel_collate_fn
    - Uniform channel loss weights (1.0 for all channels)
    - Optional MoE via --use_moe (adds load-balancing auxiliary loss)
    - Optional MIMIC mixing via --extra_data_dir + --max_extra_files
    - Optional warm start from prior checkpoint via --init_from
    - Configurable loss via --loss_type: mse | combined | combined+h2 | ...

Loss:
    total_loss = sum_c(loss_type(pred_c, target_c)) / n_channels
                 + moe_coeff * lb_loss  (if --use_moe)

Val metrics (all masked channels):
    loss, MAE, RMSE, PCC (Pearson CC), SNR (dB)
"""

import sys
import os
import argparse
import gc
import hashlib
import json
import logging
import random
import zoneinfo
from functools import partial
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.amp import autocast, GradScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from src.models.mamba1_multichannel import (
    PatchMamba1MultiChannelEncoder, CHANNELS_ORDER, CHANNEL_TO_IDX,
    CHANNEL_LOSS_WEIGHTS, _MAMBA_SSM_AVAILABLE
)
try:
    from src.models.mamba2_multichannel import PatchMamba2MultiChannelEncoder
    _MAMBA2_AVAILABLE = True
except ImportError:
    _MAMBA2_AVAILABLE = False
from src.data.multichannel_dataset import MultiChannelParquetDataset, multichannel_collate_fn
from src.data.umbvt_event_pretrain_dataset import (
    UMBVTEventCropDataset, UMBVTCanonicalMaskedCropDataset, load_index,
)
from src.utils.loss_manager import compute_multichannel_loss
from src.utils.train_utils import setup_logging, get_amp_config, save_pretrain_checkpoint, load_pretrain_checkpoint
from src.utils.data_utils import patient_level_split
from src.utils.metrics import select_hardest_samples
from src.utils.viz_utils import save_reconstruction_plot
from src.utils.pretrain_utils import (
    compute_pretrain_metrics, aggregate_pretrain_metrics, log_pretrain_metrics
)

RUN_TIMESTAMP = datetime.now(tz=zoneinfo.ZoneInfo("America/New_York")).strftime("%Y%m%d_%H%M%S")

MODEL_SIZES = {
    'tiny':  {'d_model': 256,  'num_layers': 4},
    'small': {'d_model': 512,  'num_layers': 6},
    'base':  {'d_model': 768,  'num_layers': 12},
    'large': {'d_model': 1024, 'num_layers': 24},
    'xl':    {'d_model': 2048, 'num_layers': 24},
    'xxl':   {'d_model': 2560, 'num_layers': 32},
}

UMBVT_SOURCE_COLUMNS = {
    'ECG1w': 'waveform_ECG1w',
    'ECG2w': 'waveform_ECG2w',
    'ECG3w': 'waveform_ECG3w',
    'PPGw': 'waveform_PPGw',
    'AR1w': 'waveform_AR1w',
}


def _stable_window_starts(signal_length, window_size, count, seed_material):
    """Choose one deterministic random crop from each temporal stratum."""
    max_start = signal_length - window_size
    if max_start < 0:
        return []
    if max_start == 0:
        return [0]

    seed = int(hashlib.sha256(seed_material.encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, max_start + 1, count + 1, dtype=np.int64)
    starts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        hi = max(hi, lo + 1)
        starts.append(int(rng.integers(lo, hi)))
    return starts


def prepare_umbvt_event_parquets(source_paths, output_dir, window_size,
                                 windows_per_event, data_seed, logger):
    """Materialize short, legacy-compatible windows from 61-minute event rows.

    This path is deliberately opt-in. It keeps the existing parquet dataset and
    all legacy pretraining behavior unchanged.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir = Path(output_dir)
    config_path = output_dir / "preprocess_config.json"
    source_fingerprint = hashlib.sha256(
        "\n".join(
            f"{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}"
            for path in source_paths
        ).encode()
    ).hexdigest()
    config = {
        "format": "umbvt_event_windows_v1",
        "source_file_count": len(source_paths),
        "source_fingerprint_sha256": source_fingerprint,
        "window_size": window_size,
        "windows_per_event": windows_per_event,
        "data_seed": data_seed,
        "source_columns": UMBVT_SOURCE_COLUMNS,
        "included_splits": ["train", "val"],
    }
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        if existing != config:
            raise ValueError(
                f"Prepared data config mismatch at {config_path}. "
                "Choose a new --prepared_data_dir for different settings."
            )
        prepared = {
            split: sorted((output_dir / split).glob("*.parquet"))
            for split in ("train", "val")
        }
        if all(prepared.values()):
            logger.info(
                "Reusing prepared UMBVT windows: %d train shards, %d val shards",
                len(prepared["train"]), len(prepared["val"]),
            )
            return prepared

    for split in ("train", "val"):
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    totals = {"train": 0, "val": 0}
    logger.info(
        "Preparing UMBVT event data: %d source files, %d windows/event",
        len(source_paths), windows_per_event,
    )
    for file_idx, source_path in enumerate(source_paths):
        schema_names = set(pq.ParquetFile(source_path).schema_arrow.names)
        signal_pairs = [
            (target, source) for target, source in UMBVT_SOURCE_COLUMNS.items()
            if source in schema_names
        ]
        required = [c for c in ("split", "pseudo_group_hash", "event_hash") if c in schema_names]
        if "split" not in required or not signal_pairs:
            logger.warning("Skipping incompatible event parquet at index %d", file_idx)
            continue

        metadata = pq.read_table(source_path, columns=required).to_pydict()
        row_count = len(metadata["split"])
        output_rows = {"train": [], "val": []}
        event_windows = [None] * row_count

        # Read one large waveform column at a time. Converting all columns to a
        # pandas frame simultaneously can require several GB per source shard.
        for target, source in signal_pairs:
            signal_column = pq.read_table(source_path, columns=[source]).column(0).combine_chunks()
            for row_idx in range(row_count):
                split = str(metadata["split"][row_idx]).lower()
                if split not in output_rows or not signal_column[row_idx].is_valid:
                    continue
                signal = signal_column[row_idx].values.to_numpy(zero_copy_only=False)
                signal = np.asarray(signal, dtype=np.float32)
                if signal.ndim != 1 or len(signal) < window_size:
                    continue

                if event_windows[row_idx] is None:
                    group_key = str(metadata.get("pseudo_group_hash", [""] * row_count)[row_idx] or "")
                    event_key = str(
                        metadata.get("event_hash", [""] * row_count)[row_idx]
                        or f"{file_idx}:{row_idx}"
                    )
                    starts = _stable_window_starts(
                        len(signal), window_size, windows_per_event,
                        f"{data_seed}:{event_key}",
                    )
                    event_windows[row_idx] = []
                    for start in starts:
                        output_row = {"patient_id": group_key or event_key}
                        output_rows[split].append(output_row)
                        event_windows[row_idx].append((output_row, start))

                for output_row, start in event_windows[row_idx]:
                    if start + window_size <= len(signal):
                        output_row[target] = signal[start:start + window_size].copy()
            del signal_column
            gc.collect()
            pa.default_memory_pool().release_unused()

        for split, rows in output_rows.items():
            destination = output_dir / split / f"part-{file_idx:05d}.parquet"
            if not rows:
                destination.unlink(missing_ok=True)
                continue
            temporary = destination.with_suffix(".parquet.tmp")
            output_columns = {
                "patient_id": pa.array([row["patient_id"] for row in rows], type=pa.string())
            }
            for channel in UMBVT_SOURCE_COLUMNS:
                output_columns[channel] = pa.array(
                    [row.get(channel) for row in rows], type=pa.list_(pa.float32())
                )
            table = pa.table(output_columns)
            pq.write_table(table, temporary, compression="zstd")
            temporary.replace(destination)
            totals[split] += len(rows)

        if (file_idx + 1) % 10 == 0 or file_idx + 1 == len(source_paths):
            logger.info(
                "Prepared %d/%d source files | train=%d val=%d windows",
                file_idx + 1, len(source_paths), totals["train"], totals["val"],
            )

    if not all(totals.values()):
        raise RuntimeError(f"Prepared split is empty: {totals}")
    temporary_config = config_path.with_suffix(".json.tmp")
    temporary_config.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    temporary_config.replace(config_path)
    logger.info("Prepared UMBVT windows complete: %s", totals)
    return {
        split: sorted((output_dir / split).glob("*.parquet"))
        for split in ("train", "val")
    }

# ========== LOGGING ==========

def get_run_id(args):
    if getattr(args, 'data_format', 'legacy') in ('umbvt_v00_index', 'umbvt_v00_masked_index'):
        if args.data_format == 'umbvt_v00_masked_index':
            data_ver = "umbvtv00_canonical5masked"
        else:
            chan_tag = args.umbvt_channels.replace(",", "-")
            data_ver = f"umbvtv00_{chan_tag}"
        files_tag = "idx"
        moe_tag   = '_moe' if args.use_moe else ''
        revin_tag = '_revin' if args.use_revin else ''
        ws_tag    = '_ws' if getattr(args, 'init_from', None) else ''
        backend   = '_fast' if _MAMBA_SSM_AVAILABLE else '_slow'
        model_tag = 'Mamba2MC' if args.model_type == 'mamba2' else 'Mamba1MC'
        loss_tag  = args.loss_type.replace("+", "_")
        return (f"{model_tag}{args.size}_{data_ver}_{files_tag}_{loss_tag}"
                f"_b{args.batch_size}{moe_tag}{revin_tag}{ws_tag}_{backend}_{RUN_TIMESTAMP}")
    data_ver  = Path(args.data_dir).name.replace("parquet_output_", "").replace("_full", "")
    if getattr(args, 'extra_data_dir', None):
        extra_name = Path(args.extra_data_dir).name.replace("parquet_output_", "").replace("_240hz", "")
        data_ver   = f"{data_ver}+{extra_name}"
        files_tag  = f"f{args.max_files}+{args.max_extra_files}"
    else:
        files_tag  = f"f{args.max_files}" if args.max_files > 0 else "fall"
    moe_tag   = '_moe' if args.use_moe else ''
    revin_tag = '_revin' if args.use_revin else ''
    ws_tag    = '_ws' if getattr(args, 'init_from', None) else ''
    backend   = '_fast' if _MAMBA_SSM_AVAILABLE else '_slow'
    model_tag = 'Mamba2MC' if args.model_type == 'mamba2' else 'Mamba1MC'
    loss_tag  = args.loss_type.replace("+", "_")
    return (f"{model_tag}{args.size}_{data_ver}_{files_tag}_{loss_tag}"
            f"_b{args.batch_size}{moe_tag}{revin_tag}{ws_tag}_{backend}_{RUN_TIMESTAMP}")

def set_experiment_process_name(args):
    if getattr(args, 'process_title', None):
        proc_name = args.process_title
    else:
        s_map   = {'tiny': 't', 'small': 's', 'base': 'b', 'large': 'l', 'xl': 'xl'}
        backend = 'fast' if _MAMBA_SSM_AVAILABLE else 'slow'
        moe     = '+moe' if args.use_moe else ''
        proc_name = (f"Mamba1MC-{s_map.get(args.size, args.size[0])}"
                     f"_b{args.batch_size}x{args.accum_steps}"
                     f"_p{args.patch_size}_{backend}{moe}")
    try:
        import setproctitle
        setproctitle.setproctitle(proc_name)
    except ImportError:
        pass

# ========== TRAIN / VAL ==========

def train_one_epoch(epoch, total_epochs, model, loader, optimizer, scaler,
                    scheduler, device, args, logger, amp_dtype, use_scaler, loss_weights):
    model.train()
    total_loss = 0.0
    for i, (signals, targets, masks, channel_ids, channel_mask) in enumerate(loader):
        signals      = signals.to(device)
        targets      = targets.to(device)
        masks        = masks.to(device)
        channel_ids  = channel_ids.to(device)
        channel_mask = channel_mask.to(device)
        with autocast(device_type='cuda', dtype=amp_dtype):
            recons, lb_loss = model(signals, channel_ids, masks, channel_mask)
            rec_loss = compute_multichannel_loss(
                recons, targets, masks, channel_ids, channel_mask, loss_weights, device,
                loss_type=args.loss_type,
                lambda_sobolev=args.lambda_sobolev,
                gamma_spectral=args.gamma_spectral)
            loss = (rec_loss + lb_loss) / args.accum_steps
        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if (i + 1) % args.accum_steps == 0:
            if use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
        current_loss = loss.item() * args.accum_steps
        total_loss  += current_loss
        if i % 100 == 0:
            logger.info(
                f"Epoch [{epoch:03d}/{total_epochs:03d}] | "
                f"Step [{i:04d}/{len(loader):04d}] | "
                f"Loss: {current_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.2e}"
            )
    return total_loss / len(loader)


def validate_one_epoch(model, loader, device, amp_dtype, loss_weights):
    """
    Val metrics across all present channels (masked positions only).
    Returns per-channel MAE/RMSE/PCC/SNR plus weighted mean, keyed by channel name.
    """
    model.eval()
    losses = []
    ch_metrics_batches = []
    with torch.no_grad():
        for signals, targets, masks, channel_ids, channel_mask in loader:
            signals      = signals.to(device)
            targets      = targets.to(device)
            masks        = masks.to(device)
            channel_ids  = channel_ids.to(device)
            channel_mask = channel_mask.to(device)
            with autocast(device_type='cuda', dtype=amp_dtype):
                recons, lb_loss = model(signals, channel_ids, masks, channel_mask)
                rec_loss = compute_multichannel_loss(
                    recons, targets, masks, channel_ids, channel_mask, loss_weights, device)
                loss = rec_loss + lb_loss
            losses.append(loss.item())
            ch_metrics_batches.append(
                compute_pretrain_metrics(recons, targets, masks, channel_ids, channel_mask))

    return aggregate_pretrain_metrics(losses, ch_metrics_batches)

# ========== CLI ==========

def parse_arguments():
    parser = argparse.ArgumentParser(description="Multi-Channel Mamba Pretraining (Mamba1 or Mamba2)")
    parser.add_argument("--data_dir",        type=str, default="data/processed/parquet_output_v22_full")
    parser.add_argument("--data_format",     type=str, default="legacy",
                        choices=["legacy", "umbvt_event", "umbvt_v00_index", "umbvt_v00_masked_index"],
                        help="Input schema. umbvt_event materializes opt-in short-window shards first. "
                             "umbvt_v00_index consumes prebuilt minute-grid JSONL indices from "
                             "scripts/data/build_umbvt_v00_pretrain_index.py (variable channel count "
                             "per row, e.g. ECG2-only smoke). umbvt_v00_masked_index consumes indices "
                             "built with --mode canonical_masked: fixed 5-channel canonical interface "
                             "(ECG1w,ECG2w,ECG3w,PPGw,AR1w) with missing channels zero-filled and "
                             "channel_mask=False, so reconstruction loss only applies to present "
                             "channels.")
    parser.add_argument("--umbvt_train_index", type=str, default=None,
                        help="JSONL index path for --data_format umbvt_v00_index (train split)")
    parser.add_argument("--umbvt_val_index",   type=str, default=None,
                        help="JSONL index path for --data_format umbvt_v00_index (val split)")
    parser.add_argument("--umbvt_channels",    type=str, default="ECG2w",
                        help="Comma-separated channel list required per crop, e.g. 'ECG2w' or "
                             "'ECG1w,ECG2w,ECG3w,PPGw,AR1w'. Must match the index's built channel set.")
    parser.add_argument("--prepared_data_dir", type=str, default=None,
                        help="Destination for umbvt_event short-window shards")
    parser.add_argument("--windows_per_event", type=int, default=8,
                        help="Deterministic temporal crops per event for --data_format umbvt_event")
    parser.add_argument("--prepare_only", action="store_true",
                        help="Prepare umbvt_event shards and exit without training")
    parser.add_argument("--output_dir",      type=str, default="experiments/pretrain")
    parser.add_argument("--max_files",       type=int, default=-1)
    parser.add_argument("--data_seed",       type=int, default=42)
    parser.add_argument("--extra_data_dir",  type=str, default=None,
                        help="Optional second data directory to mix in (e.g. MIMIC parquets)")
    parser.add_argument("--max_extra_files", type=int, default=500,
                        help="Max files from extra_data_dir; -1 = all")
    parser.add_argument("--window_size",   type=int, default=1024,
                        help="Signal window size in samples (1024=4.3s, 4096=17s)")
    parser.add_argument("--loss_type",   type=str, default="mse",
                        choices=["mse","combined","einthoven","combined+einthoven","combined+h2","combined+coherence"],
                        help="Reconstruction loss type for pretraining")
    parser.add_argument("--lambda_sobolev", type=float, default=0.1,
                        help="Weight for Sobolev (H1 derivative) loss term")
    parser.add_argument("--gamma_spectral", type=float, default=0.1,
                        help="Weight for spectral (log-FFT) loss term")
    parser.add_argument("--model_type", type=str, default="mamba1", choices=["mamba1","mamba2"],
                        help="SSM backbone: mamba1 (d_state=16) or mamba2 SSD (d_state=128)")
    parser.add_argument("--d_state",     type=int, default=None,
                        help="SSM state dim. Default: 16 for mamba1, 128 for mamba2.")
    parser.add_argument("--size",        type=str, default="base", choices=MODEL_SIZES.keys())
    parser.add_argument("--patch_size",  type=int, default=8)
    parser.add_argument("--use_moe",     action='store_true', default=False)
    parser.add_argument("--use_revin",   action='store_true', default=False)
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--top_k",       type=int, default=2)
    parser.add_argument("--moe_coeff",   type=float, default=0.01)
    parser.add_argument("--max_epochs",  type=int,   default=200)
    parser.add_argument("--early_stop",  action='store_true')
    parser.add_argument("--patience",    type=int,   default=15)
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--accum_steps", type=int,   default=4)
    parser.add_argument("--num_workers", type=int,   default=0)
    parser.add_argument("--device",      type=int,   default=0)
    parser.add_argument("--process_title", type=str, default=None,
                        help="Optional concise process title shown by nvidia-smi/top.")
    parser.add_argument("--resume",      type=str,   default=None)
    parser.add_argument("--init_from",   type=str,   default=None,
                        help="Warm-start encoder weights from a pretrain best_model.pth; "
                             "optimizer/scheduler/epoch reset to fresh (unlike --resume)")
    parser.add_argument("--cache_signals",  action='store_true', default=False)
    parser.add_argument("--floating_mask",  action='store_true', default=False)
    parser.add_argument("--mask_min",       type=float, default=0.10)
    parser.add_argument("--mask_max",       type=float, default=0.25)
    parser.add_argument("--min_channels",   type=int,   default=1)
    parser.add_argument("--include_channels", type=str, default=None,
                        help="Comma-separated waveform channels to use (default: all five). "
                             "Example: ECG2w,PPGw. Rows with fewer than --min_channels "
                             "selected valid signals are excluded.")
    parser.add_argument("--canonical_channels", action="store_true",
                        help="Use fixed slots for --include_channels; zero-fill absent channels "
                             "and exclude them from reconstruction loss and metrics.")
    parser.add_argument("--exclude_patients_file", type=str, default=None,
                         help="Path to a JSON with an 'excluded_patients' list "
                              "(e.g. data/splits/v22_pretrain_exclusions.json). "
                              "Rows whose patient_id is in this list are dropped "
                              "from pretraining, keeping those patients unseen "
                              "for later subject-disjoint finetune eval.")
    parser.add_argument("--fixed_eval_json", type=str, default=None,
                         help="Path to JSON produced by generate_pretrain_eval_split.py. "
                              "If provided, runs a dedicated fixed eval each epoch on a "
                              "curated all-5-channel subset of val+test patients. "
                              "Results written to {run_dir}/pretrain_fixed_eval.jsonl.")
    parser.add_argument("--fixed_eval_interval", type=int, default=1,
                         help="Run fixed eval every N epochs (default: 1).")
    return parser.parse_args()


def main():
    args = parse_arguments()
    set_experiment_process_name(args)
    torch.set_float32_matmul_precision('high')
    amp_dtype, use_scaler = get_amp_config()
    run_id  = get_run_id(args)
    run_dir = Path(args.output_dir) / run_id
    logger  = setup_logging(run_dir, log_filename='pretrain_log.log')
    (run_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    logger.info("=" * 60)
    logger.info(f"Experiment:     {run_id}")
    logger.info(f"Model:          Mamba1-MC-{args.size} | patch_size={args.patch_size}")
    logger.info(f"SSM backend:    {'mamba-ssm CUDA kernel (FAST)' if _MAMBA_SSM_AVAILABLE else 'pure PyTorch (SLOW)'}")
    logger.info(f"MoE:            {'ENABLED (experts=%d, top_k=%d)' % (args.num_experts, args.top_k) if args.use_moe else 'DISABLED'}")
    logger.info(f"Device:         {args.device} | Batch: {args.batch_size} | Accum: {args.accum_steps}")
    if args.data_format == "umbvt_v00_index":
        logger.info(f"Data Format:    umbvt_v00_index | channels={args.umbvt_channels}")
        logger.info(f"Train Index:    {args.umbvt_train_index}")
        logger.info(f"Val Index:      {args.umbvt_val_index}")
    elif args.data_format == "umbvt_v00_masked_index":
        logger.info("Data Format:    umbvt_v00_masked_index | channel_order=ECG1w,ECG2w,ECG3w,PPGw,AR1w (masked)")
        logger.info(f"Train Index:    {args.umbvt_train_index}")
        logger.info(f"Val Index:      {args.umbvt_val_index}")
    else:
        logger.info(f"Data Dir:       {args.data_dir}")
    if args.extra_data_dir:
        logger.info(f"Extra Data Dir: {args.extra_data_dir} (max {args.max_extra_files} files)")
    logger.info(f"AMP dtype:      {amp_dtype} | GradScaler: {use_scaler}")
    logger.info(f"Signal cache:   {'ENABLED' if args.cache_signals else 'DISABLED'}")
    logger.info(f"Mask mode:      {'FLOATING (%.0f%%–%.0f%%)' % (args.mask_min*100, args.mask_max*100) if args.floating_mask else 'NONE (use --floating_mask)'}")
    logger.info(f"Loss weights:   ECG1w=1.0 ECG2w=1.0 ECG3w=1.0 PPGw=1.0 AR1w=1.0 (uniform)")
    logger.info("=" * 60)
    device = torch.device(f'cuda:{args.device}') if torch.cuda.is_available() else torch.device('cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    if args.data_format == "umbvt_v00_index":
        if not args.umbvt_train_index or not args.umbvt_val_index:
            raise ValueError(
                "--data_format umbvt_v00_index requires --umbvt_train_index and --umbvt_val_index "
                "(built via scripts/data/build_umbvt_v00_pretrain_index.py)"
            )
        channels = [c.strip() for c in args.umbvt_channels.split(",") if c.strip()]
        train_index = load_index(args.umbvt_train_index)
        val_index = load_index(args.umbvt_val_index)
        if not train_index or not val_index:
            raise RuntimeError(
                f"Empty UMBVT index — train={len(train_index)} val={len(val_index)} rows. "
                "Refusing to launch training on an empty split. Check the index-builder "
                "channel requirement against actual channel availability in the dataset."
            )
        crop_lens = {r["crop_len"] for r in train_index + val_index}
        if crop_lens != {args.window_size}:
            raise ValueError(
                f"Index crop_len {crop_lens} does not match --window_size {args.window_size}"
            )
        logger.info(
            "UMBVT v00 index | channels=%s | train=%d crops | val=%d crops",
            channels, len(train_index), len(val_index),
        )
        train_ds = UMBVTEventCropDataset(
            train_index, channels=channels, patch_size=args.patch_size,
            floating_mask=args.floating_mask, mask_ratio_range=(args.mask_min, args.mask_max),
        )
        val_ds = UMBVTEventCropDataset(
            val_index, channels=channels, patch_size=args.patch_size,
            floating_mask=args.floating_mask, mask_ratio_range=(args.mask_min, args.mask_max),
        )
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
            collate_fn=multichannel_collate_fn, pin_memory=torch.cuda.is_available(),
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size,
            num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
            collate_fn=multichannel_collate_fn,
        )
        return _run_training(args, logger, run_dir, device, amp_dtype, use_scaler,
                              train_loader, val_loader)

    if args.data_format == "umbvt_v00_masked_index":
        if not args.umbvt_train_index or not args.umbvt_val_index:
            raise ValueError(
                "--data_format umbvt_v00_masked_index requires --umbvt_train_index and "
                "--umbvt_val_index (built via scripts/data/build_umbvt_v00_pretrain_index.py "
                "--mode canonical_masked)"
            )
        train_index = load_index(args.umbvt_train_index)
        val_index = load_index(args.umbvt_val_index)
        if not train_index or not val_index:
            raise RuntimeError(
                f"Empty UMBVT canonical5-masked index — train={len(train_index)} "
                f"val={len(val_index)} rows. Refusing to launch training on an empty split."
            )
        crop_lens = {r["crop_len"] for r in train_index + val_index}
        if crop_lens != {args.window_size}:
            raise ValueError(
                f"Index crop_len {crop_lens} does not match --window_size {args.window_size}"
            )
        logger.info(
            "UMBVT v00 canonical5-masked index | channel_order=ECG1w,ECG2w,ECG3w,PPGw,AR1w | "
            "train=%d crops | val=%d crops", len(train_index), len(val_index),
        )
        train_ds = UMBVTCanonicalMaskedCropDataset(
            train_index, patch_size=args.patch_size,
            floating_mask=args.floating_mask, mask_ratio_range=(args.mask_min, args.mask_max),
        )
        val_ds = UMBVTCanonicalMaskedCropDataset(
            val_index, patch_size=args.patch_size,
            floating_mask=args.floating_mask, mask_ratio_range=(args.mask_min, args.mask_max),
        )
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
            collate_fn=multichannel_collate_fn, pin_memory=torch.cuda.is_available(),
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size,
            num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
            collate_fn=multichannel_collate_fn,
        )
        return _run_training(args, logger, run_dir, device, amp_dtype, use_scaler,
                              train_loader, val_loader)

    parquets = sorted(Path(args.data_dir).rglob('*.parquet'))
    random.seed(args.data_seed)
    random.shuffle(parquets)
    if args.max_files > 0:
        parquets = parquets[:args.max_files]
    prepared_splits = None
    if args.data_format == "umbvt_event":
        if args.extra_data_dir:
            raise ValueError("--extra_data_dir is not supported with --data_format umbvt_event")
        if args.windows_per_event < 1:
            raise ValueError("--windows_per_event must be at least 1")
        prepared_dir = args.prepared_data_dir or f"{args.data_dir}_pretrain_windows"
        prepared_splits = prepare_umbvt_event_parquets(
            parquets, prepared_dir, args.window_size, args.windows_per_event,
            args.data_seed, logger,
        )
        if args.prepare_only:
            logger.info("Preparation-only run complete. Exiting before model initialization.")
            return
        parquets = prepared_splits["train"] + prepared_splits["val"]
    if args.extra_data_dir:
        extra = sorted(Path(args.extra_data_dir).rglob('*.parquet'))
        random.shuffle(extra)
        if args.max_extra_files > 0:
            extra = extra[:args.max_extra_files]
        logger.info(f"Mixing {len(parquets)} v22 files + {len(extra)} extra files (ratio 1:{len(extra)/max(len(parquets),1):.2f})")
        parquets = parquets + extra
    logger.info(f"Found {len(parquets)} parquet files total. Building multi-channel index...")
    exclude_patient_ids = None
    if args.exclude_patients_file:
        exclusions_doc = json.loads(Path(args.exclude_patients_file).read_text())
        exclude_patient_ids = set(exclusions_doc["excluded_patients"])
        logger.info(
            f"Loaded {len(exclude_patient_ids)} excluded patient_ids from "
            f"{args.exclude_patients_file} (level={exclusions_doc['metadata'].get('level')})"
        )
    include_channels = None
    if args.include_channels:
        include_channels = [channel.strip() for channel in args.include_channels.split(",") if channel.strip()]
        unknown = set(include_channels) - set(CHANNELS_ORDER)
        if unknown:
            raise ValueError(
                f"Unknown --include_channels {sorted(unknown)}; valid choices: {CHANNELS_ORDER}"
            )
        if not include_channels:
            raise ValueError("--include_channels must name at least one channel")
        logger.info("Restricting pretraining to channels: %s", include_channels)
    dataset_kwargs = dict(
        window_size=args.window_size, patch_size=args.patch_size,
        cache_signals=args.cache_signals, floating_mask=args.floating_mask,
        mask_ratio_range=(args.mask_min, args.mask_max), min_channels=args.min_channels,
        exclude_patient_ids=exclude_patient_ids,
        include_channels=include_channels,
    )
    collate_fn = multichannel_collate_fn
    if args.canonical_channels:
        if not include_channels:
            raise ValueError("--canonical_channels requires --include_channels")
        collate_fn = partial(multichannel_collate_fn, canonical_channels=include_channels)
        logger.info("Fixed channel slots: %s; missing channels excluded from loss", include_channels)
    if prepared_splits is not None:
        train_ds = MultiChannelParquetDataset(prepared_splits["train"], **dataset_kwargs)
        val_ds = MultiChannelParquetDataset(prepared_splits["val"], **dataset_kwargs)
        logger.info(
            "Using stored event splits: %d train rows / %d val rows (test excluded)",
            len(train_ds), len(val_ds),
        )
    else:
        dataset = MultiChannelParquetDataset(parquets, **dataset_kwargs)
        if len(dataset) == 0:
            logger.error("No valid rows indexed. Exiting.")
            return
        logger.info(f"Total dataset size: {len(dataset)} rows")
        train_indices, val_indices = patient_level_split(dataset, val_ratio=0.1, seed=args.data_seed)
        train_ds = Subset(dataset, train_indices)
        val_ds   = Subset(dataset, val_indices)
    if len(val_ds) == 0:
        logger.error("Val set empty. Exiting.")
        return
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        collate_fn=collate_fn, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        collate_fn=collate_fn,
    )
    fixed_eval_loader = _build_fixed_eval_loader(args, logger)
    return _run_training(args, logger, run_dir, device, amp_dtype, use_scaler,
                          train_loader, val_loader, fixed_eval_loader)


def _build_fixed_eval_loader(args, logger):
    """Build a fixed eval DataLoader from --fixed_eval_json if provided."""
    if not getattr(args, 'fixed_eval_json', None):
        return None
    eval_json = Path(args.fixed_eval_json)
    if not eval_json.exists():
        logger.warning(f"[FixedEval] JSON not found: {eval_json} — skipping fixed eval")
        return None
    spec = json.loads(eval_json.read_text())
    files = [Path(f) for f in spec.get("parquet_files", [])]
    files = [f if f.is_absolute() else PROJECT_ROOT / f for f in files]
    files = [f for f in files if f.exists()]
    if not files:
        logger.warning(f"[FixedEval] No parquet files found from {eval_json} — skipping")
        return None
    logger.info(f"[FixedEval] Loading {len(files)} files (all-5-channel, val+test patients)")
    ds = MultiChannelParquetDataset(
        files, window_size=getattr(args, 'window_size', 1024),
        patch_size=args.patch_size, cache_signals=True,
        floating_mask=False, mask_ratio_range=(0.15, 0.15),
        min_channels=5,
    )
    if len(ds) == 0:
        logger.warning("[FixedEval] Dataset empty after filtering — skipping")
        return None
    logger.info(f"[FixedEval] {len(ds)} windows indexed")
    return DataLoader(ds, batch_size=args.batch_size,
                      num_workers=0, collate_fn=multichannel_collate_fn)


def _run_training(args, logger, run_dir, device, amp_dtype, use_scaler, train_loader, val_loader,
                  fixed_eval_loader=None):
    viz_batch_cpu = next(iter(val_loader))
    conf  = MODEL_SIZES[args.size]
    # Select backbone
    if args.model_type == "mamba2":
        if not _MAMBA2_AVAILABLE:
            raise ImportError("mamba2_multichannel not found")
        d_state = args.d_state or 128
        logger.info(f"Using Mamba2-MC backbone (d_state={d_state})")
        model = PatchMamba2MultiChannelEncoder(
            patch_size=args.patch_size, d_model=conf['d_model'], num_layers=conf['num_layers'],
            window_size=args.window_size, d_state=d_state,
            use_moe=args.use_moe, num_experts=args.num_experts,
            top_k=args.top_k, moe_coeff=args.moe_coeff,
        ).to(device)
    else:
        logger.info(f"Using Mamba1-MC backbone")
        model = PatchMamba1MultiChannelEncoder(
            patch_size=args.patch_size, d_model=conf['d_model'], num_layers=conf['num_layers'],
            window_size=args.window_size,
            use_moe=args.use_moe, num_experts=args.num_experts,
            top_k=args.top_k, moe_coeff=args.moe_coeff,
        ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Model params: {n_params:.1f}M")
    loss_weights = CHANNEL_LOSS_WEIGHTS.to(device)
    optimizer    = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_epochs * len(train_loader))
    scaler = GradScaler(device='cuda') if use_scaler else None
    start_epoch                = 1
    best_loss                  = float('inf')
    epochs_without_improvement = 0
    ckpt_dir                   = run_dir / "checkpoints"
    if args.init_from is not None:
        init_path = Path(args.init_from)
        if not init_path.exists():
            logger.error(f"--init_from path not found: {init_path}")
            return
        state = torch.load(init_path, map_location='cpu', weights_only=False)
        raw   = model._orig_mod if hasattr(model, '_orig_mod') else model
        missing, unexpected = raw.load_state_dict(state['model'], strict=False)
        if missing:
            logger.warning(f"init_from missing keys ({len(missing)}): {missing[:3]}")
        if unexpected:
            logger.warning(f"init_from unexpected keys ({len(unexpected)}): {unexpected[:3]}")
        logger.info(f"Warm-started encoder weights from: {init_path}")
        logger.info(f"  Source epoch={state.get('epoch','?')} | best_loss={state.get('best_loss', float('nan')):.6f}")
        logger.info("  Optimizer/scheduler/epoch reset to fresh (warm start, not resume)")
    if args.resume is not None:
        ckpt_path = args.resume if args.resume != 'latest' else ckpt_dir / 'latest.pth'
        start_epoch, best_loss, epochs_without_improvement = load_pretrain_checkpoint(
            ckpt_path, model, optimizer, scheduler, scaler, logger)
    for epoch in range(start_epoch, args.max_epochs + 1):
        avg_train_loss = train_one_epoch(
            epoch, args.max_epochs, model, train_loader, optimizer, scaler,
            scheduler, device, args, logger, amp_dtype, use_scaler, loss_weights)
        val_metrics = validate_one_epoch(model, val_loader, device, amp_dtype, loss_weights)
        is_best     = val_metrics['loss'] < best_loss
        save_mark   = ""
        if is_best:
            best_loss                  = val_metrics['loss']
            epochs_without_improvement = 0
            save_mark                  = "(*)"
        else:
            epochs_without_improvement += 1
        save_pretrain_checkpoint(ckpt_dir, model, optimizer, scheduler, scaler,
                                 epoch, best_loss, epochs_without_improvement, is_best=is_best)
        logger.info("-" * 80)
        logger.info(f"End Epoch {epoch:03d}/{args.max_epochs:03d} Summary:")
        logger.info(f"  Train Loss (weighted mse): {avg_train_loss:.6f}")
        logger.info(f"  Val Loss  (weighted mse):  {val_metrics['loss']:.6f} {save_mark}")
        log_pretrain_metrics(logger, val_metrics, prefix='Val')
        logger.info(f"  Patience:                  {epochs_without_improvement}/{args.patience}")
        logger.info("-" * 80)
        if fixed_eval_loader is not None and epoch % args.fixed_eval_interval == 0:
            fe_metrics = validate_one_epoch(model, fixed_eval_loader, device, amp_dtype, loss_weights)
            log_pretrain_metrics(logger, fe_metrics, prefix='FixedEval')
            fe_row = {"epoch": epoch, **fe_metrics}
            fe_row.pop("per_channel", None)
            with open(run_dir / "pretrain_fixed_eval.jsonl", "a") as _fh:
                _fh.write(json.dumps(fe_row) + "\n")
        model_name_tag = 'Mamba2-MC' if args.model_type == 'mamba2' else 'Mamba1-MC'
        save_reconstruction_plot(viz_batch_cpu, model, epoch, run_dir, amp_dtype, device,
                                 model_name=model_name_tag)
        if args.early_stop and epochs_without_improvement >= args.patience:
            logger.info("=" * 80)
            logger.info(f"Early stopping at epoch {epoch}. Best Val Loss: {best_loss:.6f}")
            logger.info("=" * 80)
            break
    logger.info(f"Training complete. Best Val Loss: {best_loss:.6f}")
    logger.info(f"Best model: {ckpt_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
