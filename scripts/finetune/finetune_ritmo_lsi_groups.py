#!/usr/bin/env python3
"""Train the exploratory case-level ECG2+PPG RITMO LSI-group baseline.

This script is intentionally not an implementation of time-to-event or future
LSI prediction.  It predicts whether an in-hospital LSI group is recorded
somewhere in the case from the first usable waveform recording.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import BCEWithLogitsLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ritmo_lsi_group_dataset import RITMOLSIGroupDataset
from src.models.mamba1_multichannel import PatchMamba1MultiChannelEncoder
from src.models.ritmo_lsi_group_classifier import RITMOLSIGroupClassifier


DEFAULT_COHORT = PROJECT_ROOT / "data/processed/ritmo_lsi_group_v01"
DEFAULT_CHECKPOINT = PROJECT_ROOT / (
    "experiments/pretrain/Mamba1MClarge_parquet_fall_mse_b32__fast_20260804_135110/"
    "checkpoints/best_model.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, default=DEFAULT_COHORT)
    parser.add_argument("--backbone-ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "experiments/ritmo_lsi_group")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--min-train-positives", type=int, default=10)
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="optional local directory of case_hash.npz waveform caches")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--finetune", action="store_true", help="unfreeze the pretrained encoder")
    parser.add_argument(
        "--finetune-last-layers", type=int, default=0,
        help="unfreeze only this many final encoder layers (0 means disabled)",
    )
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluate-checkpoint", type=Path, default=None,
                        help="evaluate a saved downstream checkpoint without training")
    return parser.parse_args()


def set_experiment_process_title(args: argparse.Namespace) -> str:
    """Set a compact, searchable title without exceeding 30 characters."""

    mode = f"PFT{args.finetune_last_layers}" if args.finetune_last_layers else ("FT" if args.finetune else "FRZ")
    if args.evaluate_checkpoint is not None:
        mode = "EVAL-AP-AUC"
    device = str(args.device).replace("cuda:", "g").replace("cuda", "g")
    # Example: RLSI-FRZ-g0-b8-e15-p10.  Keep only experiment-relevant fields.
    title = f"RLSI-{mode}-{device}-b{args.batch_size}-e{args.epochs}-p{args.min_train_positives}"
    title = title[:30]
    try:
        import setproctitle
        setproctitle.setproctitle(title)
    except ImportError:
        pass
    return title


def load_encoder(path: Path) -> PatchMamba1MultiChannelEncoder:
    print(f"Loading checkpoint: {path}", flush=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    d_model = int(state["patch_embed.weight"].shape[0])
    layer_indices = [int(key.split(".")[1]) for key in state if key.startswith("layers.")]
    use_moe = any(".fusion." in key for key in state)
    encoder = PatchMamba1MultiChannelEncoder(
        patch_size=int(state["patch_embed.weight"].shape[1]),
        d_model=d_model,
        num_layers=max(layer_indices) + 1,
        window_size=int(state["pos_embed"].shape[1] * state["patch_embed.weight"].shape[1]),
        use_moe=use_moe,
    )
    try:
        encoder.load_state_dict(state, strict=True)
    except RuntimeError:
        # CUDA pretraining uses mamba-ssm's wrapper module; on a CPU machine
        # the local implementation exposes the same parameters one level up.
        cpu_state = {key.replace(".mamba.", "."): value for key, value in state.items()}
        encoder.load_state_dict(cpu_state, strict=True)
    print("Loaded pretrained encoder", flush=True)
    return encoder


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    score_columns: list[str],
    predictions_path: Path | None = None,
) -> dict:
    model.eval()
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for signals, labels in loader:
            logits = model(signals.to(device, non_blocking=True))
            targets.append(labels.numpy())
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    y_true = np.concatenate(targets)
    y_prob = np.concatenate(probabilities)
    if predictions_path is not None:
        np.savez_compressed(predictions_path, targets=y_true, probabilities=y_prob,
                            label_columns=np.asarray(loader.dataset.label_columns),
                            case_hashes=loader.dataset.rows["case_hash"].to_numpy(dtype=str))
    per_label = {}
    per_label_auroc = {}
    values = []
    for index, column in enumerate(loader.dataset.label_columns):
        per_label_auroc[column] = None
        if column not in score_columns:
            per_label[column] = None
            continue
        if y_true[:, index].sum() == 0:
            per_label[column] = None
            continue
        value = float(average_precision_score(y_true[:, index], y_prob[:, index]))
        per_label[column] = value
        values.append(value)
        if np.unique(y_true[:, index]).size == 2:
            per_label_auroc[column] = float(roc_auc_score(y_true[:, index], y_prob[:, index]))
    auc_values = [value for value in per_label_auroc.values() if value is not None]
    return {"macro_average_precision": float(np.mean(values)) if values else None,
            "per_label_average_precision": per_label,
            "macro_auroc": float(np.mean(auc_values)) if auc_values else None,
            "per_label_auroc": per_label_auroc}


def main() -> int:
    args = parse_args()
    if args.finetune and args.finetune_last_layers:
        raise ValueError("choose either --finetune or --finetune-last-layers")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; pass --device cpu to override")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    process_title = set_experiment_process_title(args)
    print(f"Process title: {process_title}", flush=True)

    labels_path = args.cohort_dir / "labels.csv"
    manifest_path = args.cohort_dir / "case_manifest_private.csv"
    print("Loading cohort manifests", flush=True)
    all_labels = pd.read_csv(labels_path)
    all_columns = [column for column in all_labels if column.startswith("label_")]
    train_positive_counts = all_labels.loc[all_labels["split"].eq("train"), all_columns].sum()
    score_columns = [
        column for column in all_columns if train_positive_counts[column] >= args.min_train_positives
    ]
    excluded_columns = [column for column in all_columns if column not in score_columns]
    if not score_columns:
        raise ValueError("no labels meet --min-train-positives")
    # Retain a logit for every delivered group.  Classes below the support
    # threshold are not optimized or included in macro-AP, but remain visible
    # in saved outputs rather than silently disappearing from the task.
    train_data = RITMOLSIGroupDataset(manifest_path, labels_path, "train", all_columns, args.cache_dir)
    val_data = RITMOLSIGroupDataset(manifest_path, labels_path, "val", all_columns, args.cache_dir)
    test_data = RITMOLSIGroupDataset(manifest_path, labels_path, "test", all_columns, args.cache_dir)
    if args.cache_dir is not None:
        print(f"Waveform cache: {args.cache_dir}", flush=True)
    loaders = {
        "train": DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda"),
        "val": DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=device.type == "cuda"),
    }

    encoder = load_encoder(args.backbone_ckpt)
    print("Constructing classifier", flush=True)
    model = RITMOLSIGroupClassifier(
        encoder, n_labels=len(train_data.label_columns),
        max_segments=int(train_data.rows.iloc[0]["segment_count"]), channels=train_data.channels,
    )
    print(f"Input channels: {list(train_data.channels)}", flush=True)
    print(f"Moving classifier to {device}", flush=True)
    model = model.to(device)
    print("Classifier ready", flush=True)
    if args.evaluate_checkpoint is not None:
        saved = torch.load(args.evaluate_checkpoint, map_location="cpu", weights_only=False)
        if saved["label_columns"] != train_data.label_columns:
            raise ValueError("checkpoint label order differs from the cohort")
        model.load_state_dict(saved["model"], strict=True)
        del saved
        run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=False)
        result = {"checkpoint": str(args.evaluate_checkpoint),
                  "active_label_columns": score_columns, "excluded_label_columns": excluded_columns,
                  "checkpoint_selection": "original validation macro AP; no reselection"}
        for split in ("val", "test"):
            result[split] = evaluate(model, loaders[split], device, score_columns,
                                     run_dir / f"{split}_predictions.npz")
        (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return 0
    partial_finetune = args.finetune_last_layers > 0
    if partial_finetune:
        if args.finetune_last_layers > len(model.encoder.layers):
            raise ValueError("--finetune-last-layers exceeds encoder depth")
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
        for layer in model.encoder.layers[-args.finetune_last_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        for parameter in model.encoder.norm.parameters():
            parameter.requires_grad = True
        print(f"Partial encoder fine-tuning: final {args.finetune_last_layers} layers", flush=True)
    elif not args.finetune:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False

    train_labels = train_data.rows[train_data.label_columns].to_numpy(dtype=np.float32)
    positives = train_labels.sum(axis=0)
    pos_weight = torch.tensor((len(train_data) - positives) / np.maximum(positives, 1), device=device)
    loss_mask = torch.tensor(
        [column in score_columns for column in train_data.label_columns], dtype=torch.float32, device=device
    )
    criterion = BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    if args.finetune or partial_finetune:
        optimizer = AdamW(
            [
                {"params": model.encoder.parameters(), "lr": args.backbone_lr},
                {"params": list(model.aggregator.parameters()) + list(model.head.parameters()), "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )

    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Writing experiment outputs to {run_dir}", flush=True)
    best = -float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if not args.finetune and not partial_finetune:
            model.encoder.eval()
        losses = []
        for signals, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            logits = model(signals.to(device, non_blocking=True))
            loss_values = criterion(logits, labels.to(device, non_blocking=True))
            loss = (loss_values * loss_mask).sum() / (loss_mask.sum() * loss_values.shape[0])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_metrics = evaluate(model, loaders["val"], device, score_columns)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metrics}
        history.append(record)
        print(json.dumps(record, sort_keys=True))
        if val_metrics["macro_average_precision"] > best:
            best = val_metrics["macro_average_precision"]
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_metrics": val_metrics,
                 "label_columns": train_data.label_columns, "finetune": args.finetune,
                 "finetune_last_layers": args.finetune_last_layers},
                run_dir / "best_model.pth",
            )
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device, weights_only=False)["model"])
    result = {"best_validation_macro_average_precision": best, "test": evaluate(model, loaders["test"], device, score_columns),
              "history": history, "task": "experimental_inhospital_fixed_window_future_lsi_group_prediction",
              "active_label_columns": score_columns, "excluded_label_columns": excluded_columns,
              "finetune_last_layers": args.finetune_last_layers,
              "train_positive_counts": {key: int(value) for key, value in train_positive_counts.items()}}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["test"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
