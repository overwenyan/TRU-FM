#!/usr/bin/env python3
"""Train the in-hospital Stage-2 continuous-alert waveform baseline."""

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

from src.data.ritmo_lsi_group_dataset import RITMOStage2Dataset
from src.models.mamba1_multichannel import PatchMamba1MultiChannelEncoder
from src.models.ritmo_lsi_group_classifier import RITMOLSIGroupClassifier

DEFAULT_CHECKPOINT = PROJECT_ROOT / (
    "experiments/pretrain/Mamba1MClarge_parquet_fall_mse_b32__fast_20260804_135110/"
    "checkpoints/best_model.pth"
)
STRATA = ("0_30m", "30_60m", "1_2h", "2_4h")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--finetune-last-layers", type=int, default=0)
    parser.add_argument("--min-train-positives", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def set_process_title(args: argparse.Namespace) -> str:
    variant = f"pft{args.finetune_last_layers}" if args.finetune_last_layers else "frozen"
    title = f"lsi-s2@trufm@{variant}"[:30]
    try:
        import setproctitle
        setproctitle.setproctitle(title)
    except ImportError:
        pass
    return title


def load_encoder(path: Path) -> PatchMamba1MultiChannelEncoder:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    layers = [int(key.split(".")[1]) for key in state if key.startswith("layers.")]
    encoder = PatchMamba1MultiChannelEncoder(
        patch_size=int(state["patch_embed.weight"].shape[1]),
        d_model=int(state["patch_embed.weight"].shape[0]),
        num_layers=max(layers) + 1,
        window_size=int(state["pos_embed"].shape[1] * state["patch_embed.weight"].shape[1]),
        use_moe=any(".fusion." in key for key in state),
    )
    try:
        encoder.load_state_dict(state, strict=True)
    except RuntimeError:
        encoder.load_state_dict({key.replace(".mamba.", "."): value for key, value in state.items()}, strict=True)
    return encoder


def metric_block(y: np.ndarray, p: np.ndarray, eligible: np.ndarray, labels: list[str], active: set[str]) -> dict:
    per_label: dict[str, dict[str, float | int | None]] = {}
    aps, aucs, normalized = [], [], []
    for index, label in enumerate(labels):
        mask = eligible[:, index].astype(bool)
        truth, score = y[mask, index], p[mask, index]
        positives = int(truth.sum())
        if label not in active or positives == 0:
            per_label[label] = {"average_precision": None, "auroc": None, "normalized_average_precision": None,
                                "prevalence": float(truth.mean()) if truth.size else None,
                                "positives": positives, "eligible": int(mask.sum())}
            continue
        ap = float(average_precision_score(truth, score)); prevalence = float(truth.mean())
        nap = float(max((ap - prevalence) / max(1.0 - prevalence, 1e-12), 0.0))
        auc = float(roc_auc_score(truth, score)) if np.unique(truth).size == 2 else None
        aps.append(ap); normalized.append(nap)
        if auc is not None:
            aucs.append(auc)
        per_label[label] = {"average_precision": ap, "auroc": auc, "normalized_average_precision": nap,
                            "prevalence": prevalence, "positives": positives, "eligible": int(mask.sum())}
    return {"macro_average_precision": float(np.mean(aps)) if aps else None,
            "macro_auroc": float(np.mean(aucs)) if aucs else None,
            "macro_normalized_average_precision": float(np.mean(normalized)) if normalized else None,
            "per_label": per_label}


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, active: set[str]) -> dict:
    model.eval(); targets=[]; probabilities=[]; masks=[]; strata=[]
    with torch.no_grad():
        for signals, target, eligible, stratum in loader:
            logits = model(signals.to(device, non_blocking=True))
            targets.append(target.numpy()); masks.append(eligible.numpy()); strata.append(stratum.numpy())
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    y=np.concatenate(targets); p=np.concatenate(probabilities); eligible=np.concatenate(masks); s=np.concatenate(strata)
    result = {"overall": metric_block(y, p, eligible, loader.dataset.label_columns, active), "time_strata": {}}
    for index, name in enumerate(STRATA):
        selected = s == index
        result["time_strata"][name] = metric_block(
            y[selected], p[selected], eligible[selected], loader.dataset.label_columns, active
        )
    stratum_naps = [
        block["macro_normalized_average_precision"] for block in result["time_strata"].values()
        if block["macro_normalized_average_precision"] is not None
    ]
    result["official_style_mean_stratum_normalized_ap"] = float(np.mean(stratum_naps)) if stratum_naps else None
    return result


def main() -> int:
    args = parse_args(); torch.manual_seed(args.seed); np.random.seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    print(f"Process title: {set_process_title(args)}", flush=True)
    targets = pd.read_csv(args.cohort_dir / "targets.csv", nrows=1)
    labels = [column for column in targets if column.startswith("label_")]
    datasets = {split: RITMOStage2Dataset(args.cohort_dir, split, labels) for split in ("train", "val", "test")}
    train_rows = datasets["train"].rows
    eligible_columns = datasets["train"].eligible_columns
    positives = np.array([
        ((train_rows[label] == 1) & (train_rows[eligible] == 1)).sum()
        for label, eligible in zip(labels, eligible_columns)
    ], dtype=np.float32)
    eligible_counts = np.array([train_rows[column].sum() for column in eligible_columns], dtype=np.float32)
    active = {label for label, count in zip(labels, positives) if count >= args.min_train_positives}
    if not active:
        raise ValueError("no labels meet minimum eligible-positive support")
    print(json.dumps({"windows": {k: len(v) for k,v in datasets.items()},
                      "active_labels": sorted(active), "train_eligible_positives": dict(zip(labels, positives.astype(int).tolist()))}), flush=True)
    loaders = {split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                                 num_workers=args.num_workers, pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
               for split, dataset in datasets.items()}
    model = RITMOLSIGroupClassifier(load_encoder(args.backbone_ckpt), n_labels=len(labels),
                                    max_segments=int(train_rows.iloc[0].segment_count), channels=datasets["train"].channels).to(device)
    for parameter in model.encoder.parameters(): parameter.requires_grad = False
    if not 0 <= args.finetune_last_layers <= len(model.encoder.layers):
        raise ValueError("--finetune-last-layers is outside encoder depth")
    if args.finetune_last_layers:
        for layer in model.encoder.layers[-args.finetune_last_layers:]:
            for parameter in layer.parameters(): parameter.requires_grad = True
        for parameter in model.encoder.norm.parameters(): parameter.requires_grad = True
    active_mask = torch.tensor([label in active for label in labels], dtype=torch.float32, device=device)
    pos_weight = torch.tensor((eligible_counts - positives) / np.maximum(positives, 1), device=device)
    criterion = BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    encoder_parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    head_parameters = [parameter for name, parameter in model.named_parameters() if not name.startswith("encoder.")]
    groups = [{"params": head_parameters, "lr": args.lr}]
    if encoder_parameters:
        groups.append({"params": encoder_parameters, "lr": args.backbone_lr})
    optimizer = AdamW(groups, weight_decay=1e-4)
    run = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S"); run.mkdir(parents=True, exist_ok=False)
    best = -float("inf"); history=[]
    for epoch in range(1, args.epochs + 1):
        model.train()
        if not args.finetune_last_layers: model.encoder.eval()
        losses=[]
        for signals, target, eligible, _ in loaders["train"]:
            signals=signals.to(device, non_blocking=True); target=target.to(device); eligible=eligible.to(device)
            optimizer.zero_grad(set_to_none=True); logits=model(signals)
            mask=eligible*active_mask.unsqueeze(0)
            loss=(criterion(logits,target)*mask).sum()/mask.sum().clamp_min(1)
            loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
        validation=evaluate(model,loaders["val"],device,active)
        selection=validation["official_style_mean_stratum_normalized_ap"]
        record={"epoch":epoch,"train_loss":float(np.mean(losses)),"selection_normalized_ap":selection,
                "macro_ap":validation["overall"]["macro_average_precision"],
                "macro_auroc":validation["overall"]["macro_auroc"]}
        history.append(record); print(json.dumps(record),flush=True)
        if selection > best:
            best=selection
            torch.save({"model":model.state_dict(),"epoch":epoch,"label_columns":labels,"active_label_columns":sorted(active)},run/"best_model.pth")
    checkpoint=torch.load(run/"best_model.pth",map_location=device,weights_only=False); model.load_state_dict(checkpoint["model"])
    result={"task":"in_hospital_stage2_continuous_alert_development","best_epoch":checkpoint["epoch"],
            "best_validation_official_style_normalized_ap":best,"active_label_columns":sorted(active),
            "excluded_label_columns":[label for label in labels if label not in active],
            "test":evaluate(model,loaders["test"],device,active),"history":history,
            "metric_note":"zero-floored (AP-prevalence)/(1-prevalence), macro-averaged within each time stratum"}
    (run/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["test"],indent=2),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
