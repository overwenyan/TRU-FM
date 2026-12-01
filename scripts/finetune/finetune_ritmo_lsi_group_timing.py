#!/usr/bin/env python3
"""Train a legacy ten-group occurrence plus 15-minute timing prototype.

This is an in-hospital Stage-1 development experiment. It is not the official
five-category task until the delivered LSI descriptions have been mapped by an
authoritative clinical data dictionary.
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
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ritmo_lsi_group_dataset import RITMOLSIGroupTimingDataset
from src.models.mamba1_multichannel import PatchMamba1MultiChannelEncoder
from src.models.ritmo_lsi_group_classifier import RITMOLSIGroupTimingClassifier

DEFAULT_CHECKPOINT = PROJECT_ROOT / (
    "experiments/pretrain/Mamba1MClarge_parquet_fall_mse_b32__fast_20260804_135110/"
    "checkpoints/best_model.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--finetune-last-layers", type=int, default=0)
    parser.add_argument("--min-train-positives", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_process_title(args: argparse.Namespace) -> str:
    variant = f"pft{args.finetune_last_layers}" if args.finetune_last_layers else "frozen"
    title = f"lsi-s1@trufm@{variant}"[:30]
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
        d_model=int(state["patch_embed.weight"].shape[0]), num_layers=max(layers) + 1,
        window_size=int(state["pos_embed"].shape[1] * state["patch_embed.weight"].shape[1]),
        use_moe=any(".fusion." in key for key in state),
    )
    try:
        encoder.load_state_dict(state, strict=True)
    except RuntimeError:
        encoder.load_state_dict({key.replace(".mamba.", "."): value for key, value in state.items()}, strict=True)
    return encoder


def metrics(model: torch.nn.Module, loader: DataLoader, device: torch.device, active: list[str]) -> dict:
    model.eval(); occurrences=[]; probabilities=[]; temporal_bins=[]; temporal_logits=[]
    with torch.no_grad():
        for signals, occurrence, bins in loader:
            output = model(signals.to(device, non_blocking=True))
            occurrences.append(occurrence.numpy())
            probabilities.append(torch.sigmoid(output["occurrence_logits"]).cpu().numpy())
            temporal_bins.append(bins.numpy())
            temporal_logits.append(output["temporal_logits"].cpu().numpy())
    y = np.concatenate(occurrences); p = np.concatenate(probabilities)
    bins = np.concatenate(temporal_bins); logits = np.concatenate(temporal_logits)
    per_ap={}; per_auc={}; per_mrr={}; ap_values=[]; auc_values=[]; mrr_values=[]
    for index, label in enumerate(loader.dataset.label_columns):
        if label not in active or y[:, index].sum() == 0:
            per_ap[label] = per_auc[label] = per_mrr[label] = None; continue
        ap = float(average_precision_score(y[:, index], p[:, index])); per_ap[label]=ap; ap_values.append(ap)
        if np.unique(y[:, index]).size == 2:
            auc=float(roc_auc_score(y[:, index], p[:, index])); per_auc[label]=auc; auc_values.append(auc)
        else: per_auc[label]=None
        positive = bins[:, index] >= 0
        ranks = 1 + (logits[positive, index, :] > logits[positive, index, bins[positive, index], None]).sum(axis=1)
        mrr=float(np.mean(1.0 / ranks)); per_mrr[label]=mrr; mrr_values.append(mrr)
    return {"macro_average_precision": float(np.mean(ap_values)), "macro_auroc": float(np.mean(auc_values)),
            "macro_mean_reciprocal_rank": float(np.mean(mrr_values)),
            "per_label_average_precision": per_ap, "per_label_auroc": per_auc,
            "per_label_mean_reciprocal_rank": per_mrr}


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    device=torch.device(args.device); print(f"Process title: {set_process_title(args)}", flush=True)
    labels_path=args.cohort_dir / "labels_with_timing.csv"; manifest_path=args.cohort_dir / "case_manifest_private.csv"
    labels=pd.read_csv(labels_path); columns=[column for column in labels if column.startswith("label_")]
    counts=labels.loc[labels.split.eq("train"), columns].sum()
    active=[column for column in columns if counts[column] >= args.min_train_positives]
    if not active: raise ValueError("no labels meet minimum support")
    datasets={split: RITMOLSIGroupTimingDataset(manifest_path, labels_path, split, columns, args.cache_dir) for split in ("train", "val", "test")}
    loaders={split: DataLoader(data, batch_size=args.batch_size, shuffle=split == "train", num_workers=args.num_workers,
                               pin_memory=device.type == "cuda") for split,data in datasets.items()}
    model=RITMOLSIGroupTimingClassifier(load_encoder(args.backbone_ckpt), n_labels=len(columns), n_temporal_bins=16,
                                        max_segments=int(datasets["train"].rows.iloc[0].segment_count), channels=datasets["train"].channels).to(device)
    for parameter in model.encoder.parameters(): parameter.requires_grad=False
    if args.finetune_last_layers < 0 or args.finetune_last_layers > len(model.encoder.layers):
        raise ValueError("--finetune-last-layers must be between zero and encoder depth")
    if args.finetune_last_layers:
        for layer in model.encoder.layers[-args.finetune_last_layers:]:
            for parameter in layer.parameters(): parameter.requires_grad=True
        for parameter in model.encoder.norm.parameters(): parameter.requires_grad=True
        print(f"Fine-tuning final {args.finetune_last_layers} encoder layer(s)", flush=True)
    pos=counts.reindex(columns).to_numpy(dtype=np.float32)
    occurrence_loss=BCEWithLogitsLoss(pos_weight=torch.tensor((len(datasets["train"])-pos)/np.maximum(pos,1), device=device), reduction="none")
    timing_loss=CrossEntropyLoss()
    active_mask=torch.tensor([label in active for label in columns], dtype=torch.float32, device=device)
    encoder_parameters=[parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    head_parameters=[parameter for name,parameter in model.named_parameters()
                     if not name.startswith("encoder.") and parameter.requires_grad]
    groups=[{"params":head_parameters,"lr":args.lr}]
    if encoder_parameters: groups.append({"params":encoder_parameters,"lr":args.backbone_lr})
    optimizer=AdamW(groups, weight_decay=1e-4)
    run=args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S"); run.mkdir(parents=True, exist_ok=False)
    best=-float("inf"); history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        if not args.finetune_last_layers: model.encoder.eval()
        losses=[]
        for signals, occurrence, bins in loaders["train"]:
            optimizer.zero_grad(set_to_none=True); output=model(signals.to(device, non_blocking=True)); occurrence=occurrence.to(device); bins=bins.to(device)
            occ=(occurrence_loss(output["occurrence_logits"], occurrence)*active_mask).sum()/(active_mask.sum()*occurrence.shape[0])
            eligible=(bins >= 0) & active_mask.bool().unsqueeze(0)
            time=timing_loss(output["temporal_logits"][eligible], bins[eligible]) if eligible.any() else torch.zeros((),device=device)
            loss=0.5*occ+0.5*time; loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
        val=metrics(model,loaders["val"],device,active); selection=0.5*val["macro_average_precision"]+0.5*val["macro_mean_reciprocal_rank"]
        record={"epoch":epoch,"train_loss":float(np.mean(losses)),"selection_score_raw_ap_mrr":selection,**val};history.append(record);print(json.dumps(record,sort_keys=True),flush=True)
        if selection>best:
            best=selection;torch.save({"model":model.state_dict(),"epoch":epoch,"label_columns":columns,"active_label_columns":active},run/"best_model.pth")
    model.load_state_dict(torch.load(run/"best_model.pth",map_location=device,weights_only=False)["model"])
    result={"task":"in_hospital_stage1_development_10_legacy_groups","active_label_columns":active,
            "excluded_label_columns":[column for column in columns if column not in active],"best_validation_selection_score_raw_ap_mrr":best,
            "test":metrics(model,loaders["test"],device,active),"history":history,
            "finetune_last_layers":args.finetune_last_layers,
            "timing_metric_note":"raw MRR; PDF normalized-MRR implementation pending official evaluation definition"}
    (run/"metrics.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result["test"],indent=2),flush=True)


if __name__ == "__main__": main()
