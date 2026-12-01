"""Train one patient-grouped Stage 1 fold with optional GRU trend fusion."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from scripts.compare_stage1_patient_oof import score as occurrence_metrics

from scripts.finetune.finetune_ritmo_lsi_group_timing import load_encoder
from src.models.mamba1_multichannel import PatchMamba1MultiChannelEncoder
from src.models.ritmo_downstream import TemporalSegmentAggregator

sys.path.insert(0, "experiments/stage1_followup_2026-12-01")
from experiment_a import bootstrap

TREND = ("HR", "SPO2", "RR", "NBPS", "NBPD", "NBPM", "AR1S", "AR1D", "AR1M", "CO2EX")


def minute_trend(row):
    import h5py

    waveform = Path(row.waveform_path)
    minutes = np.zeros((5, len(TREND), 2), dtype=np.float32)
    start = row.window_start_matlab_datenum
    duration = row.segment_count * row.segment_samples / row.sample_rate_hz
    try:
        with h5py.File(waveform.parent.parent / "trend" / waveform.name) as handle:
            for index, name in enumerate(TREND):
                if name not in handle or name + "_time" not in handle:
                    continue
                values = np.asarray(handle[name]).ravel()
                times = np.asarray(handle[name + "_time"]).ravel()
                if values.dtype.kind != "f" or times.dtype.kind != "f" or len(values) != len(times):
                    continue
                seconds = (times - start) * 86400
                for minute in range(5):
                    keep = np.isfinite(values) & (seconds >= 60 * minute) & (
                        seconds < min(duration, 60 * (minute + 1)))
                    if keep.any():
                        minutes[minute, index] = [np.arcsinh(values[keep].mean()), 1]
    except OSError:
        pass
    return minutes


class Cases(Dataset):
    def __init__(self, rows, labels, timing, trends):
        self.rows = list(rows.itertuples(index=False))
        self.y = rows[labels].to_numpy(dtype=np.float32)
        self.bins = (rows[["bin_" + label[6:] for label in labels]].to_numpy(dtype=np.int64)
                     if timing else np.full(self.y.shape, -1, dtype=np.int64))
        self.trends = trends

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(row.cache_path) as record:
            signals = record["signals"]
            positions = record["positions"] if "positions" in record else np.arange(len(signals))
        return signals, positions, self.y[index], self.bins[index], self.trends.get(
            row.case_hash, np.zeros((5, len(TREND), 2), dtype=np.float32))


class Model(nn.Module):
    def __init__(self, encoder, labels, timing, trend):
        super().__init__()
        self.encoder = encoder
        self.aggregator = TemporalSegmentAggregator(encoder.d_model, max_segments=70)
        self.trend = trend
        if trend:
            self.trend_input = nn.Sequential(nn.LayerNorm(2 * len(TREND)),
                                             nn.Linear(2 * len(TREND), 256), nn.GELU())
            self.gru = nn.GRU(256, 256, num_layers=2, batch_first=True, dropout=.1)
            self.trend_norm = nn.LayerNorm(256)
            self.trend_score = nn.Linear(256, 1)
        width = encoder.d_model + (256 if trend else 0)
        self.occurrence = nn.Sequential(nn.Dropout(.1), nn.Linear(width, labels))
        self.timing = nn.Linear(width, labels * 16) if timing else None

    def encode(self, x):
        channels = torch.arange(4, device=x.device).expand(len(x), -1)
        return self.encoder(x, channels, torch.zeros_like(x, dtype=torch.bool),
                            torch.ones_like(channels, dtype=torch.bool),
                            return_features=True).mean(1)

    def forward(self, signals, positions, trend):
        chunks = signals.squeeze(0).split(8)
        train_encoder = self.encoder.training and torch.is_grad_enabled()
        features = torch.cat([checkpoint(self.encode, c, use_reentrant=False)
                              if train_encoder else self.encode(c) for c in chunks])
        full = features.new_zeros((1, 70, features.shape[-1]))
        full[0, positions[0]] = features
        mask = torch.zeros((1, 70), dtype=torch.bool, device=features.device)
        mask[0, positions[0]] = True
        pooled = self.aggregator(full, mask)
        if self.trend:
            sequence, _ = self.gru(self.trend_input(trend.flatten(2)))
            sequence = self.trend_norm(sequence)
            weights = self.trend_score(sequence).softmax(1)
            pooled = torch.cat((pooled, (weights * sequence).sum(1)), dim=-1)
        return self.occurrence(pooled), (self.timing(pooled).reshape(1, -1, 16)
                                         if self.timing is not None else None)


def evaluate(model, loader):
    model.eval()
    targets, probs, ranks = [], [], []
    with torch.inference_mode():
        for signals, positions, y, bins, trend in loader:
            p, logits = model(signals.cuda(), positions.cuda(), trend.cuda())
            targets.append(y.numpy())
            probs.append(p.sigmoid().cpu().numpy())
            if logits is not None:
                pred = logits.cpu().numpy()
                b = bins.numpy()
                correct = np.take_along_axis(pred, np.maximum(b, 0)[..., None], axis=2)
                ranks.append(np.where(b >= 0, 1 / (1 + (pred > correct).sum(2)), np.nan))
    return np.concatenate(targets), np.concatenate(probs), np.concatenate(ranks) if ranks else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("protocol", choices=("occurrence", "timing"))
    parser.add_argument("variant", choices=("frozen", "pft", "random"))
    parser.add_argument("fold", type=int, choices=range(5))
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--trend", action="store_true")
    args = parser.parse_args()
    if (args.backbone is None) != (args.variant == "random"):
        parser.error("Provide a backbone exactly for pretrained variants")
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(command=sys.argv, commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), slurm_job_id=os.getenv("SLURM_JOB_ID"),
        batch=1, epochs=15, head_lr=.001, backbone_lr=.00001)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.manual_seed(args.seed)
    timing = args.protocol == "timing"
    manifest = pd.read_csv(args.cohort / "case_manifest_private.csv")
    label_file = "labels_with_timing.csv" if timing else "labels.csv"
    rows = pd.read_csv(args.cohort / label_file).merge(manifest, on="case_hash", validate="one_to_one")
    labels = [c for c in rows if c.startswith("label_")]
    active = [label for label in labels if all(rows.loc[~rows.fold.isin(
        [fold, (fold + 1) % 5]), label].sum() >= 10 for fold in range(5))]
    val_fold = (args.fold + 1) % 5
    tren = rows.loc[~rows.fold.isin([args.fold, val_fold])]
    val = rows.loc[rows.fold.eq(val_fold)]
    test = rows.loc[rows.fold.eq(args.fold)]
    trends = {r.case_hash: minute_trend(r) for r in rows.itertuples()} if args.trend else {}
    train_loader = DataLoader(Cases(tren, labels, timing, trends), batch_size=1, shuffle=True)
    val_loader = DataLoader(Cases(val, labels, timing, trends), batch_size=1)
    encoder = load_encoder(args.backbone) if args.backbone else PatchMamba1MultiChannelEncoder(
        patch_size=8, d_model=1024, num_layers=24, window_size=1024, use_moe=False)
    encoder.requires_grad_(args.variant == "random")
    if args.variant == "pft":
        encoder.layers[-1].requires_grad_()
        encoder.norm.requires_grad_()
    model = Model(encoder, len(labels), timing, args.trend).cuda()
    groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")],
               "lr": .001}]
    if args.variant != "frozen":
        groups.append({"params": [p for p in encoder.parameters() if p.requires_grad], "lr": .00001})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    select = [labels.index(c) for c in active]
    counts = tren[active].sum().to_numpy(dtype=np.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor((len(tren) - counts) / counts).cuda())
    best = -np.inf
    checkpoint_path = args.out / "best_model.pth"
    for epoch in range(1, 16):
        model.train()
        if args.variant == "frozen":
            encoder.eval()
        for signals, positions, y, bins, trend in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output, localization = model(signals.cuda(), positions.cuda(), trend.cuda())
            loss = criterion(output[:, select], y[:, select].cuda())
            if timing:
                b = bins[:, select].cuda()
                present = b >= 0
                time_loss = nn.functional.cross_entropy(localization[:, select][present], b[present]) if present.any() else 0
                loss = .5 * (loss + time_loss)
            loss.backward()
            optimizer.step()
        y, p, rr = evaluate(model, val_loader)
        validation = occurrence_metrics(y[:, select], p[:, select]).tolist()
        score = validation[0]
        if timing:
            mrr = [float(np.nanmean(rr[:, j])) for j in select if np.isfinite(rr[:, j]).any()]
            validation.append(float(np.mean(mrr)))
            score = .5 * (score + validation[2])
        print(json.dumps({"epoch": epoch, "val_selection": score, "val": validation}), flush=True)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "validation": score}, checkpoint_path)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model"])
    y, p, rr = evaluate(model, DataLoader(Cases(test, labels, timing, trends), batch_size=1))
    np.savez_compressed(args.out / "test_predictions.npz", targets=y[:, select],
                        probabilities=p[:, select], label_columns=np.asarray(active),
                        case_hashes=test.case_hash.to_numpy(dtype=str), folds=test.fold.to_numpy(),
                        **({"rr": rr[:, select]} if rr is not None else {}))
    result = bootstrap(y, p, labels, active, rr)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
