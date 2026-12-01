"""Evaluate retained Stage 1 artifacts without training."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def bootstrap(y, p, columns, active, rr=None):
    def score(ind):
        ap, auc, mrr = [], [], []
        groups = {}
        for j, name in enumerate(columns):
            target, prob = y[ind, j], p[ind, j]
            positives = int(target.sum())
            a = b = None
            if name in active and positives:
                a = float(average_precision_score(target, prob))
                ap.append(a)
                if positives < len(ind):
                    b = float(roc_auc_score(target, prob))
                    auc.append(b)
                if rr is not None:
                    ranks = rr[ind, j]
                    ranks = ranks[np.isfinite(ranks)]
                    if ranks.size:
                        mrr.append(float(ranks.mean()))
            groups[name] = [positives, a, b]
        return [float(np.mean(v)) if v else None for v in (ap, auc, mrr)], groups

    point, groups = score(np.arange(len(y)))
    rng = np.random.default_rng(42)
    draws = [score(rng.integers(0, len(y), len(y)))[0] for _ in range(1000)]
    ci = []
    for metric in zip(*draws):
        values = [v for v in metric if v is not None]
        ci.append(np.quantile(values, [.025, .975]).tolist() if values else None)
    return dict(point=point, ci=ci, groups=groups)


def timing(checkpoint):
    import torch
    from torch.utils.data import DataLoader
    from scripts.finetune.finetune_ritmo_lsi_group_timing import (
        DEFAULT_CHECKPOINT, RITMOLSIGroupTimingClassifier,
        RITMOLSIGroupTimingDataset, load_encoder,
    )

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    columns = state["label_columns"]
    cohort = Path("data/processed/ritmo_inh_stage1_early15_timing_v01")
    cache = Path("data/processed/ritmo_inh_stage1_4ch_imputed_v01/waveform_cache")
    dataset = RITMOLSIGroupTimingDataset(
        cohort / "case_manifest_private.csv", cohort / "labels_with_timing.csv",
        "test", columns, cache,
    )
    model = RITMOLSIGroupTimingClassifier(
        load_encoder(DEFAULT_CHECKPOINT), n_labels=len(columns), n_temporal_bins=16,
        max_segments=int(dataset.rows.iloc[0].segment_count), channels=dataset.channels,
    )
    model.load_state_dict(state["model"], strict=True)
    model.cuda().eval()
    targets, probs, ranks = [], [], []
    with torch.inference_mode():
        for signals, occurrence, bins in DataLoader(dataset, batch_size=4):
            pred = model(signals.cuda())
            logits = pred["temporal_logits"].cpu().numpy()
            bins = bins.numpy()
            actual = np.take_along_axis(logits, np.maximum(bins, 0)[..., None], axis=2)
            rr = 1 / (1 + (logits > actual).sum(axis=2))
            targets.append(occurrence.numpy())
            probs.append(pred["occurrence_logits"].sigmoid().cpu().numpy())
            ranks.append(np.where(bins >= 0, rr, np.nan))
    return dict(targets=np.concatenate(targets), probabilities=np.concatenate(probs),
                rr=np.concatenate(ranks), label_columns=np.asarray(columns),
                case_hashes=dataset.rows.case_hash.to_numpy(dtype=str)), state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["occurrence", "timing"])
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    if args.mode == "timing":
        checkpoint = Path("experiments/ritmo_s1_early15_timing_pft1/20260922_155928/best_model.pth")
        data, meta = timing(checkpoint)
        np.savez_compressed(out / "timing_pft_predictions.npz", **data)
        jobs = [("timing_pft", checkpoint, data, meta)]
    else:
        jobs = []
        for name in ("frozen", "pft1"):
            root = Path("experiments/ritmo_ap_auroc") / f"4ch_imputed_{name}_b8"
            (path,) = root.glob("*/*/test_predictions.npz")
            with np.load(path, allow_pickle=False) as archive:
                data = dict(archive)
            meta = json.loads(path.with_name("metrics.json").read_text())
            jobs.append((f"occurrence_{name}", path, data, meta))
    for name, path, data, meta in jobs:
        assert len(set(data["case_hashes"])) == len(data["targets"])
        result = bootstrap(data["targets"], data["probabilities"], data["label_columns"],
                           meta["active_label_columns"], data.get("rr"))
        result.update(source=str(path), checkpoint=str(meta.get("checkpoint", path)),
                      slurm_job_id=os.getenv("SLURM_JOB_ID"), bootstrap_seed=42,
                      bootstrap_resamples=1000, git_commit=None)
        (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
