"""Export mean-pooled frozen TRU-FM embeddings from retained segments."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.finetune.finetune_ritmo_lsi_group_timing import load_encoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "provenance.json").write_text(json.dumps(
        {"command": sys.argv, "checkpoint": str(args.checkpoint),
         "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         "slurm_job_id": os.getenv("SLURM_JOB_ID")}, indent=2) + "\n")
    rows = pd.read_csv(args.cohort / "case_manifest_private.csv")
    encoder = load_encoder(args.checkpoint).cuda().eval()
    pooled = []
    with torch.inference_mode():
        for row in rows.itertuples(index=False):
            with np.load(row.cache_path) as cache:
                samples = torch.from_numpy(cache["signals"])
            segments = []
            for samples8 in samples.split(8):
                x = samples8.cuda()
                ids = torch.arange(4, device=x.device).expand(len(x), -1)
                embedding = encoder(x, ids, torch.zeros_like(x, dtype=torch.bool),
                                    torch.ones_like(ids, dtype=torch.bool), return_features=True)
                segments.append(embedding.mean(dim=1))
            pooled.append(torch.cat(segments).mean(dim=0).cpu().numpy())
    np.savez_compressed(args.output / "embeddings.npz", embeddings=np.stack(pooled),
                        case_hashes=rows.case_hash.to_numpy(dtype=str))


if __name__ == "__main__":
    main()
