"""Choose a backbone by mean original-split validation score only."""
import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=("occurrence", "timing"))
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    root = Path("experiments/stage1_followup_2026-12-01")
    key = ("best_validation_macro_average_precision" if args.protocol == "occurrence"
           else "best_validation_selection_score_raw_ap_mrr")
    scores = {}
    for init in ("august", "october"):
        scores[init] = []
        for variant in ("frozen", "pft"):
            for seed in range(3):
                folder = root / f"{args.protocol}_{init}_{variant}_s{seed}"
                (metrics,) = folder.glob("*/metrics.json")
                scores[init].append(json.loads(metrics.read_text())[key])
    averages = {init: mean(values) for init, values in scores.items()}
    winner = max(averages, key=averages.get)
    if winner == "august":
        ckpt = Path("experiments/pretrain/Mamba1MClarge_parquet_fall_mse_b32__fast_20260804_135110"
                    "/checkpoints/best_model.pth")
    else:
        (ckpt,) = Path("experiments/pretrain_4ch_warmstart").glob("*/checkpoints/best_model.pth")
    if args.details:
        print(json.dumps({"protocol": args.protocol, "criterion": key, "scores": scores,
                          "mean": averages, "winner": winner, "checkpoint": str(ckpt)}, indent=2))
    else:
        print(ckpt)


if __name__ == "__main__":
    main()
