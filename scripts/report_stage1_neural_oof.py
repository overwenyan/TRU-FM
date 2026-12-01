"""Append completed neural OOF comparisons to the Stage 1 follow-up."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_stage1_lightgbm import summary


def load_pooled(paths):
    data = []
    for path in paths:
        with np.load(path, allow_pickle=False) as source:
            data.append(dict(source))
    columns = data[0]["label_columns"]
    assert all(np.array_equal(x["label_columns"], columns) for x in data)
    ids = np.concatenate([x["case_hashes"] for x in data])
    order = np.argsort(ids)
    assert len(set(ids)) == len(ids)
    return (ids[order], columns, *[
        np.concatenate([x[k] for x in data])[order]
        for k in ("targets", "folds", "probabilities")
    ])


def paths(root, protocol, variant, seed):
    if variant == "late":
        return [root / f"late_{protocol}" / f"{protocol}_late_fusion_seed{seed}" / "oof_predictions.npz"]
    return [root / f"{protocol}_{variant}_s{seed}" / f"fold{k}" / "test_predictions.npz"
            for k in range(5)]


def ci(point, interval):
    return f"{point:.4f} [{interval[0]:.4f}, {interval[1]:.4f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    marker = "## Neural and fusion OOF results"
    if marker in args.report.read_text():
        raise ValueError("Neural report already exists")
    sections = [marker, "", "LightGBM waveform + trend is the primary comparator.", ""]
    missing = []
    groups = []
    for protocol in ("occurrence", "timing"):
        sections.extend([f"### {protocol.title()}", "",
            "| Configuration | AP (95% CI) | AUROC (95% CI) | Fold AP mean ± SD | Fold AUROC mean ± SD | ΔAP vs wave + trend (CI) | ΔAUROC vs wave + trend (CI) | ΔAP vs wave (CI) | ΔAUROC vs wave (CI) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        baseline = [[load_pooled([args.root / "lightgbm" / f"{protocol}_{mode}_seed{s}" /
                     "oof_predictions.npz"]) for s in range(3)] for mode in ("wave_trend", "wave")]
        ids, columns, y, folds, _ = baseline[0][0]
        for variant in ("wave_frozen", "wave_pft", "fusion_frozen", "fusion_pft", "late", "random"):
            source = [paths(args.root, protocol, variant, s) for s in range(3)]
            absent = sum(not f.is_file() for run in source for f in run)
            if absent:
                missing.append(f"- {protocol} / {variant}: {absent} missing prediction files.")
                continue
            candidate = [load_pooled(run) for run in source]
            for model in [*candidate, *baseline[0], *baseline[1]]:
                assert all(np.array_equal(a, b) for a, b in zip((ids, columns, y, folds), model))
            against = [summary(y, [r[4] for r in base], [r[4] for r in candidate], folds)
                       for base in baseline]
            (args.out / f"{protocol}_{variant}_comparisons.json").write_text(
                json.dumps({"labels": columns.tolist(), "vs_wave_trend": against[0],
                            "vs_wave": against[1]}, indent=2) + "\n")
            main = against[0]
            row = [variant, *[ci(main["point"][1][j], main["ci"][1][j]) for j in range(2)],
                   *[f'{main["fold_mean"][1][j]:.4f} ± {main["fold_sd"][1][j]:.4f}' for j in range(2)],
                   *[ci(comp["point"][2][j], comp["ci"][2][j]) for comp in against for j in range(2)]]
            sections.append("| " + " | ".join(row) + " |")
            groups.extend((protocol, variant, label, g) for label, g in zip(columns, main["groups"]))
        sections.append("")
    sections.extend(["### Per-group results", "", "| Protocol | Model | Group | Positives | AP | AUROC |",
                     "|---|---|---|---:|---:|---:|"])
    for protocol, variant, label, g in groups:
        name = label[6:].replace("_", " ")
        ap, auc = g["scores"][1]
        sections.append(f"| {protocol} | {variant} | {name} | {g['positive']} | {ap:.4f} | {auc:.4f} |")
    if missing:
        sections.extend(["", "### Missing outputs", "", *missing])
    with args.report.open("a") as report:
        report.write("\n\n" + "\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
