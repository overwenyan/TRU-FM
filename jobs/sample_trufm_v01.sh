#!/usr/bin/env bash
set -euo pipefail

MODE=${1:-manifest-smoke}
PROJECT_DIR=${PROJECT_DIR:-/home/gpu_worker7/working/TRU-FM}
CONFIG=${CONFIG:-configs/sampling_v01.yaml}

cd "$PROJECT_DIR"
mkdir -p logs
source /home/gpu_worker7/miniconda3/etc/profile.d/conda.sh
conda activate fm2
export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"

echo "$(date '+%F %T') | START | mode=$MODE | config=$CONFIG | host=$(hostname)"
case "$MODE" in
  manifest-smoke)
    python -u scripts/build_sampling_manifest.py --config "$CONFIG" --max-files 20
    ;;
  extract-smoke)
    python -u scripts/extract_sampled_segments.py --config "$CONFIG" --max-segments 100
    python -u scripts/audit_sampled_segments.py --config "$CONFIG"
    ;;
  manifest-full)
    python -u scripts/build_sampling_manifest.py --config "$CONFIG" --resume
    ;;
  extract-full)
    python -u scripts/extract_sampled_segments.py --config "$CONFIG" --resume
    python -u scripts/audit_sampled_segments.py --config "$CONFIG"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    echo "Modes: manifest-smoke, extract-smoke, manifest-full, extract-full" >&2
    exit 2
    ;;
esac
echo "$(date '+%F %T') | COMPLETE | mode=$MODE"
