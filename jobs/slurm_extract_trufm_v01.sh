#!/usr/bin/env bash
#SBATCH --job-name=tru_extract_v01
#SBATCH --partition=gpu_h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%j_tru_extract_v01.out
#SBATCH --error=logs/slurm/%j_tru_extract_v01.err

set -euo pipefail
PROJECT_DIR=/home/gpu_worker7/working/TRU-FM
cd "$PROJECT_DIR"
echo "$(date '+%F %T') | JOB START | id=${SLURM_JOB_ID:-none} | host=$(hostname) | stage=extract"
bash jobs/sample_trufm_v01.sh extract-full
echo "$(date '+%F %T') | JOB COMPLETE | id=${SLURM_JOB_ID:-none} | stage=extract"
