#!/bin/bash
# 2.5 μm band (Dec 1): full-sky report (scores, folds, Mollweide maps) and mean-difference maps with the units check.
#     sbatch --dependency=afterok:TRAIN pipeline/cluster/report_band25_colibri.sbatch
#SBATCH --job-name=zodi-rep25
#SBATCH --account=18-interstellar
#SBATCH --partition=backfill
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
export PATH="$HOME/.juliaup/bin:$PATH" GKSwstype=100
echo "host $(hostname), $(date)"
FS_TABLE=tt_change_all25 FS_TAG=e10_all25_v FS_OUT=12012026_fullsky_F25 julia --project=. -t $SLURM_CPUS_PER_TASK sweeps/report_fullsky.jl
FZ_TABLE=tt_change_all25 FZ_TAG=e10_all25_v FZ_OUT=12012026_F25_zodi julia --project=. -t $SLURM_CPUS_PER_TASK sweeps/report_fz_mean.jl
echo "done $(date)"
