#!/bin/bash
# 2.5 μm band with the stricter star mask (Dec 6, TTC_STARMASK=1): same reports as report_band25_colibri.sbatch.
#     sbatch --dependency=afterok:TRAIN pipeline/cluster/report_band25_colibri.sbatch
#SBATCH --job-name=zodi-rep25m
#SBATCH --account=18-interstellar
#SBATCH --partition=backfill
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
export PATH="$HOME/.juliaup/bin:$PATH" GKSwstype=100
echo "host $(hostname), $(date)"
FS_TABLE=tt_change_all25m FS_TAG=e10_all25m_v FS_OUT=12062026_fullsky_F25m julia --project=. -t $SLURM_CPUS_PER_TASK sweeps/report_fullsky.jl
FZ_TABLE=tt_change_all25m FZ_TAG=e10_all25m_v FZ_OUT=12062026_F25m_zodi julia --project=. -t $SLURM_CPUS_PER_TASK sweeps/report_fz_mean.jl
echo "done $(date)"
