#!/bin/bash
# Arm F sky maps (sweeps/report_fz_maps.jl) on a compute node: it reads the 4.4 GB whole-sky table.
#     sbatch pipeline/cluster/report_fz_maps_colibri.sbatch
#SBATCH --job-name=zodi-maps
#SBATCH --account=18-interstellar
#SBATCH --partition=backfill
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
export PATH="$HOME/.juliaup/bin:$PATH" GKSwstype=100
echo "host $(hostname), $(date)"
julia --project=. -t $SLURM_CPUS_PER_TASK sweeps/report_fz_maps.jl
echo "done $(date)"
