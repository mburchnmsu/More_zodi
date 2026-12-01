#!/bin/bash
# In-band slope α for a new band (Dec 1: 2.45–2.55 μm), realdata/tt_alpha.py on every STRIDE-th partition.
#     sbatch pipeline/cluster/tt_alpha_colibri.sbatch 2.45 2.55 256 data/tt_alpha25.txt
#SBATCH --job-name=zodi-alpha
#SBATCH --account=18-interstellar
#SBATCH --partition=backfill
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source /fs1/project/18-interstellar/software/env.sh
export TTD_MEM=${TTD_MEM:-16GB}
echo "host $(hostname), $(date)"
$TALLTABLE_PYTHON -u realdata/tt_alpha.py "$1" "$2" "$3" "$4"
echo "done $(date)"
