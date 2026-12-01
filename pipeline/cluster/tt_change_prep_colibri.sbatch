#!/bin/bash
# Build the whole-sky training table from the tt_change.py outputs (realdata/tt_change_prep.py, stride 1).
#     TTC_SRC=data/tt_change25 TTC_EPH_SHIFT=2 sbatch pipeline/cluster/tt_change_prep_colibri.sbatch tt_change_all25
#SBATCH --job-name=zodi-prep
#SBATCH --account=18-interstellar
#SBATCH --partition=backfill
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source /fs1/project/18-interstellar/software/env.sh
export TTD_MEM=${TTD_MEM:-40GB}
echo "host $(hostname), $(date)"
$TALLTABLE_PYTHON -u realdata/tt_change_prep.py 1 "$1"
echo "done $(date)"
