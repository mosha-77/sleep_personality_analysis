#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p HCP_PSQI_NEO_rCCA_v4/logs
source .venv/bin/activate 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u HCP_PSQI_NEO_rCCA_v4/scripts/run_three_modes.py \
  --n-perm 5000 \
  2>&1 | tee -a HCP_PSQI_NEO_rCCA_v4/logs/analysis.log
