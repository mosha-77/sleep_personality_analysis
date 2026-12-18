#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p HCP_PSQI_NEO_rCCA_v4/logs
source .venv/bin/activate 2>/dev/null || true

python -u HCP_PSQI_NEO_rCCA_v4/scripts/03_make_final_loading_figures.py \
  2>&1 | tee HCP_PSQI_NEO_rCCA_v4/logs/final_loading_figures.log
