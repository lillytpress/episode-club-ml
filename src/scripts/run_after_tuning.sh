#!/bin/bash
# First half of the pipeline after hyperparameter tuning: merge tuning runs, final model, ablations. Logs go to docs/results/log_<stage>.txt.
# Usage: bash src/scripts/run_after_tuning.sh   (waits for any running tuning workers first)
# AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
set -uo pipefail   # keep going if one stage fails; check docs/results/log_*.txt
cd "$(dirname "$0")/.."   # -> src/
PY=${PY:-python}   # e.g. PY=../.venv/bin/python
R=../docs/results

# Only needed when tuning/ablation workers were launched in parallel by hand:
while pgrep -f "run_experiments.py --stage tune" > /dev/null; do sleep 20; done
echo "[pipeline] $(date) tuning done"
$PY run_experiments.py --stage tune --only NONE > $R/log_tune_merge.txt 2>&1   # merge runs -> tuning.json

$PY run_experiments.py --stage final > $R/log_final.txt 2>&1
echo "[pipeline] $(date) final done"

# Ablations: 3 parallel workers, 2 variants each.
$PY run_experiments.py --stage ablation --threads 3 --only no_engagement_head_mse_only single_head_v1_bpr_on_ratings > $R/log_ablation_w1.txt 2>&1 &
$PY run_experiments.py --stage ablation --threads 3 --only no_mlp_branch no_biases > $R/log_ablation_w2.txt 2>&1 &
$PY run_experiments.py --stage ablation --threads 3 --only no_side_features no_l2_regularization > $R/log_ablation_w3.txt 2>&1 &
wait
$PY run_experiments.py --stage ablation --only NONE > $R/log_ablation_merge.txt 2>&1
echo "[pipeline] $(date) ablation done"
echo "[pipeline] next: bash src/scripts/run_after_ablation.sh"
