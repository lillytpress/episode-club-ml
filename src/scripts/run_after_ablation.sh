#!/bin/bash
# Second half of the pipeline: ablation merge -> model selection -> analyses -> Claude -> figures/notebook.
# Usage: bash src/scripts/run_after_ablation.sh   (waits for running ablation workers first)
# AI attribution: written with Claude Code (Claude Opus 5.5). See ATTRIBUTION.md.
set -uo pipefail   # keep going if one stage fails; check docs/results/log_*.txt
cd "$(dirname "$0")/.."   # -> src/
PY=${PY:-python}   # e.g. PY=../.venv/bin/python
R=../docs/results
# Only needed when tuning/ablation workers were launched in parallel by hand:
while pgrep -f "run_experiments.py --stage ablation" > /dev/null; do sleep 20; done
$PY run_experiments.py --stage ablation --only NONE > $R/log_ablation_merge.txt 2>&1
echo "[pipeline] $(date) ablation merged"
$PY run_experiments.py --stage select > $R/log_select.txt 2>&1
echo "[pipeline] $(date) select done"
$PY error_analysis.py > $R/log_error_analysis.txt 2>&1 &
$PY groups.py > $R/log_groups.txt 2>&1 &
$PY foldin.py > $R/log_foldin.txt 2>&1 &
$PY significance.py > $R/log_significance.txt 2>&1 &
$PY fairness_check.py > $R/log_fairness.txt 2>&1 &
wait
echo "[pipeline] $(date) analyses done"
$PY parity_fixture.py > $R/log_parity.txt 2>&1     # needs foldin.py's export (models/clubrec_shows.json)
$PY inspect_model.py > $R/log_inspect.txt 2>&1
$PY claude_recs.py --n-clubs 60 > $R/log_claude.txt 2>&1
echo "[pipeline] $(date) claude done"
$PY make_figures.py > /dev/null 2>&1
$PY report_tables.py > /dev/null 2>&1
cd ..
${PY:-python} notebooks/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/results_walkthrough.ipynb > /dev/null 2>&1
echo "[pipeline] $(date) all done"
