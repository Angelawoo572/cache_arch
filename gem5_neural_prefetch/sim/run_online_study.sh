#!/usr/bin/env bash
# Restore the same checkpoints for every policy. Cache keys include model bytes.
# Usage from the study directory on Sacramento: bash sim/run_online_study.sh 12 [--summary-only]
set -eo pipefail
cd "$(dirname "$0")/.."
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/neural/mpl"
mkdir -p "$MPLCONFIGDIR"
jobs=${1:-12}
extra=()
if [[ ${2:-} == --summary-only ]]; then
    extra+=(--summary-only)
fi
python analysis/path_export.py --all
python analysis/online_storage.py
python sim/online_runs.py --tag short --jobs "$jobs" "${extra[@]}"
seeds=$(python -c 'import json;print(*json.load(open("measurement/routing/selection.json"))["seeds"][1:])')
for seed in $seeds; do
    python sim/online_runs.py --tag short --jobs "$jobs" --replicate "$seed" "${extra[@]}"
done
python sim/online_probes.py --jobs "$jobs" "${extra[@]}"
python sim/online_results.py
