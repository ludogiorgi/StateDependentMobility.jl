#!/bin/sh
# Usage: sh gls/run.sh prepare|fit|pilot|forward|figures|all
set -eu
case ${1:-} in
  prepare|fit|pilot|forward|figures|all) stage=$1 ;;
  *) sed -n '2p' "$0" >&2; exit 2 ;;
esac
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
src=$root/gls
PY=${PY:-python3}
J=${J:-julia}
export PYTHONPATH="$src:$root/scores:$root/paper_figures${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
out=${GLS_OUTPUT:-$src/output}
mkdir -p "$out"
cd "$out"
mkdir -p sums corr forward/results results plots
if [ "$stage" = prepare ] || [ "$stage" = all ]; then
    "$J" --project="$root/2D/fixed_basis" "$src/export.jl"
    "$J" --project="$root/2D/fixed_basis" "$src/references.jl"
    "$PY" "$src/spin_weights.py"
    "$PY" "$src/observations.py"
    "$PY" "$src/drift.py"
    "$PY" "$src/sums.py"
fi
if [ "$stage" = fit ] || [ "$stage" = all ]; then
    "$PY" "$src/fit.py"
    "$PY" "$src/check.py"
    "$PY" "$src/uncertainty.py"
    "$PY" "$src/inputs.py"
fi
if [ "$stage" = pilot ]; then
    "$PY" "$src/simulate.py" pilot
fi
if [ "$stage" = forward ] || [ "$stage" = all ]; then
    "$PY" "$src/simulate.py"
fi
if [ "$stage" = figures ] || [ "$stage" = all ]; then
    "$PY" "$src/metrics.py"
    "$PY" "$src/figures.py" plots
fi
