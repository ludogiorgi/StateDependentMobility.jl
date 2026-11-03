#!/bin/sh
# Assemble the main 2D fit bundle, evaluate its forward runs, export and render Sec. 3.2.
# Usage: NEURAL_MODEL=MODEL.bson sh paper_figures/render_2d.sh [EXPORT_DIR] [FIGURE_DIR]
# SKIP_FORWARD=1 reuses forward products; SKIP_EXPORT=1 reuses exported HDF5 arrays.
set -eu
case ${1:-} in -h|--help) sed -n '2,4p' "$0"; exit 0;; esac
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=${PY:-python3}; J=${J:-julia}; THREADS=${THREADS:-8}
B=$ROOT/2D/fixed_basis
E=${1:-$ROOT/paper_figures/output/export_final}; F=${2:-$ROOT/paper_figures/output/final}
SCORE_DIR=${SCORE_DIR:-$B/output/iscore_fig}
NEURAL_MODEL=${NEURAL_MODEL:-$ROOT/2D/output/neural_iscore/runs/run_001/data/mobility_model.bson}
export SCORE_DIR NEURAL_MODEL
mkdir -p "$SCORE_DIR" "$E" "$F"
if [ "${SKIP_EXPORT:-0}" != 1 ]; then
  cp "$B/output/grid/gridsums_iscore.bson" "$SCORE_DIR/gridsums.bson"
  cp "$B/output/grid/results_iscore.bson" "$SCORE_DIR/results.bson"
  GRID_QONLY=1 "$J" --project="$B" -t "$THREADS" "$B/run_grid_analyze.jl" "$SCORE_DIR/gridsums.bson" "$SCORE_DIR/results_qonly.bson" "$B/output/grid/gridsums.bson"
  "$J" --project="$B" -t "$THREADS" "$B/run_grid_summary.jl" "$SCORE_DIR"
  PLOT_GRID=$E/affine2d_mobility.h5; export PLOT_GRID
  [ -f "$PLOT_GRID" ] || "$J" --project="$ROOT" "$ROOT/paper_figures/export_2d_plot_grid.jl" "$E"
  if [ "${SKIP_FORWARD:-0}" != 1 ]; then
    "$J" --project="$B" -t "$THREADS" "$B/run_iscore_forward.jl"
    "$J" --project="$B" -t "$THREADS" "$B/run_neural_iscore_eval.jl" "$NEURAL_MODEL"
  fi
  "$J" --project="$B" "$B/make_iscore_fig_forward.jl"
  "$J" --project="$B" "$B/export_nn_calib_2d.jl" "$E"
  "$J" --project="$B" -t "$THREADS" "$B/run_nn_perlag_tq.jl" "$E/calib_2d.h5"
  "$J" --project="$B" -t "$THREADS" "$B/export_nn_final_2d.jl" "$E"
fi
"$PY" paper_figures/make_figures_fb.py "$E" "$F" calib_2d accuracy_2d forward_2d forward_all_2d
