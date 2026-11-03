#!/bin/sh
# Export and render the fine-data main spin figures and neural residuals.
# Usage: sh paper_figures/render_spin.sh [EXPORT_DIR] [FIGURE_DIR]
set -eu
case ${1:-} in -h|--help) sed -n '2,3p' "$0"; exit 0;; esac
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd); cd "$ROOT"
PY=${PY:-python3}; J=${J:-julia}; THREADS=${THREADS:-8}
S=$ROOT/SoftSpinLLGChain/fixed_basis; O=$S/output/fine
N=${SAMPLING_DIR:-$ROOT/scores/output/sampling_spin}/q1/main
E=${1:-$ROOT/paper_figures/output/export_final}; F=${2:-$ROOT/paper_figures/output/final}
mkdir -p "$E" "$F"
export SPIN_ND=fine SPIN_GEN_FILE=spin_generic.bson SPIN_NETWORK_RUN=neural/q1
export SPIN_FW_DATA=$O/spin_forward_data.bson SPIN_FWD_EVAL=$O/spin_forward_all_sw.bson
export NEURAL_EVAL=$N/selected_eval.h5 SPIN_PHI_BW=$O/phi_bandwidth.h5
if [ "${SKIP_EXPORT:-0}" != 1 ]; then
  "$PY" scores/spin_phi_bandwidth.py "${SPIN_DATA:-$S/output/data/spin_states_fine.h5}" "$SPIN_PHI_BW"
  "$J" --project="$S" -t "$THREADS" "$S/export_spin_iscore.jl" "$E"
  cp "$N/spin_residuals.h5" "$E/spin_residuals.h5"
fi
"$PY" paper_figures/make_figures_fb.py "$E" "$F" calib_spin_gen spin_accuracy_gen spin_forward2 spin_residuals_final
