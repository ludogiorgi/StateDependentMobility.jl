#!/bin/sh
# Final score-free, drift-centered KM comparisons, with slow observables at spin q=16.
# Usage: sh paper_figures/render_sampling.sh [EXPORT_DIR] [FIGURE_DIR]
set -eu
case ${1:-} in -h|--help) sed -n '2,3p' "$0"; exit 0;; esac
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd); cd "$ROOT"
PY=${PY:-python3}; J=${J:-julia}
S=$ROOT/SoftSpinLLGChain/fixed_basis; O=$S/output/fine
E=${1:-$ROOT/paper_figures/output/export_final}; F=${2:-$ROOT/paper_figures/output/final}
mkdir -p "$E" "$F"
if [ "${SKIP_EXPORT:-0}" != 1 ]; then
  KM_LIB=kmfree NEURAL2D_BSON="$ROOT/2D/fixed_basis/output/dtstudy/dt2d_neural.bson" \
    "$J" --project=2D/fixed_basis 2D/fixed_basis/dtstudy/export_km_2d.jl "$E" iscore
  OUTSUB=fine KM_LIB=km_free KM_SUB=fine SKIP_IMPLICIT=1 SPIN_ALT_Q=16 SPIN_DENS_SYM=1 \
    SPIN_DT_FILE=$O/spin_dt_w3_sw.bson SPIN_FWD_EVAL=$O/spin_forward_all_sw.bson \
    SPIN_FW_DATA=$O/spin_forward_data.bson SPIN_REF_TRUE=true/iscore \
    SPIN_NEURAL_DIR="${SAMPLING_DIR:-$ROOT/scores/output/sampling_spin}" \
    "$J" --project="$S" "$S/dtstudy/export_km_spin.jl" "$E"
fi
KM_PLOT=centered SPIN_KM_PANELS=inplane SPIN_DENS_SYM=1 \
  "$PY" paper_figures/make_figures_fb.py "$E" "$F" km_2d km_spin
