#!/bin/sh
# Fine-data forward comparisons and the slow-observable correction at q=16.
# Usage: sh scores/run_spin_fine_forward.sh [basis|km|evaluate|all]
# Run after run_spin_fine.sh and the neural sampling-interval driver.
set -eu
case ${1:-all} in -h|--help) sed -n '2,4p' "$0"; exit 0;; esac
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT/scores"
PY=${PY:-python3}; J=${J:-julia}; THREADS=${THREADS:-8}; STAGE=${1:-all}
case $STAGE in basis|km|evaluate|all) ;; *) exit 2;; esac
S=$ROOT/SoftSpinLLGChain/fixed_basis; O=$S/output/fine; F=$O/fwd_new
DATA=${SPIN_DATA:-$S/output/data/spin_states_fine.h5}; export SPIN_DATA="$DATA" OUTSUB=fine
STAT=${STAT:-output/models/fine_spin_q16_r1_w128.h5}; N=${SAMPLING_DIR:-$ROOT/scores/output/sampling_spin}
export SPIN_FW_DATA=$O/spin_forward_data.bson
mkdir -p "$F"
if [ "$STAGE" = all ] || [ "$STAGE" = basis ]; then
  "$PY" "$S/dtstudy/invariant_sums.py" "$DATA" "$O/score" 16 30 "$O/invariant_q16.npz"
  OUTC=$O/invariant_q16.h5 "$PY" "$S/dtstudy/invariant_fit.py" "$O/invariant_q16.npz" "$DATA" 3.0 nopsd coll+rho
  EXT_COEFS=$O/invariant_q16.h5 "$J" --project="$S" -t "$THREADS" "$S/dtstudy/run_spin_dt_iscore.jl" \
    "$DATA" "$O/spin_dt_w3_sw.bson" "$O/spin_generic.bson" 3.0 integrated 30
  "$J" --project="$S" "$S/export_spin_coefs.jl" "$O/coefs_fb.h5" \
    "reported=$O/spin_generic.bson:reported" "reported_int=$O/spin_generic_int.bson:reported" \
    "q1=$O/spin_dt_w3.bson:q1/integrated" "q2=$O/spin_dt_w3.bson:q2/integrated" \
    "q4=$O/spin_dt_w3.bson:q4/integrated" "q8=$O/spin_dt_w3.bson:q8/integrated" "q16=$O/spin_dt_w3.bson:q16/integrated"
  for names in reported,reported_int,q1 q2,q4,q8 q16; do
    "$PY" forward_spin_torch.py "$STAT" "$O/coefs_fb.h5" "$F" --init "$O/init.h5" --names "$names" --scheme heun --seed 2026
  done
  "$J" --project="$S" "$S/export_spin_coefs.jl" "$O/coefs_true.h5" "true=$O/spin_generic.bson:true"
  "$PY" forward_spin_torch.py "$STAT" "$O/coefs_true.h5" "$F" --init "$O/init.h5" --scheme heun --seed 2026
  "$J" --project="$S" "$S/export_spin_coefs.jl" "$O/coefs_sw.h5" "q16sw=$O/spin_dt_w3_sw.bson:q16/integrated"
  "$PY" forward_spin_torch.py "$STAT" "$O/coefs_sw.h5" "$F" --init "$O/init.h5" --scheme heun --seed 2026
  "$J" --project="$S" "$S/export_spin_coefs.jl" "$O/coefs_extra.h5" \
    "phi=$O/spin_generic.bson:phi/0.04149/0.02962/-0.00904" "q | 4=$O/spin_generic.bson:path/q/4" \
    "targets | 3=$O/spin_generic.bson:path/targets/3" "q + targets | 4=$O/spin_generic.bson:path/q + targets/4"
  "$PY" forward_spin_torch.py "$STAT" "$O/coefs_extra.h5" "$F" --init "$O/init.h5" --scheme heun --seed 2026
fi
if [ "$STAGE" = all ] || [ "$STAGE" = km ]; then
  "$J" --project="$S" "$S/export_spin_grid.jl" "$O/grid.h5"
  "$PY" km_spin_free.py fit "$DATA" "$O/grid.h5" "$O/coefs_kmfree.h5"
  for v in raw centered; do
    "$PY" km_spin_free.py forward "$O/coefs_kmfree.h5" "$O/kmfree_fwd" --init "$O/init.h5" \
      --names "$v/q1,$v/q2,$v/q4,$v/q8,$v/q16" --scheme heun --seed 2026
  done
fi
if [ "$STAGE" = all ] || [ "$STAGE" = evaluate ]; then
  EV=$O/spin_forward_all_sw.bson
  "$J" --project="$S" -t "$THREADS" "$S/run_spin_nn_forward_eval.jl" "$EV" \
    "true/iscore=$F/true.h5" "reported/iscore=$F/reported.h5" "reported_int/iscore=$F/reported_int.h5" \
    "phi/iscore=$F/phi.h5" "q | 4/iscore=$F/q | 4.h5" "targets | 3/iscore=$F/targets | 3.h5" "q + targets | 4/iscore=$F/q + targets | 4.h5"
  for q in 1 2 4 8 16; do
    NAME=q$q; [ "$q" != 16 ] || NAME=q16sw
    "$J" --project="$S" -t "$THREADS" "$S/run_spin_nn_forward_eval.jl" "$EV" \
      "iscore/integrated/q$q=$F/$NAME.h5" "neural/q$q/iscore=$N/q$q/main/forward.h5"
  done
  set -- "$O/kmfree_eval.bson"
  for v in raw centered; do for q in 1 2 4 8 16; do set -- "$@" "kmfree/$v/q$q=$O/kmfree_fwd/kmfree_${v}_q$q.h5"; done; done
  "$J" --project="$S" -t "$THREADS" "$S/run_spin_nn_forward_eval.jl" "$@"
  "$J" --project="$S" "$S/dtstudy/kmfree_to_rows.jl" "$O/coefs_kmfree.h5" "$O/kmfree_eval.bson" "$O"
  SPIN_DENS_SYM=1 "$J" --project="$S" -t "$THREADS" "$S/dtstudy/spin_density_floor.jl" \
    "$DATA" "$O/spin_forward_data.bson" "$O/spin_density_floor.bson"
fi
