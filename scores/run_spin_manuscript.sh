#!/bin/sh
# Main soft-spin neural calibration: 200000/50000 pairs, 150 epochs, 25-epoch checkpoints.
# Usage: sh scores/run_spin_manuscript.sh [prepare|train|select|evaluate|forward|all]
set -eu
case ${1:-all} in -h|--help) sed -n '2,3p' "$0"; exit 0;; esac
cd "$(dirname "$0")"
PY=${PY:-python3}
export MLX_ENABLE_TF32=0 FWD_SCHEME=heun
SPIN_DATA=${SPIN_DATA:-../SoftSpinLLGChain/fixed_basis/output/data/spin_states_fine.h5}
export SPIN_DATA
STAT=${STAT:-output/models/fine_spin_q16_r1_w128.h5}
COND=${COND:-output/models/condspin_fine_ft.h5}
O=${SPIN_MAIN_DIR:-output/spin_neural_fine/q1}
STAGE=${1:-all}
case $STAGE in prepare|train|select|evaluate|forward|all) ;; *) echo "Unknown stage: $STAGE" >&2; exit 2;; esac
mkdir -p "$O/main"
if [ "$STAGE" = all ] || [ "$STAGE" = prepare ]; then
  "$PY" spin_neural.py prepare "$O" --q 1 --stat "$STAT" --cond "$COND" --bw 3 --stride 2 \
    --pairs 200000 --pairs_val 50000 --tmin_fit 0.2555 --tmax_fit 0.876 --seed 1
fi
if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
  "$PY" spin_neural.py train "$O" --stat "$STAT" --width 256 --depth 4 --features neighbor_r2 \
    --epochs 150 --batches 64 --batch 16384 --lags_per_step 2 --lr 3e-4 --wd 1e-7 --cosine \
    --warmup 200 --lr_final 0.01 --eval_every 5 --save_every 25 --tag main --seed 1
fi
if [ "$STAGE" = all ] || [ "$STAGE" = select ]; then
  C="$O/main/best.npz"
  for e in 0025 0050 0075 0100 0125 0150; do C="$C,$O/main/epoch$e.npz"; done
  "$PY" spin_neural.py select "$O" "$C" "$O/main/select.json" --stat "$STAT" \
    --nrun 288 --T 60 --burn 20 --tz 20 --seed 1
fi
if [ "$STAGE" = all ] || [ "$STAGE" = evaluate ] || [ "$STAGE" = forward ]; then
  SEL=${SPIN_MAIN_CHECKPOINT:-$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$O/main/select.json")}
  if [ "$STAGE" != forward ]; then
    "$PY" spin_neural.py evaluate "$O" "$SEL" --stat "$STAT"
    ln -sf "$(basename "${SEL%.npz}_eval.h5")" "$O/main/selected_eval.h5"
    "$PY" spin_neural.py residuals "$O" "${SEL%.npz}_eval.h5" "$O/main/spin_residuals.h5"
  fi
  if [ "$STAGE" != evaluate ]; then
    "$PY" spin_neural.py forward "$O" "$SEL" "$O/main/forward.h5" --stat "$STAT" \
      --nrun 288 --T 500 --burn 50 --seed 1
  fi
fi
