#!/bin/sh
# Score training for the two benchmark protocols, including the spin warm start.
# Usage: sh scores/train_manuscript_scores.sh 2d|spin
set -eu
case ${1:-} in -h|--help|'') sed -n '2,3p' "$0"; exit 0;; esac
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT/scores"
PY=${PY:-python3}; J=${J:-julia}
export MLX_ENABLE_TF32=0
M=output/models; mkdir -p "$M"
case $1 in
  2d)
    "$PY" train_stationary.py 2d "$M/v2_2d_q1_w64_d3.h5" --q 1 --width 64 --depth 3 \
      --epochs 10 --batch 4096 --lr 2e-3 --patience 3 --seed 1
    "$PY" train_conditional.py 2d "$M/v2_2d_q1_w64_d3.h5" "$M/cond2d_w128_d3.h5" --q 1 --r 0 \
      --width 128 --depth 3 --lag_min 1 --lag_max 150 --steps 30000 --batch 4096 --lr 2e-3 --seed 1
    ;;
  spin)
    S=$ROOT/SoftSpinLLGChain/fixed_basis
    OLD=${SPIN_REF:-$S/output/data/spin_states.h5}
    FINE=${SPIN_DATA:-$S/output/data/spin_states_fine.h5}
    if [ ! -f "$OLD" ]; then
      "$J" --project="$S" -t "${SIM_THREADS:-auto}" "$S/run_simulate_fine.jl" "$OLD" 2.5e-4
    fi
    if [ ! -f "$FINE" ]; then
      SPIN_REF="$OLD" "$J" --project="$S" -t "${SIM_THREADS:-auto}" "$S/run_simulate_fine.jl" "$FINE" 2.5e-5
    fi
    SPIN_DATA="$OLD" "$PY" train_stationary.py spin "$M/v3_spin_q16_r1_w128.h5" --q 16 --r 1 --width 128 \
      --depth 3 --epochs 15 --batch 2048 --lr 2e-3 --patience 4 --linear_init --seed 1
    SPIN_DATA="$OLD" "$PY" train_conditional.py spin "$M/v3_spin_q16_r1_w128.h5" "$M/condspin_v4_r2_l7.h5" \
      --q 1 --r 2 --width 128 --depth 3 --lag_min 7 --lag_max 24 --steps 30000 --batch 2048 --lr 2e-3 --seed 1
    SPIN_DATA="$FINE" "$PY" train_stationary.py spin "$M/fine_spin_q16_r1_w128.h5" --q 16 --r 1 --width 128 \
      --depth 3 --epochs 15 --batch 2048 --lr 2e-3 --patience 4 --linear_init --seed 1
    SPIN_DATA="$FINE" "$PY" train_conditional.py spin "$M/fine_spin_q16_r1_w128.h5" "$M/condspin_fine_ft.h5" \
      --q 1 --r 2 --width 128 --depth 3 --lag_min 7 --lag_max 24 --steps 8000 --batch 2048 --lr 5e-4 \
      --init "$M/condspin_v4_r2_l7.h5" --seed 1
    ;;
  *) echo "Expected 2d or spin" >&2; exit 2;;
esac
