#!/bin/sh
# Sampling-interval neural calibrations with shared stationary and conditional scores.
# Usage: sh scores/run_sampling_torch.sh 2d|spin [prepare|train|finish|all] [q ...]
set -eu
case ${1:-} in -h|--help|'') sed -n '2,3p' "$0"; exit 0;; esac
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT/scores"
PY=${PY:-python3}; J=${J:-julia}
SYSTEM=$1; STAGE=${2:-all}
case $STAGE in prepare|train|finish|all) ;; *) echo "Unknown stage: $STAGE" >&2; exit 2;; esac
shift; [ "$#" -eq 0 ] || shift
case $SYSTEM in
  2d)
    [ "$#" -gt 0 ] || set -- 1 2 5 10 20 50
    STAT=${STAT:-output/models/v2_2d_q1_w64_d3.h5}; COND=${COND:-output/models/cond2d_w128_d3.h5}
    BASE=${SAMPLING_DIR:-output/sampling_2d}
    TRUTH=${TRUTH:-$ROOT/2D/fixed_basis/output/dtstudy/truth2d.h5}
    mkdir -p "$BASE"
    for q in "$@"; do
      case $q in 1|2|5|10|20) FORM=integrated;; 50) FORM=derivative;; *) exit 2;; esac
      O=$BASE/q$q
      if [ "$STAGE" = all ] || [ "$STAGE" = prepare ]; then
        "$PY" neural2d_torch.py prepare "$O" --q "$q" --phi quad --form "$FORM" --stat "$STAT" --cond "$COND" \
          --pairs 131072 --pairs_val 65536 --bwt 0.03 --tmin_fit 0.025 --tmax_fit 1.48 --seed 1
      fi
      if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
        "$PY" neural2d_torch.py train "$O" --epochs 400 --width 128 --batches 16 --batch 32768 \
          --eq_batch 8 --lr 3e-4 --mean_w 0.1 --eval_every 10 --tag main --seed 1
      fi
      if [ "$STAGE" = all ] || [ "$STAGE" = finish ]; then
        "$PY" neural2d_torch.py evaluate "$O" "$O/main/best.pt" --truth "$TRUTH"
        "$PY" neural2d_torch.py export "$O" "$O/main/best.pt" "$O/weights.h5"
        "$J" --project="$ROOT/2D/fixed_basis" "$ROOT/2D/fixed_basis/dtstudy/to_flux_2d.jl" "$O/weights.h5" "$O/mobility_model.bson"
      fi
    done
    ;;
  spin)
    [ "$#" -gt 0 ] || set -- 1 2 4 8 16
    SPIN_DATA=${SPIN_DATA:-$ROOT/SoftSpinLLGChain/fixed_basis/output/data/spin_states_fine.h5}; export SPIN_DATA
    STAT=${STAT:-output/models/fine_spin_q16_r1_w128.h5}; COND=${COND:-output/models/condspin_fine_ft.h5}
    INIT=${INIT:-$ROOT/SoftSpinLLGChain/fixed_basis/output/fine/init.h5}
    BASE=${SAMPLING_DIR:-output/sampling_spin}
    for q in "$@"; do
      case $q in 1) BW=3; PAIRS=800000;; 2) BW=1.5; PAIRS=1600000;; 4) BW=1; PAIRS=2800000;;
        8) BW=1; PAIRS=1800000;; 16) BW=1; PAIRS=900000;; *) exit 2;; esac
      O=$BASE/q$q
      if [ "$STAGE" = all ] || [ "$STAGE" = prepare ]; then
        "$PY" spin_neural_torch.py prepare "$O" --q "$q" --bw "$BW" --pairs "$PAIRS" --pairs_val 200000 \
          --stat "$STAT" --cond "$COND" --stride 2 --tmin_fit 0.2555 --tmax_fit 0.876 --seed 1
      fi
      if [ "$q" != 1 ] && { [ "$STAGE" = all ] || [ "$STAGE" = train ]; }; then
        "$PY" spin_neural_torch.py train "$O" --epochs 150 --batches 64 --batch 16384 --lags_per_step 2 \
          --lr 3e-4 --cosine --eval_every 5 --save_every 25 --tag main --cache_cpu --seed 1
      fi
      if [ "$STAGE" = all ] || [ "$STAGE" = finish ]; then
        mkdir -p "$O/main"
        if [ "$q" = 1 ]; then
          SEL=${SPIN_MAIN_CHECKPOINT:-output/spin_neural_fine/q1/main/epoch0025.npz}
        else
          C="$O/main/best.npz"
          for e in 0050 0100 0150; do C="$C,$O/main/epoch$e.npz"; done
          "$PY" spin_neural_torch.py select "$O" "$C" "$O/main/select.json" --nrun 288 --T 60 --burn 20 --tz 20 \
            --stat "$STAT" --init "$INIT" --data "$SPIN_DATA" --scheme heun --seed 1
          SEL=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$O/main/select.json")
        fi
        # Keep the evaluation beside the study cache even when q=1 reuses the main MLX checkpoint.
        cp "$SEL" "$O/main/selected.npz"
        "$PY" spin_neural_torch.py evaluate "$O" "$O/main/selected.npz" --stat "$STAT"
        "$PY" spin_neural_torch.py residuals "$O" "$O/main/selected_eval.h5" "$O/main/spin_residuals.h5"
        "$PY" spin_neural_torch.py forward "$O" "$O/main/selected.npz" "$O/main/forward.h5" \
          --stat "$STAT" --init "$INIT" --T 500 --burn 50 --scheme heun --seed 1
      fi
    done
    ;;
  *) echo "Expected 2d or spin" >&2; exit 2;;
esac
