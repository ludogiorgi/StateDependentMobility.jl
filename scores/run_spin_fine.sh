#!/bin/sh
# Fine-data spin calibration: shared stationary energy score, observed curves, Stein checks,
# lag sums, derivative/integrated field selection and sampling-interval fits.
set -e
case ${1:-} in -h|--help) sed -n '2,3p' "$0"; exit 0;; esac
PY=${PY:-python3}; J=${J:-julia}
cd "$(dirname "$0")"
mkdir -p output/models output/logs
S=../SoftSpinLLGChain/fixed_basis; O=$S/output/fine; M=output/models; MODEL=$M/fine_spin_q16_r1_w128.h5
DATA=${SPIN_DATA:-$S/output/data/spin_states_fine.h5}
if [ ! -f "$DATA" ]; then
  "$J" --project="$S" -t "${SIM_THREADS:-auto}" "$S/run_simulate_fine.jl" "$DATA" 2.5e-5
fi
SPIN_DATA=$(cd "$(dirname "$DATA")" && pwd)/$(basename "$DATA")
export SPIN_DATA OUTSUB=fine
mkdir -p "$O"
REF=${SPIN_REFERENCE:-$S/output/spin_reference.bson}
if [ ! -f "$REF" ]; then
  REFDATA=${SPIN_REF:-$S/output/data/spin_states.h5}
  if [ ! -f "$REFDATA" ]; then
    "$J" --project="$S" -t "${SIM_THREADS:-auto}" "$S/run_simulate_fine.jl" "$REFDATA" 2.5e-4
  fi
  "$J" --project="$S" "$S/export_spin_reference.jl" "$REF" "$REFDATA"
fi
export SPIN_REFERENCE=$REF
"$J" --project="$S" -t 4 "$S/fine_data_curves.jl" "$DATA" "$O/spin_forward_data.bson" > "$O/data_curves.log" 2>&1 &
PC=$!
[ -e "$MODEL" ] || "$PY" train_stationary.py spin "$MODEL" --q 16 --r 1 --width 128 --depth 3 --epochs 15 --batch 2048 --lr 2e-3 \
    --patience 4 --linear_init > output/logs/fine_train.log 2>&1
"$PY" export_spin_score.py "$MODEL" "$O/score" > output/logs/fine_export.log 2>&1
for q in 1 2 4 8 16; do [ -e "$O/score_q$q" ] || ln -s score "$O/score_q$q"; done
"$PY" write_spin_init.py "$O/init.h5" > /dev/null
echo score_done > "$O/score.done"
"$J" --project="$S" -t 2 "$S/run_spin_stein_nn.jl" "$DATA" "$O/score" > "$O/stein.log" 2>&1 &
PS=$!
"$J" --project="$S" -t 6 "$S/dtstudy/sums_nn_ext.jl" "$DATA" "$O/score" "$O/dtstudy/q1" 1 30 > "$O/sums_q1.log" 2>&1 &
P1=$!
"$J" --project="$S" -t 2 "$S/dtstudy/sums_nn_ext.jl" "$DATA" "$O/score" "$O/dtstudy/qall" 2,4,8,16 30 > "$O/sums_qall.log" 2>&1
wait $P1
for q in 2 4 8 16; do mkdir -p "$O/dtstudy/q$q"; ln -sf ../qall/spin_sums_nn_q${q}_L30.bson "$O/dtstudy/q$q/spin_sums_nn_q${q}_L30.bson"; done
"$J" --project="$S" -t 8 "$S/run_spin_generic.jl" "$O/dtstudy/q1/spin_sums_nn_q1_L30.bson" "$O/spin_generic.bson" 1 24 1.0 > "$O/spin_generic.log" 2>&1 &
PG=$!
"$J" --project="$S" -t 8 "$S/run_spin_generic.jl" "$O/dtstudy/q1/spin_sums_nn_q1_L30.bson" "$O/spin_generic_int.bson" 1 24 1.0 integrated > "$O/spin_generic_int.log" 2>&1
wait $PG
echo done > "$O/select.done"
"$J" --project="$S" -t 8 "$S/dtstudy/run_spin_dt_iscore.jl" "$DATA" "$O/spin_dt.bson" "$O/spin_generic.bson" 0.876 integrated 30 > "$O/spin_dt.log" 2>&1 &
PD=$!
"$J" --project="$S" -t 8 "$S/dtstudy/run_spin_dt_iscore.jl" "$DATA" "$O/spin_dt_w3.bson" "$O/spin_generic.bson" 3.0 integrated 30 > "$O/spin_dt_w3.log" 2>&1
wait $PD $PS $PC
echo done > "$O/stage1.done"
