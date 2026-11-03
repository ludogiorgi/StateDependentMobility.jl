#!/bin/sh
# Fit the fixed basis and score-free KM models, then assess all 2D sampling-study networks.
# Usage: sh scores/run_sampling_2d_eval.sh
# Run after the 2D grid fits, main forward bundle and run_sampling_torch.sh 2d.
set -eu
case ${1:-} in -h|--help) sed -n '2,4p' "$0"; exit 0;; esac
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd); cd "$ROOT"
J=${J:-julia}; THREADS=${THREADS:-8}; B=$ROOT/2D/fixed_basis; O=$B/output/dtstudy
N=${SAMPLING_DIR:-$ROOT/scores/output/sampling_2d}
mkdir -p "$O"
"$J" --project="$B" -t "$THREADS" "$B/dtstudy/run_dt2d.jl" "$O/dt2d_iscore.bson" 1.0 slope iscore integrated
"$J" --project="$B" -t "$THREADS" "$B/dtstudy/run_dt2d_forward.jl" "$O/dt2d_iscore.bson" "$O/dt2d_iscore_forward.bson"
"$J" --project="$B" -t "$THREADS" "$B/dtstudy/run_km_free_2d.jl" "$O/dt2d_kmfree.bson"
export KM_FORWARD_REFERENCE=$B/output/iscore/forward_iscore.bson
"$J" --project="$B" -t "$THREADS" "$B/km/run_km_2d.jl" prepare
"$J" --project="$B" -t "$THREADS" "$B/km/run_km_2d.jl" control
set -- "$O/dt2d_neural.bson"
for q in 1 2 5 10 20 50; do set -- "$@" "$q=$N/q$q/mobility_model.bson"; done
"$J" --project="$B" -t "$THREADS" "$B/dtstudy/run_dt2d_neural.jl" "$@"
"$J" --project="$B" "$B/dtstudy/dt2d_moment_floor.jl" "$O/dt2d_moment_floor.bson"
