#!/usr/bin/env julia
# Convert a 2D neural mobility trained by scores/neural2d_torch.py (weights exported with its `export` stage) into the
# Flux model file read by run_dt2d_neural.jl (fit_dm.jl layout: Chain(Dense(2,w,tanh), Dense(w,w,tanh), Dense(w,4)),
# input (x - input_mean) / input_scale).
#   julia --project=2D/fixed_basis 2D/fixed_basis/dtstudy/to_flux_2d.jl weights.h5 mobility_model.bson
using HDF5, BSON, Flux
w = h5open(ARGS[1], "r") do f
    Dict(k => read(f[k]) for k in ("l1/weight", "l1/bias", "l2/weight", "l2/bias", "l3/weight", "l3/bias", "mu", "sigma"))
end
W(k) = Float32.(permutedims(w["$k/weight"]))          # numpy (out, in) arrives transposed
model = Chain(Dense(W("l1"), Float32.(w["l1/bias"]), tanh), Dense(W("l2"), Float32.(w["l2/bias"]), tanh),
              Dense(W("l3"), Float32.(w["l3/bias"])))
BSON.bson(ARGS[2], Dict(:host_model => model, :input_mean => Float32.(w["mu"]), :input_scale => Float32.(w["sigma"])))
println("saved ", ARGS[2], " (", size(W("l1")), ")")
