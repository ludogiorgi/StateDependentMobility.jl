#!/usr/bin/env julia
# Observed correlation curves, jackknife errors and finite-data floors for spin forward validation.
include(joinpath(@__DIR__, "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, HDF5, Statistics, Printf
const SB = SpinFixedBasis
include(joinpath(@__DIR__, "src", "spin_final_stats.jl"))
times, states, meta = SB.load_spin(ARGS[1]); outpath = ARGS[2]; mkpath(dirname(outpath))
nt, N, _, ntraj = size(states)
start = SB.burnin_start_index(nt, 0.1); dts = times[2] - times[1]
const NSIM = 288; const TSIM = 500.0; const TLAG = 400.0
L = round(Int, TLAG / dts); lagt = collect((0:L) .* dts)
D = grouped_curves(states, start, L)
half = metrics(SB.spin_curves(states[:, :, :, 1:2:end], start, L), D.curves, lagt)
Tdata = ntraj * (nt - start) * dts; Tmodel = NSIM * TSIM
floorv = Dict(k => half[k] * sqrt(1 + Tdata / Tmodel) for k in CURVE_KEYS)
dens = Dict{String, Any}("data" => densities(states, start; stride=20))
@printf("sampling floor: %s\n", join([@sprintf("%s %.4f", k, floorv[k]) for k in CURVE_KEYS], "  "))
BSON.bson(outpath, Dict(:runs => Dict{String, Any}(), :data => (curves=D.curves, se=D.se), :lagt => lagt, :floor => floorv,
    :half => half, :dens => dens, :protocol => (NSIM, TSIM), :source => ARGS[1]))
println("saved ", outpath)
