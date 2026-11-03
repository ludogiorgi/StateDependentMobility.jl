#!/usr/bin/env julia
# Sampling level of the stationary-moment error of the sampling-interval comparison: the equal-time covariances
# C_mn(0) of the forward-run statistics (run_dt2d_forward.jl), computed on half of the data trajectories against all of
# them and scaled to the length of the forward runs, as the correlation floor of run_dt2d_forward.jl.
#   julia --project=2D/fixed_basis 2D/fixed_basis/dtstudy/dt2d_moment_floor.jl output/dtstudy/dt2d_moment_floor.bson
include(joinpath(@__DIR__, "..", "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, Statistics, Printf
const FB = FixedBasis2D
O = joinpath(@__DIR__, "..", "output"); outpath = ARGS[1]
_, states, meta = load_states(joinpath(O, "data", "sim_alpha3.h5"))
start = burnin_start_index(size(states, 1), 0.1); dt = 0.01
psis = FB.psi_library(4)
psifun(X) = hcat([FB.psi_values(p, X) for p in psis]..., X[:, 1] .^ 2 .+ X[:, 2] .^ 2)
phifun(X) = hcat(X[:, 1], X[:, 2], X[:, 1] .^ 2, X[:, 1] .* X[:, 2], X[:, 2] .^ 2, X[:, 1] .^ 2 .+ X[:, 2] .^ 2)
C0(S) = (cc = FB.correlation_curves(S, start, [0], psifun, phifun); cc.C[1, :, :] .- cc.psimean .* cc.phimean')
d = BSON.load(joinpath(O, "dtstudy", "dt2d_iscore_forward.bson"))[:data]
full = C0(states)
@printf("check against the stored data covariances: max difference %.2e\n", maximum(abs.(full .- d.C[1, :, :])))
half = sqrt(mean(((C0(states[:, :, 1:2:end]) .- full) ./ d.scale) .^ 2))
Tdata = size(states, 3) * (size(states, 1) - start) * dt; Tmodel = 1024 * 100.0
floorMom = half * sqrt(1 + Tdata / Tmodel)
@printf("stationary-moment error: half data %.4f, sampling level %.4f\n", half, floorMom)
BSON.bson(outpath, Dict(:half => half, :floorMom => floorMom))
