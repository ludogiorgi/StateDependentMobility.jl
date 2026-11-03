#!/usr/bin/env julia
# Simulation errors of GPU forward runs with the network stationary score (scores/forward_spin_torch.py),
# against the data curves and sampling floors of output/final/spin_forward_final.bson (288 runs of 500 time units).
#   julia --project=SoftSpinLLGChain/fixed_basis --threads auto SoftSpinLLGChain/fixed_basis/run_spin_nn_forward_eval.jl \
#       <out.bson> name=file1.h5,file2.h5 [name=...]
include(joinpath(@__DIR__, "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, HDF5, Statistics, Printf
const SB = SpinFixedBasis
include(joinpath(@__DIR__, "src", "spin_final_stats.jl"))
O = joinpath(@__DIR__, "output")
FW = BSON.load(get(ENV, "SPIN_FW_DATA", joinpath(O, "fine", "spin_forward_data.bson"))); D = FW[:data]; lagt = FW[:lagt]; floorv = FW[:floor]
outpath = ARGS[1]
runs = isfile(outpath) ? BSON.load(outpath)[:runs] : Dict{String, Any}()
dens = isfile(outpath) ? BSON.load(outpath)[:dens] : Dict{String, Any}()
for spec in ARGS[2:end]
    nm, fl = split(spec, "="); paths = String.(split(fl, ","))
    div = any(p -> h5read(p, "/metadata/diverged") == 1, paths)
    if div
        runs[nm] = (curves=nothing, se=nothing, err=Dict(k => Inf for k in CURVE_KEYS), diverged=true)
        @printf("%-22s | diverged\n", nm); continue
    end
    S = cat([h5read(p, "/trajectories/states") for p in paths]...; dims=4)
    tt = h5read(paths[1], "/trajectories/time"); dtm = tt[2] - tt[1]
    Lm = round(Int, lagt[end] / dtm) + 2
    G = grouped_curves(S, 1, Lm); tm = collect((0:Lm) .* dtm)
    cg = Dict(k => on_grid(G.curves[k], tm, lagt) for k in CURVE_KEYS)
    sg = Dict(k => on_grid(G.se[k], tm, lagt) for k in CURVE_KEYS)
    runs[nm] = (curves=cg, se=sg, err=metrics(cg, D.curves, lagt), diverged=false, nruns=size(S, 4), T=tt[end] - tt[1])
    dens[nm] = densities(S, 1)
    @printf("%-22s (%d x %.0f) | %s\n", nm, size(S, 4), tt[end] - tt[1],
        join([@sprintf("%s RMSE %.4g", k, runs[nm].err[k]) for k in CURVE_KEYS], "  ")); flush(stdout)
    S = nothing; GC.gc()
end
BSON.bson(outpath, Dict(:runs => runs, :dens => dens, :lagt => lagt, :floor => floorv))
println("saved ", outpath)
