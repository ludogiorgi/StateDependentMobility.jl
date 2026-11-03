#!/usr/bin/env julia
# Sampling level of the density errors of the soft-spin sampling-interval comparison, with the L1 distance of
# export_km_spin.jl. The data densities (fine_data_curves.jl) use every 20th frame and the model densities
# (run_spin_nn_forward_eval.jl) every 5th, so the two noise levels are estimated separately, each as the distance between
# the densities of half of the data trajectories and of all of them at that stride, the model one scaled to the length
# of the forward runs, and added in quadrature.
#   SPIN_DENS_SYM=1 julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/dtstudy/spin_density_floor.jl \
#       DATA.h5 FORWARD_DATA.bson OUT.bson
include(joinpath(@__DIR__, "..", "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, HDF5, Statistics, Printf
const SB = SpinFixedBasis
include(joinpath(@__DIR__, "..", "src", "spin_final_stats.jl"))
times, states, meta = SB.load_spin(ARGS[1]); FW = BSON.load(ARGS[2]); outpath = ARGS[3]
nt, N, _, ntraj = size(states)
start = SB.burnin_start_index(nt, 0.1); dts = times[2] - times[1]
dd = FW[:dens]["data"]; NSIM, TSIM = FW[:protocol]
const DKEYS = [:r, :z, :x, :bond, :zp]
const DENS_SYM = get(ENV, "SPIN_DENS_SYM", "0") == "1"
zsym(H) = DENS_SYM ? (H .+ reverse(H; dims=1)) ./ 2 : H
densL1(dm, dr, k) = k == :zp ? sum(abs.(zsym(dm[:zp]) .- zsym(dr[:zp]))) * step(D2_EDGES.z) * step(D2_EDGES.p) :
                               sum(abs.(dm[k] .- dr[k])) * step(DENS_EDGES[k])
half = Dict{Int, Any}()
for stride in (20, 5)
    full = densities(states, start; stride=stride)
    stride == 20 && @printf("check against the stored data densities: zp L1 %.2e\n", densL1(full, dd, :zp))
    hd = densities(states[:, :, :, 1:2:end], start; stride=stride)
    half[stride] = Dict(k => densL1(hd, full, k) for k in DKEYS)
end
Tdata = ntraj * (nt - start) * dts; Tmodel = NSIM * TSIM
floorDens = Dict(k => sqrt(half[20][k]^2 + half[5][k]^2 * Tdata / Tmodel) for k in DKEYS)
@printf("Tdata/Tmodel %.2f\n", Tdata / Tmodel)
for k in DKEYS
    @printf("%-4s half-data L1: stride 20 %.4f, stride 5 %.4f | sampling level %.4f\n", k, half[20][k], half[5][k], floorDens[k])
end
BSON.bson(outpath, Dict(:half => half, :floorDens => floorDens, :sym => DENS_SYM))
