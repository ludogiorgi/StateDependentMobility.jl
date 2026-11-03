#!/usr/bin/env julia
# Regenerate the reported 2D dataset (alpha3) bit-for-bit.
#   julia --project=2D/fixed_basis --threads auto 2D/fixed_basis/run_simulate.jl 2D/fixed_basis/configs/sim_alpha3.toml
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, TOML, SHA, Printf
cfgpath = abspath(ARGS[1])
raw = TOML.parsefile(cfgpath)
p = FixedBasis2D.SimConfig(raw)
out = normpath(joinpath(dirname(cfgpath), raw["output"]["hdf5_file"]))
t = @elapsed times, traj = FixedBasis2D.simulate_alpha3(p)
FixedBasis2D.save_simulation(out, p, times, traj)
@printf("simulated %d trajectories x %d saved states in %.1f s -> %s\n", size(traj, 3), size(traj, 1), t, out)
println("sha256(states bytes) = ", bytes2hex(sha256(reinterpret(UInt8, vec(traj)))))
