#!/usr/bin/env julia
# Stein identities ⟨s·∇φ + Δφ⟩ = 0 of the network stationary score on the spin data, for the coordinates
# (⟨s_c m_d⟩ = −δ_cd), the squared length ϱ (⟨2 s·m⟩ = −6) and m_z² (⟨2 s_z m_z⟩ = −2), averaged over sites,
# with jackknife errors over trajectories.
#   julia --project=SoftSpinLLGChain/fixed_basis --threads auto SoftSpinLLGChain/fixed_basis/run_spin_stein_nn.jl \
#       output/data/spin_states.h5 output/nnscore/score
include(joinpath(@__DIR__, "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, HDF5, Statistics, Printf, BSON
const SB = SpinFixedBasis
times, states, meta = SB.load_spin(ARGS[1]); nt, N, _, ntraj = size(states)
start = SB.burnin_start_index(nt, 0.1)
score = Array{Float32}(undef, size(states))
for f in filter(endswith(".h5"), readdir(ARGS[2]; join=true))
    h5open(f, "r") do g; score[:, :, :, read(g["traj"])] .= read(g["score"]); end
end
per = zeros(ntraj, 5)     # ⟨s_x m_x⟩, ⟨s_y m_y⟩, ⟨s_z m_z⟩ (each −1), ⟨2 s·m⟩/6 (−1), ⟨2 s_z m_z⟩/2 (−1)
Threads.@threads for k in 1:ntraj
    a = zeros(5); n = 0
    @inbounds for t in start:nt, i in 1:N
        m = (states[t, i, 1, k], states[t, i, 2, k], states[t, i, 3, k]); s = (score[t, i, 1, k], score[t, i, 2, k], score[t, i, 3, k])
        a[1] += s[1] * m[1]; a[2] += s[2] * m[2]; a[3] += s[3] * m[3]
        a[4] += (s[1] * m[1] + s[2] * m[2] + s[3] * m[3]) / 3; a[5] += s[3] * m[3]; n += 1
    end
    per[k, :] .= a ./ n
end
μ = vec(mean(per; dims=1)); jk = [mean(per[setdiff(1:ntraj, k), :]; dims=1) for k in 1:ntraj]
se = vec(sqrt.((ntraj - 1) / ntraj .* sum(j -> (vec(j) .- μ) .^ 2, jk)))
for (nm, v, e) in zip(("s_x m_x", "s_y m_y", "s_z m_z", "rho: s.m/3", "m_z^2: s_z m_z"), μ, se)
    @printf("%-16s %.4f ± %.4f   (exact −1; deficit %.2f%%)\n", nm, v, e, 100 * (1 + v))
end
BSON.bson(joinpath(ARGS[2], "..", "stein.bson"), Dict(:labels => ["m_x", "m_y", "m_z", "rho"], :value => μ[1:4], :se => se[1:4]))
println("saved stein.bson")
