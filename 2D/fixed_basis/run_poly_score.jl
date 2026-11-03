#!/usr/bin/env julia
# Polynomial implicit-score-matching score; the degree is chosen by the ISM
# objective on held-out trajectories (odd/even trajectory split).
#   julia --project=2D/fixed_basis 2D/fixed_basis/run_poly_score.jl output/data/sim_alpha3.h5 output/models/score_poly.bson
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, Statistics, Printf, LinearAlgebra
_, states, _ = load_states(ARGS[1])
start = burnin_start_index(size(states, 1), 0.1)
flat(ks) = reshape(permutedims(states[start:end, :, ks], (1, 3, 2)), :, 2)
Xall = flat(1:size(states, 3)); Xa = flat(1:2:size(states, 3)); Xb = flat(2:2:size(states, 3))
mu = vec(mean(Xall; dims=1)); sd = vec(std(Xall; dims=1))
println(" deg  nfun   ISM(heldout, A->B)  ISM(heldout, B->A)   Stein_xx  Stein_yy  Stein_xy  mean s")
results = Dict{Int, Any}()
for P in 2:12
    exps = [(deg - b, b) for deg in 1:P for b in 0:deg]
    Aa, ba, na = FixedBasis2D.ism_sums(Xa, mu, sd, exps)
    Ab, bb, nb = FixedBasis2D.ism_sums(Xb, mu, sd, exps)
    psa = FixedBasis2D.fit_poly_score(Aa, ba, na, mu, sd, exps)
    psb = FixedBasis2D.fit_poly_score(Ab, bb, nb, mu, sd, exps)
    ps = FixedBasis2D.fit_poly_score(Aa .+ Ab, ba .+ bb, na + nb, mu, sd, exps)
    S = FixedBasis2D.eval_score(ps, Xall)
    st = transpose(Xall .- mu') * S ./ size(Xall, 1)
    @printf("%4d %5d   %+.6f          %+.6f          %+.4f  %+.4f  %+.4f  (%+.4f, %+.4f)\n", P, length(exps),
        FixedBasis2D.ism_objective(psa, Xb), FixedBasis2D.ism_objective(psb, Xa), st[1, 1], st[2, 2], st[1, 2],
        mean(S[:, 1]), mean(S[:, 2]))
    results[P] = ps
end
BSON.bson(ARGS[2], Dict(:scores => results, :mu => mu, :sd => sd))
println("saved ", ARGS[2])
