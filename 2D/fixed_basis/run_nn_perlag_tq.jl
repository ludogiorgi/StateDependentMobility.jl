#!/usr/bin/env julia
# Lag-resolved identifiability of the four libraries of Fig. 2(a-d): for each lag, the design of the
# equations of that lag alone, at (P_D, P_R) = (2,2). Targets only, or targets and responses, for both
# initial-time libraries. A single lag of the coordinate targets has 18 equations for 20 coefficients (Inf).
# Adds the curves to the calib_2d.h5 export of paper_figures.
#   julia --project=2D/fixed_basis --threads 18 2D/fixed_basis/run_nn_perlag_tq.jl paper_figures/output/export_fb/calib_2d.h5
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, HDF5, Statistics, Printf, LinearAlgebra
const FB = FixedBasis2D
GD = joinpath(@__DIR__, "output", "grid")
GD = get(ENV, "SCORE_DIR", joinpath(@__DIR__, "output", "iscore_fig"))
blob = BSON.load(joinpath(GD, "gridsums.bson")); R = BSON.load(joinpath(GD, "results.bson"))
G = blob[:G]; dt = blob[:save_dt]; K = G.K; ntraj = length(G.N0); allidx = collect(1:ntraj)
dirs = R[:dirs]; κ = R[:kappa]
P0 = FB.grid_primitives(G, allidx, dt)
PJ = Vector{Any}(undef, ntraj)
Threads.@threads for i in 1:ntraj
    PJ[i] = FB.grid_primitives(G, setdiff(allidx, i), dt)
end
NS = Dict(:coord => [1, 2], :quad => [1, 2, 3, 4, 5])
ks = FB.candidate_ks(dirs, 2, 2)
out = Dict{Symbol, Vector{Float64}}()
for φs in (:coord, :quad), resp in (false, true)
    η = zeros(length(G.lags_B))
    Threads.@threads for li in eachindex(G.lags_B)
        d0 = FB.grid_design(P0, K, NS[φs], 1:9, resp, [li])
        dJ = [FB.grid_design(p, K, NS[φs], 1:9, resp, [li]) for p in PJ]
        yb = sum(d[2] for d in dJ) ./ ntraj
        vy = (ntraj - 1) / ntraj .* vec(sum(d -> (d[2] .- yb) .^ 2, dJ))
        w = similar(vy)
        for kd in (1, 2)                       # floors per block, as in the calibration
            sel = d0[4] .== kd
            any(sel) && (w[sel] .= 1 ./ max.(vy[sel], 1e-2 * median(vy[sel])))
        end
        Bw = (d0[1][:, ks] .* κ[ks]') .* sqrt.(w)
        η[li] = FB.eta_rel(Bw, [(d[1][:, ks] .* κ[ks]') .* sqrt.(w) for d in dJ])
    end
    out[Symbol(φs, resp ? "_TQ" : "_T")] = η
    @printf("per-lag eta_B (2,2) %s %s: %s\n", φs, resp ? "targets+responses" : "targets",
        join([@sprintf("%.2f:%.2f", G.lags_B[i] * dt, η[i]) for i in eachindex(G.lags_B) if G.lags_B[i] in (1, 5, 10, 20, 30, 50, 75, 100, 150, 200)], " "))
end
h5open(ARGS[1], "r+") do h5
    for nm in ("coord_T", "coord_TQ", "quad_T", "quad_TQ")
        haskey(h5, "perlag/$nm") && delete_object(h5, "perlag/$nm")
        h5["perlag/$nm"] = out[Symbol(nm)]
    end
end
println("written to ", ARGS[1])
