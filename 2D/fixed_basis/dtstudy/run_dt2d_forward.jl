#!/usr/bin/env julia
# Forward simulations of the fixed-basis models of the sampling-interval study (run_dt2d.jl), with the protocol and
# statistics of run_iscore_forward.jl: 1024 runs of 100 time units, dt = 0.005, common initial states and noise,
# each model with the stationary score of its calibration. Also integrates the reference mobility with each score.
#   julia --project=2D/fixed_basis -t 8 2D/fixed_basis/dtstudy/run_dt2d_forward.jl output/dtstudy/dt2d.bson output/dtstudy/dt2d_forward.bson
include(joinpath(@__DIR__, "..", "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, Statistics, Printf, LinearAlgebra, Random, Flux
const FB = FixedBasis2D
include(joinpath(@__DIR__, "..", "src", "forward_metrics.jl"))
BLAS.set_num_threads(1)
O = joinpath(@__DIR__, "..", "output"); GD = joinpath(O, "grid")
R = BSON.load(ARGS[1]); outpath = ARGS[2]
_, states, meta = load_states(joinpath(O, "data", "sim_alpha3.h5"))
start = burnin_start_index(size(states, 1), 0.1); dt = 0.01
blob = BSON.load(joinpath(GD, "gridsums.bson")); st = blob[:st]; means = blob[:means]; dirs = FB.BasisDir[blob[:dirs]...]
all(r -> r.score == "iscore", R[:rows]) || error("Expected shared energy-score fits.")
iscore_q(q) = FB.load_energy_score(joinpath(@__DIR__, "..", "..", "..", "scores", "output", "models", "v2_2d_q1_w64_d3.h5"))
scores = Dict("iscore" => iscore_q(1))
F5 = FB.RefField(meta, BSON.load(joinpath(GD, "gridsums_iscore.bson"))[:refgrid]...)
Xall = reshape(permutedims(states[start:end, :, :], (1, 3, 2)), :, 2)
lo = vec(minimum(Xall; dims=1)); hi = vec(maximum(Xall; dims=1)); pad = 0.1 .* (hi .- lo)
box = ((lo[1] - pad[1], hi[1] + pad[1]), (lo[2] - pad[2], hi[2] + pad[2]))
Z0 = Xall[rand(MersenneTwister(11), 1:size(Xall, 1), 1024), :]

# statistics, verbatim from run_iscore_forward.jl
psis = FB.psi_library(4)
psifun(X) = hcat([FB.psi_values(p, X) for p in psis]..., X[:, 1] .^ 2 .+ X[:, 2] .^ 2)
phifun(X) = hcat(X[:, 1], X[:, 2], X[:, 1] .^ 2, X[:, 1] .* X[:, 2], X[:, 2] .^ 2, X[:, 1] .^ 2 .+ X[:, 2] .^ 2)
const LAGS = collect(0:500)
const TMAX = findlast(l -> l * dt <= FORWARD_TMAX, LAGS)
const GROUPS = [("targets", [(m, n) for m in 1:9 for n in 1:2]),
                ("quadratic tests", [(m, n) for m in 1:5 for n in 3:5]),
                ("quartic psi", [(m, n) for m in 10:14 for n in 1:2]),
                ("r2 ACF", [(15, 6)])]
const CURVES = vcat([(1, 2), (2, 1), (3, 1), (5, 2), (14, 1), (10, 2), (12, 1), (11, 2), (13, 1), (15, 6), (1, 1), (2, 2)],
                    [(m, n) for m in 1:9 for n in 1:2])
function stats(S, s0)
    cc = FB.correlation_curves(S, s0, LAGS, psifun, phifun)
    Xs = reshape(permutedims(S[s0:end, :, :], (1, 3, 2)), :, 2)
    pv = vec(var(psifun(Xs); dims=1, corrected=false)); fv = vec(var(phifun(Xs); dims=1, corrected=false))
    C = cc.C .- reshape(cc.psimean, 1, :, 1) .* reshape(cc.phimean, 1, 1, :)
    scale = sqrt.(pv * fv')
    nrun = size(cc.Ctraj, 4)
    cur = zeros(length(LAGS), length(CURVES)); se = similar(cur)
    for (j, (m, n)) in enumerate(CURVES)
        A = cc.Ctraj[:, m, n, :] .- cc.psimean[m] * cc.phimean[n]
        cur[:, j] .= vec(mean(A; dims=2)); se[:, j] .= vec(std(A; dims=2)) ./ sqrt(nrun)
    end
    return (C=C, scale=scale, cur=cur, se=se, X=Xs)
end
gerr(Cm, Cd) = [mean([sqrt(mean(((Cm[1:TMAX, m, n] .- Cd[1:TMAX, m, n]) ./ sd.scale[m, n]) .^ 2)) for (m, n) in ch]) for (_, ch) in GROUPS]
edges = [range(lo[i] - pad[i], hi[i] + pad[i], length=61) for i in 1:2]
function hist2(X)
    H = zeros(60, 60)
    for i in axes(X, 1)
        a = searchsortedlast(edges[1], X[i, 1]); b = searchsortedlast(edges[2], X[i, 2])
        (1 <= a <= 60 && 1 <= b <= 60) && (H[a, b] += 1)
    end
    return H ./ size(X, 1)
end
sd = stats(states, start); Hd = hist2(sd.X)
half = gerr(stats(states[:, :, 1:2:end], start).C, sd.C)
halfL1 = sum(abs.(hist2(stats(states[:, :, 1:2:end], start).X) .- Hd))
Tdata = size(states, 3) * (size(states, 1) - start) * dt; Tmodel = 1024 * 100.0
floor_model = half .* sqrt(1 + Tdata / Tmodel); floorL1 = halfL1 * sqrt(1 + Tdata / Tmodel)
@printf("sampling floor: %s, density L1 %.3f\n", join([@sprintf("%.4f", f) for f in floor_model], " "), floorL1)

jobs = Any[("ref/iscore", FB.ReferenceMobility(F5), scores["iscore"])]
for r in R[:rows]
    push!(jobs, (r.key, FB.PolyMobility(r.Φ, dirs[r.ks], r.c, st, means), iscore_q(r.q)))
end
println(length(jobs), " forward runs"); flush(stdout)
res = Vector{Any}(undef, length(jobs))
Threads.@threads for j in eachindex(jobs)
    key, M, sc = jobs[j]
    S, diag = FB.integrate_model(M, sc, Z0; dt=0.005, nsteps=22000, burn=2000, save_every=2, box=box, seed=2026)
    s = stats(S, 1)
    res[j] = (key=key, err=gerr(s.C, sd.C), C=s.C, L1=sum(abs.(hist2(s.X) .- Hd)), cur=s.cur, se=s.se, diag=diag)
    @printf("%-28s | correlation RMSE %s | L1 %.3f | floor fraction %.1e\n", key,
        join([@sprintf("%6.3f", e) for e in res[j].err], " "), res[j].L1, diag.floor_fraction); flush(stdout)
end
BSON.bson(outpath, Dict(:runs => Dict(r.key => r for r in res), :floor => floor_model, :floorL1 => floorL1,
    :groups => first.(GROUPS), :tau => LAGS .* dt, :curves => CURVES,
    :data => (C=sd.C, scale=sd.scale, cur=sd.cur, se=sd.se)))
println("saved ", outpath)
