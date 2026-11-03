#!/usr/bin/env julia
# Forward validation of the conditional-score neural mobility with the stationary energy score.
# Uses the common protocol and initial states of run_iscore_forward.jl.
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, HDF5, Statistics, Printf, LinearAlgebra, Random, Flux, KernelDensity
const FB = FixedBasis2D
include(joinpath(@__DIR__, "src", "forward_metrics.jl"))
BLAS.set_num_threads(1)

O = joinpath(@__DIR__, "output"); GD = joinpath(O, "grid")
R1 = BSON.load(joinpath(GD, "results_iscore.bson"))     # local-energy-network-score pipeline
st = R1[:st]; means = R1[:means]; dirs = R1[:dirs]; Φ = R1[:Phi]
_, states, meta = load_states(joinpath(O, "data", "sim_alpha3.h5"))
start = burnin_start_index(size(states, 1), 0.1); dt = 0.01
F4 = FB.RefField(meta, BSON.load(joinpath(GD, "gridsums_iscore.bson"))[:refgrid]...)
score4 = FB.load_energy_score(joinpath(@__DIR__, "..", "..", "scores", "output", "models", "v2_2d_q1_w64_d3.h5"))

Xall = reshape(permutedims(states[start:end, :, :], (1, 3, 2)), :, 2)
lo = vec(minimum(Xall; dims=1)); hi = vec(maximum(Xall; dims=1)); pad = 0.1 .* (hi .- lo)
box = ((lo[1] - pad[1], hi[1] + pad[1]), (lo[2] - pad[2], hi[2] + pad[2]))
Z0 = Xall[rand(MersenneTwister(11), 1:size(Xall, 1), 1024), :]

# ---------------------------------------------------------------------------------------------
# neural mobility of the conditional-score calibration, tabulated on a fine grid
# ---------------------------------------------------------------------------------------------
md = BSON.load(ARGS[1])
nnet = md[:host_model]; μin = Float64.(vec(md[:input_mean])); σin = Float64.(vec(md[:input_scale]))
softplus(z) = log1p(exp(-abs(z))) + max(z, 0)
"""D and r of the network (mobility_outputs_from_raw of fit_dm.jl, jitter 1e-5); M12 = D12 − r."""
function nn_fields(P::Matrix{Float64})
    raw = Float64.(nnet(Float32.(permutedims((P .- μin') ./ σin'))))
    l11 = softplus.(raw[1, :]); l21 = raw[2, :]; l22 = softplus.(raw[3, :]); a12 = raw[4, :]
    return (d11=l11 .^ 2 .+ 1e-5, d12=l11 .* l21, d22=l21 .^ 2 .+ l22 .^ 2 .+ 1e-5, r=.-a12)
end
function grid_mobility(f, xb, yb; n=601)
    xg = collect(range(xb...; length=n)); yg = collect(range(yb...; length=n))
    P = hcat(vec([x for x in xg, y in yg]), vec([y for x in xg, y in yg]))
    v = f(P); rs(a) = reshape(a, n, n)
    d11, d12, d22, r = rs(v.d11), rs(v.d12), rs(v.d22), rs(v.r)
    m12 = d12 .- r; m21 = d12 .+ r; hx = xg[2] - xg[1]; hy = yg[2] - yg[1]
    ∂x(A) = (B = similar(A); B[2:end-1, :] .= (A[3:end, :] .- A[1:end-2, :]) ./ (2hx);
             B[1, :] .= (A[2, :] .- A[1, :]) ./ hx; B[end, :] .= (A[end, :] .- A[end-1, :]) ./ hx; B)
    ∂y(A) = permutedims(∂x(permutedims(A)) .* (hx / hy))
    # (∇⋅M)_i = Σ_j ∂_j M_ij
    return FB.GridMobility(xg, yg, d11, d12, d22, r, ∂x(d11) .+ ∂y(m12), ∂x(m21) .+ ∂y(d22))
end
Mnn = grid_mobility(nn_fields, box[1], box[2])

# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------
psis = FB.psi_library(4)
psifun(X) = hcat([FB.psi_values(p, X) for p in psis]..., X[:, 1] .^ 2 .+ X[:, 2] .^ 2)
phifun(X) = hcat(X[:, 1], X[:, 2], X[:, 1] .^ 2, X[:, 1] .* X[:, 2], X[:, 2] .^ 2, X[:, 1] .^ 2 .+ X[:, 2] .^ 2)
const LAGS = collect(0:500)
const TMAX = findlast(l -> l * dt <= FORWARD_TMAX, LAGS)
const GROUPS = [("targets", [(m, n) for m in 1:9 for n in 1:2]),
                ("quadratic tests", [(m, n) for m in 1:5 for n in 3:5]),
                ("quartic psi", [(m, n) for m in 10:14 for n in 1:2]),
                ("r2 ACF", [(15, 6)])]
# curves shown in the figure: (ψ index, φ index)
const CURVES = vcat([(1, 2), (2, 1), (3, 1), (5, 2), (14, 1), (10, 2), (12, 1), (11, 2), (13, 1), (15, 6), (1, 1), (2, 2)],
                    [(m, n) for m in 1:9 for n in 1:2])      # entries 13-30: the eighteen targets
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
kgx = collect(range(-1.2, 2.1; length=161)); kgy = collect(range(-1.2, 2.1; length=161))
function kde2(X)
    Xs = X[randperm(MersenneTwister(5), size(X, 1))[1:min(400_000, size(X, 1))], :]
    k = kde((Xs[:, 1], Xs[:, 2]); boundary=((kgx[1], kgx[end]), (kgy[1], kgy[end])), npoints=(161, 161))
    return Array(k.density)
end

sd = stats(states, start); Hd = hist2(sd.X)
half = gerr(stats(states[:, :, 1:2:end], start).C, sd.C)
halfL1 = sum(abs.(hist2(stats(states[:, :, 1:2:end], start).X) .- Hd))
Tdata = size(states, 3) * (size(states, 1) - start) * dt; Tmodel = 1024 * 100.0
floor_model = half .* sqrt(1 + Tdata / Tmodel); floorL1 = halfL1 * sqrt(1 + Tdata / Tmodel)
@printf("sampling floor: %s, density L1 %.3f\n", join([@sprintf("%.4f", f) for f in floor_model], " "), floorL1)

jobs = Any[("network/iscore", Mnn, score4)]
println(length(jobs), " forward runs")
res = Vector{Any}(undef, length(jobs))
Threads.@threads for j in eachindex(jobs)
    key, M, sc = jobs[j]
    S, diag = FB.integrate_model(M, sc, Z0; dt=0.005, nsteps=22000, burn=2000, save_every=2, box=box, seed=2026)
    s = stats(S, 1)
    res[j] = (key=key, err=gerr(s.C, sd.C), C=s.C, L1=sum(abs.(hist2(s.X) .- Hd)), cur=s.cur, se=s.se, diag=diag,
              kde=kde2(s.X))
    @printf("%-16s | correlation RMSE %s | L1 %.3f | floor fraction %.1e\n", key,
        join([@sprintf("%5.2f", e) for e in res[j].err], " "), res[j].L1, diag.floor_fraction)
end
runs = Dict{String, Any}(r.key => r for r in res)
fl = floor_model
@printf("network/iscore x floor: %s | L1 %.4f (floor %.4f)\n", join([@sprintf("%.2f", e / f) for (e, f) in zip(runs["network/iscore"].err, fl)], " "),
    runs["network/iscore"].L1, floorL1)
# Field errors on the manuscript grid and polynomial-score assessment reference.
Fimp = FB.RefField(meta, BSON.load(joinpath(GD, "gridsums.bson"))[:refgrid]...)
MH = get(ENV, "PLOT_GRID", joinpath(@__DIR__, "..", "..", "paper_figures", "output", "export_final", "affine2d_mobility.h5"))
xg = h5read(MH, "/x"); yg = h5read(MH, "/y")
P = hcat(vec([x for x in xg, y in yg]), vec([y for x in xg, y in yg]))
d11, d12, d22 = FB.dref_entries(P, meta); rr = FB.ref_r(Fimp, P)
wgrid = zeros(length(xg), length(yg))
for i in axes(Xall, 1)
    a = clamp(round(Int, (Xall[i, 1] - xg[1]) / (xg[2] - xg[1])) + 1, 1, length(xg))
    b = clamp(round(Int, (Xall[i, 2] - yg[1]) / (yg[2] - yg[1])) + 1, 1, length(yg))
    wgrid[a, b] += 1
end
wv = vec(wgrid ./ sum(wgrid)); wm(v) = sum(wv .* v)
f = nn_fields(P)
num = wm((f.d11 .- d11) .^ 2) + 2wm((f.d12 .- d12) .^ 2) + wm((f.d22 .- d22) .^ 2)
den = wm((d11 .- wm(d11)) .^ 2) + 2wm((d12 .- wm(d12)) .^ 2) + wm((d22 .- wm(d22)) .^ 2)
eD = sqrt(num / den); er = sqrt(wm((f.r .- rr) .^ 2) / wm((rr .- wm(rr)) .^ 2))
@printf("neural mobility field errors (manuscript grid, implicit-score M_ref): D %.3f  r %.3f\n", eD, er)
mkpath(joinpath(O, "iscore"))
BSON.bson(joinpath(O, "iscore", "neural_iscore_eval.bson"), Dict(:runs => runs, :floor => floor_model, :floorL1 => floorL1, :eD => eD, :er => er))
println("saved iscore/neural_iscore_eval.bson")
