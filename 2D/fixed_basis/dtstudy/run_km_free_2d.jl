#!/usr/bin/env julia
# Score-free Kramers–Moyal calibration of the 2D system at the sampling intervals Δt = 0.01 q: the drift and the
# diffusion tensor are fitted directly from the first two conditional moments of the increments, each on its own
# polynomial library, monomials x^a y^b with a + b <= 3 for each drift component and each diffusion entry (50 fields,
# containing the exact cubic drift and quadratic diffusion). No score is used. Variants: conventional (second moment
# of the increments) and drift-centered (second moment of Δx - F̂ Δt). The models dx = F dt + sqrt(2D) dW are integrated
# with the protocol and statistics of run_dt2d_forward.jl (1024 runs of 100 time units, dt = 0.005, Euler–Maruyama,
# common initial states and noise); where D has an eigenvalue below 1e-6 its diagonal is shifted to that bound.
#   julia --project=2D/fixed_basis -t 8 2D/fixed_basis/dtstudy/run_km_free_2d.jl output/dtstudy/dt2d_kmfree.bson
include(joinpath(@__DIR__, "dt2d_fit.jl"))
include(joinpath(@__DIR__, "..", "src", "forward_metrics.jl"))
outpath = ARGS[1]
const QS = (1, 2, 5, 10, 20, 50)
const MAXS = 2_000_000
const EXPS = [(a, n - a) for n in 0:3 for a in n:-1:0]           # 10 monomials of degree <= 3
mono(X) = hcat([X[:, 1] .^ a .* X[:, 2] .^ b for (a, b) in EXPS]...)
E0 = setup("iscore"); T = truth(E0)
println("library: ", 2 * length(EXPS), " drift fields and ", 3 * length(EXPS), " diffusion fields"); flush(stdout)

"""Drift and diffusion entries of the model with coefficients (a1, a2) and (b11, b22, b12) on the samples X."""
model(c, X) = (V = mono(X); (f1=V * c.a1, f2=V * c.a2, d11=V * c.b11, d22=V * c.b22, d12=V * c.b12))
function kerrors(c)
    f = model(c, E0.Ssub)
    nD = sqrt(mean((T.d11 .- mean(T.d11)) .^ 2 .+ 2 .* (T.d12 .- mean(T.d12)) .^ 2 .+ (T.d22 .- mean(T.d22)) .^ 2))
    eD = sqrt(mean((f.d11 .- T.d11) .^ 2 .+ 2 .* (f.d12 .- T.d12) .^ 2 .+ (f.d22 .- T.d22) .^ 2)) / nD
    nF = sqrt(mean(sum(abs2, T.F .- mean(T.F; dims=1); dims=2)))
    eF = sqrt(mean((f.f1 .- T.F[:, 1]) .^ 2 .+ (f.f2 .- T.F[:, 2]) .^ 2)) / nF
    fp = model(c, E0.XPSD)
    mineig = minimum(0.5 .* (fp.d11 .+ fp.d22) .- sqrt.(0.25 .* (fp.d11 .- fp.d22) .^ 2 .+ fp.d12 .^ 2))
    return (eD=eD, eF=eF, mineig=mineig)
end

# forward protocol and statistics of run_dt2d_forward.jl
_, states, meta = load_states(joinpath(O, "data", "sim_alpha3.h5"))
start = burnin_start_index(size(states, 1), 0.1); dt = 0.01
Xall = reshape(permutedims(states[start:end, :, :], (1, 3, 2)), :, 2)
lo = vec(minimum(Xall; dims=1)); hi = vec(maximum(Xall; dims=1)); pad = 0.1 .* (hi .- lo)
box = ((lo[1] - pad[1], hi[1] + pad[1]), (lo[2] - pad[2], hi[2] + pad[2]))
Z0 = Xall[rand(MersenneTwister(11), 1:size(Xall, 1), 1024), :]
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
sd = stats(states, start)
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
Hd = hist2(sd.X)

"""Euler–Maruyama integration of dx = F dt + sqrt(2D) dW, with the clamping and noise of FB.integrate_model."""
function integrate_fd(c, Z0; dt=0.005, nsteps=22000, burn=2000, save_every=2, diff_floor=1e-6, seed=2026)
    rng = MersenneTwister(seed); Z = copy(Z0); n = size(Z, 1)
    out = Array{Float64}(undef, (nsteps - burn) ÷ save_every, 2, n); si = 0; nfloor = 0
    E = similar(Z)
    for step in 1:nsteps
        @inbounds for i in 1:n
            E[i, 1] = clamp(Z[i, 1], box[1][1], box[1][2]); E[i, 2] = clamp(Z[i, 2], box[2][1], box[2][2])
        end
        f = model(c, E); ξ = randn(rng, n, 2); sq = sqrt(2dt)
        @inbounds for i in 1:n
            d11, d12, d22 = f.d11[i], f.d12[i], f.d22[i]
            λ = 0.5 * (d11 + d22) - sqrt(0.25 * (d11 - d22)^2 + d12^2)
            if λ < diff_floor
                d11 += diff_floor - λ; d22 += diff_floor - λ; nfloor += 1
            end
            l11 = sqrt(d11); l21 = d12 / l11; l22 = sqrt(max(d22 - l21^2, 0.0))
            Z[i, 1] += f.f1[i] * dt + sq * l11 * ξ[i, 1]
            Z[i, 2] += f.f2[i] * dt + sq * (l21 * ξ[i, 1] + l22 * ξ[i, 2])
        end
        if step > burn && (step - burn) % save_every == 0
            si += 1; out[si, :, :] .= permutedims(Z)
        end
    end
    return out, (floor_fraction=nfloor / (n * nsteps),)
end

rows = Any[]; jobs = Any[]
for q in QS
    Sq = states[1:q:end, :, :]; dtq = 0.01q; s0 = burnin_start_index(size(Sq, 1), 0.1)
    nt, _, ntraj = size(Sq)
    idx = [(t, k) for k in 1:ntraj for t in s0:(nt - 1)]
    sel = length(idx) <= MAXS ? idx : idx[randperm(MersenneTwister(100 + q), length(idx))[1:MAXS]]
    X0 = zeros(length(sel), 2); dX = similar(X0)
    for (i, (t, k)) in enumerate(sel), d in 1:2
        X0[i, d] = Sq[t, d, k]; dX[i, d] = Sq[t + 1, d, k] - Sq[t, d, k]
    end
    V = mono(X0); G = V' * V
    ls(y) = G \ (V' * y)
    a1 = ls(dX[:, 1] ./ dtq); a2 = ls(dX[:, 2] ./ dtq)
    for v in ("raw", "centered")
        R = v == "raw" ? dX : hcat(dX[:, 1] .- (V * a1) .* dtq, dX[:, 2] .- (V * a2) .* dtq)
        c = (a1=a1, a2=a2, b11=ls(R[:, 1] .^ 2 ./ (2dtq)), b22=ls(R[:, 2] .^ 2 ./ (2dtq)), b12=ls(R[:, 1] .* R[:, 2] ./ (2dtq)))
        e = kerrors(c)
        push!(rows, (key="kmlib/$v/q$q", q=q, dt=dtq, c=c, eD=e.eD, eF=e.eF, er=NaN, mineig=e.mineig))
        push!(jobs, ("kmlib/$v/q$q", c))
        @printf("KM free %-9s q=%2d dt=%.2f | eD %.4f eF %.4f mineig %+.4f\n", v, q, dtq, e.eD, e.eF, e.mineig); flush(stdout)
    end
end
BSON.bson(outpath, Dict(:rows => rows, :library => "monomials of degree <= 3 for drift and diffusion, 50 fields"))
res = Vector{Any}(undef, length(jobs))
Threads.@threads for j in eachindex(jobs)
    key, c = jobs[j]
    S, diag = integrate_fd(c, Z0)
    ok = all(isfinite, S) && maximum(abs, S) < 1e3
    if ok
        s = stats(S, 1)
        res[j] = (key=key, err=gerr(s.C, sd.C), C=s.C, L1=sum(abs.(hist2(s.X) .- Hd)), cur=s.cur, se=s.se, diag=diag)
    else
        res[j] = (key=key, err=fill(Inf, length(GROUPS)), C=fill(NaN, length(LAGS), 15, 6), L1=Inf, cur=nothing, se=nothing, diag=diag)
    end
    @printf("%-24s | correlation RMSE %s | L1 %.4f | floor fraction %.1e\n", key,
            join([@sprintf("%6.4f", e) for e in res[j].err], " "), res[j].L1, diag.floor_fraction); flush(stdout)
end
BSON.bson(replace(outpath, ".bson" => "_forward.bson"), Dict(:runs => Dict(r.key => r for r in res)))
println("saved ", outpath)
