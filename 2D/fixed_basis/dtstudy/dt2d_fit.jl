# Fixed-basis calibration of the selected (P_D, P_R) = (2, 2) basis of the 2D example on subsampled data, for the
# sampling-interval comparison with Kramers–Moyal: derivative or integrated identity, either score, fitted lags
# on a window of physical lags, mean mobility from the zero-lag slope (:slope) or fitted with the other
# coefficients (:free). Field, drift and coefficient errors on the common post-burn-in evaluation sample.
include(joinpath(@__DIR__, "..", "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, Statistics, Printf, LinearAlgebra, Random
const FB = FixedBasis2D
BLAS.set_num_threads(1)   # threaded score evaluation: BLAS calls from several Julia threads must be single-threaded
const O = joinpath(@__DIR__, "..", "output")
const SCORES = Dict("iscore" => ("gridsums_iscore.bson", "results_iscore.bson"))
"""Stationary local energy network of the system (scores/train_stationary.py, full record). The score is a property
of the stationary density, not of the sampling interval, so the same network is used at every q."""
iscore_q(q) = FB.load_energy_score(joinpath(@__DIR__, "..", "..", "..", "scores", "output", "models", "v2_2d_q1_w64_d3.h5"))

function setup(scorekey)
    blob = BSON.load(joinpath(O, "grid", SCORES[scorekey][1]))
    ref = BSON.load(joinpath(O, "grid", "gridsums.bson"))          # assessment reference: implicit-score r_ref
    st = blob[:st]; means = blob[:means]; dirs = FB.BasisDir[blob[:dirs]...]; phis = FB.PhiSpec[blob[:phis]...]
    psis = FB.PsiSpec[blob[:psis]...]; psi_center = blob[:psi_center]; cfg = blob[:config]
    get(ENV, "PHI_CUBIC", "0") == "1" && (phis = vcat(phis, FB.PHI_CUBIC))   # cubic initial observables
    base = normpath(joinpath(O, "..", "configs")); rp(p) = normpath(joinpath(base, p))
    score = FB.load_score(cfg["score"], rp)
    _, states, meta = load_states(rp(cfg["data"]["input_hdf5"]))
    xg, yg, rgrid = ref[:refgrid]; F = FB.RefField(meta, xg, yg, rgrid)
    Xall = reshape(permutedims(states[blob[:start]:end, :, :], (1, 3, 2)), :, 2)
    Ssub = Xall[rand(MersenneTwister(7), 1:size(Xall, 1), 400_000), :]
    XPSD = FB.support_points(Xall, blob[:xr], blob[:yr]; nx=80, ny=80)[1]
    return (st=st, means=means, dirs=dirs, phis=phis, psis=psis, psi_center=psi_center, score=score, states=states,
            meta=meta, F=F, Ssub=Ssub, XPSD=XPSD, ks=FB.candidate_ks(dirs, 2, 2))
end

"""Exact fields on the evaluation sample."""
function truth(E)
    d11, d12, d22 = FB.dref_entries(E.Ssub, E.meta); rref = FB.ref_r(E.F, E.Ssub)
    ω = E.meta.omega
    Ft = hcat([collect(FB.affine_langevin_drift(E.Ssub[i, 1], E.Ssub[i, 2], ω)) for i in axes(E.Ssub, 1)]...)'
    return (d11=d11, d12=d12, d22=d22, r=rref, F=Matrix(Ft))
end
mono2(X) = hcat(ones(size(X, 1)), X[:, 1], X[:, 2], X[:, 1] .^ 2, X[:, 1] .* X[:, 2], X[:, 2] .^ 2)
"""Monomial coefficients (degree ≤ 2) of the three diffusion entries, by exact least squares on the sample."""
dcoef(X, d11, d12, d22) = (V = mono2(X); vcat(V \ d11, V \ d12, V \ d22))

function errors(E, T, f, S)
    nD = sqrt(mean((T.d11 .- mean(T.d11)) .^ 2 .+ 2 .* (T.d12 .- mean(T.d12)) .^ 2 .+ (T.d22 .- mean(T.d22)) .^ 2))
    eD = sqrt(mean((f.d11 .- T.d11) .^ 2 .+ 2 .* (f.d12 .- T.d12) .^ 2 .+ (f.d22 .- T.d22) .^ 2)) / nD
    er = sqrt(mean((f.r .- T.r) .^ 2)) / std(T.r)
    b1 = f.d11 .* S[:, 1] .+ (f.d12 .- f.r) .* S[:, 2] .+ f.div1
    b2 = (f.d12 .+ f.r) .* S[:, 1] .+ f.d22 .* S[:, 2] .+ f.div2
    nF = sqrt(mean(sum(abs2, T.F .- mean(T.F; dims=1); dims=2)))
    eF = sqrt(mean((b1 .- T.F[:, 1]) .^ 2 .+ (b2 .- T.F[:, 2]) .^ 2)) / nF
    ct = dcoef(E.Ssub, T.d11, T.d12, T.d22); cm = dcoef(E.Ssub, f.d11, f.d12, f.d22)
    return (eD=eD, er=er, eF=eF, ecD=norm(cm .- ct) / norm(ct), cD=cm, cDtrue=ct)
end

fitlags(dt, tmax; step=0.05) = (h = max(dt, step); sort(unique(filter(l -> l >= 1, round.(Int, collect(h:h:(tmax + 1e-9)) ./ dt)))))

"""Grid sums of the subsampled data for one form; the B lags are the fitted lags (derivative) or their quadrature lags."""
function sums(E, q, form, lags_B)
    Sq = E.states[1:q:end, :, :]; dt = 0.01q; start = burnin_start_index(size(Sq, 1), 0.1)
    lags_C = collect(0:(maximum(lags_B) + 6))
    lags_acc = form == :integrated ? FB.integrated_lags(lags_B) : lags_B
    G = FB.accumulate_grid_sums(Sq, start, E.score, E.st, E.means, E.dirs, E.phis, E.psis, E.psi_center, E.F, lags_C, lags_acc; verbose=false)
    return G, dt
end

"""Fit the (2,2) basis on the equations of the fitted lags `lb` ⊆ lags of G; Φ from the slope or free."""
function calibrate(E, G, dt, form, lb; phi=:slope, bw=1.0, rows=:all, psd=true)
    ntraj = length(G.N0); allidx = collect(1:ntraj); K = length(E.dirs); ks = E.ks; ns = collect(1:length(E.phis))
    P0 = FB.grid_primitives(G, allidx, dt; bw=bw, form=form, targets=lb)
    PJ = Vector{Any}(undef, ntraj)
    Threads.@threads for i in 1:ntraj
        PJ[i] = FB.grid_primitives(G, setdiff(allidx, i), dt; bw=bw, form=form, targets=lb)
    end
    li = form == :integrated ? collect(eachindex(lb)) : [findfirst(==(ℓ), G.lags_B) for ℓ in lb]
    if form == :derivative
        # cdot_at returns rows at `targets` only: re-index the primitives to the fitted lags
        sub(P) = (BRm=P.BRm[li, :, :, :], BQm=P.BQm[li, :, :, :], Φ=P.Φ, Cdot=P.Cdot, CQdot=P.CQdot)
        P0 = sub(P0); PJ = [sub(p) for p in PJ]; li = collect(eachindex(lb))
    end
    des(P) = FB.grid_design(P, K, ns, 1:9, true, li)
    B, y, _, kind, _ = des(P0)
    dJ = [des(p) for p in PJ]
    # Φ free: move the constant-matrix columns into the design (y without the Φ part)
    if phi == :free
        Bphi(P) = grid_design_phi(P, K, ns, 1:9, li)
        Bp, yp = Bphi(P0); B = hcat(B, Bp); y = yp
        dJ = [(hcat(d[1], Bphi(p)[1]), Bphi(p)[2]) for (d, p) in zip(dJ, PJ)]
    end
    yb = sum(d[2] for d in dJ) ./ ntraj
    vy = (ntraj - 1) / ntraj .* vec(sum(d -> (d[2] .- yb) .^ 2, dJ))
    w = similar(vy)
    for kd in (1, 2)
        sel = kind .== kd; w[sel] .= 1 ./ max.(vy[sel], 1e-2 * median(vy[sel]))
    end
    cols = phi == :free ? vcat(ks, (K + 1):(K + 4)) : ks
    if rows != :all          # keep only the target (kind 1) or conjugate-observable (kind 2) rows
        keep = kind .== (rows == :targets ? 1 : 2)
        B = B[keep, :]; y = y[keep]; w = w[keep]; dJ = [(d[1][keep, :], d[2][keep]) for d in dJ]
    end
    Bw = B[:, cols] .* sqrt.(w)
    c = (Bw' * Bw) \ (Bw' * (y .* sqrt.(w)))
    α = parse(Float64, get(ENV, "GLS_ALPHA", "-1"))
    if α >= 0          # generalized least squares: jackknife covariance of the equations, shrunk toward its diagonal
        Y = hcat([d[2] .- yb for d in dJ]...) .* sqrt((ntraj - 1) / ntraj)      # rows × replicates, Y Y' = jackknife cov
        dg = max.(vec(sum(Y .^ 2; dims=2)), 1e-2 * median(vec(sum(Y .^ 2; dims=2))))
        # Σ = (1 - α) Y Y' + α diag(dg) + (1 - α) * floor;  Woodbury with the low-rank part
        Dinv = 1 ./ (α .* dg .+ (1 - α) * 1e-2 * median(dg))
        U = sqrt(1 - α) .* Y
        Sinv(X) = Dinv .* X .- Dinv .* U * ((I + U' * (Dinv .* U)) \ (U' * (Dinv .* X)))
        Bc = B[:, cols]
        c = (Bc' * Sinv(Bc)) \ (Bc' * Sinv(y))
    end
    if phi == :slope && psd     # diffusion positivity on the support grid, as in the calibration of Sec. 3.2
        c, _ = FB.solve_wls(B[:, cols], y, w, E.dirs[ks], P0.Φ; Zpsd=E.XPSD, st=E.st, means=E.means, floor=1e-3)
    end
    χ2 = sum(w .* (y .- B[:, cols] * c) .^ 2) / (length(y) - length(cols))
    cJ = α >= 0 ? [begin Bc = d[1][:, cols]; (Bc' * Sinv(Bc)) \ (Bc' * Sinv(d[2])) end for d in dJ] :
         [begin Bj = d[1][:, cols] .* sqrt.(w); (Bj' * Bj) \ (Bj' * (d[2] .* sqrt.(w))) end for d in dJ]
    se = sqrt.((ntraj - 1) / ntraj .* sum(r -> (r .- sum(cJ) ./ ntraj) .^ 2, cJ))
    if phi == :free
        Φ = reshape(c[(end - 3):end], 2, 2); cc = c[1:(end - 4)]
    else
        Φ = P0.Φ; cc = c
    end
    return (c=cc, Φ=Φ, chi2=χ2, se=se, nlags=length(lb), neq=length(y), cJ=cJ)
end

"""Columns of the constant matrices e_i e_jᵀ, in the column-major order of Φ, and the uncorrected left-hand side."""
function grid_design_phi(P, K::Int, ns, ms, lagidx)
    ord = [(1, 1), (2, 1), (1, 2), (2, 2)]
    rows = length(lagidx) * length(ms) * length(ns) + length(lagidx) * K
    B = zeros(rows, 4); y = zeros(rows); r = 1
    for li in lagidx, m in ms, n in ns
        for (a, (i, j)) in enumerate(ord); B[r, a] = P.BRm[li, m, FB.lc_e(K, i, j), n]; end
        y[r] = P.Cdot[li, m, n]; r += 1
    end
    for li in lagidx, j in 1:K
        for n in ns
            for (a, (i, jj)) in enumerate(ord); B[r, a] += P.BQm[li, j, FB.lc_e(K, i, jj), n]; end
            y[r] += P.CQdot[li, j, n]
        end
        r += 1
    end
    return B, y
end
