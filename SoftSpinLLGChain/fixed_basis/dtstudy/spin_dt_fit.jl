# Fixed-basis spin calibration from the lagged sums produced by sums_nn_ext.jl.
# Fits equations over a specified lag window and evaluates field and drift errors.
include(joinpath(@__DIR__, "..", "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, Statistics, Printf, LinearAlgebra
import JuMP, Clarabel
const SB = SpinFixedBasis

struct SpinSums
    S::Dict{Symbol, Any}; lib::Vector{Tuple{Symbol, Symbol}}; K::Int; N::Int; dt::Float64; lags::Vector{Int}; ntraj::Int
end
function SpinSums(path)
    S = BSON.load(path); lib = Tuple{Symbol, Symbol}[Tuple(f) for f in S[:lib]]
    return SpinSums(S, lib, length(lib), S[:N], S[:dt], S[:lags], length(S[:n]))
end
const TR = 3
function sum_means(Z::SpinSums, k)
    S = Z.S; N = Z.N; Gn = Z.K + 1
    cnt = reshape(sum(S[:counts][:, k]; dims=2), :); ntot = sum(S[:n][k])
    μR = dropdims(mean(reshape(sum(S[:rsum][:, k]; dims=2) ./ ntot, N, 3, Gn); dims=1); dims=1)
    Lam = dropdims(sum(S[:La][:, :, :, :, k]; dims=5); dims=5) ./ (N .* cnt)
    Lbm = dropdims(sum(S[:Lb][:, :, :, k]; dims=4); dims=4) ./ (N .* cnt)
    Lac = [Lam[ℓ, c, g, r] - μR[c, 1] * μR[c, g] for ℓ in axes(Lam, 1), c in 1:3, g in 1:Gn, r in 1:TR]
    Lbc = [Lbm[ℓ, j, g] - sum(μR[d, j] * μR[d, g] for d in 1:3) for ℓ in axes(Lbm, 1), j in 1:Gn, g in 1:Gn]
    return (Lac=Lac, Lbc=Lbc)
end
function lp_weights(lags, dt, target; degree=3, bw=1.0, cutoff=4.0)
    v = (lags .- target) ./ bw
    sel = findall(abs.(v) .<= cutoff)
    Kw = exp.(-v[sel] .^ 2 ./ 2)
    X = hcat([v[sel] .^ q ./ factorial(q) for q in 0:degree]...)
    w = zeros(length(lags))
    w[sel] .= ((X' * Diagonal(Kw) * X) \ (X' * Diagonal(Kw)))[2, :] ./ (bw * dt)
    return w
end
const TROWS = [(c, r) for c in 1:3 for r in 1:TR]
quadw(ℓ) = ℓ == 1 ? [(0, 9 / 24), (1, 19 / 24), (2, -5 / 24), (3, 1 / 24)] :
                    [(ℓ - 2, -1 / 24), (ℓ - 1, 13 / 24), (ℓ, 13 / 24), (ℓ + 1, -1 / 24)]

"""Equations (B, y) for one sample of trajectories `k`: rows ordered as q (K per lag) then targets (9 per lag)."""
function equations(Z::SpinSums, k, fitlags; form=:integrated, bw=1.0)
    m = sum_means(Z, k); K = Z.K; lags = Z.lags; dt = Z.dt
    li(ℓ) = findfirst(==(ℓ), lags)
    bB(ℓ) = ([m.Lac[li(ℓ), c, 1 + kk, r] for (c, r) in TROWS, kk in 1:K], [m.Lbc[li(ℓ), 1 + j, 1 + kk] for j in 1:K, kk in 1:K])
    bC(ℓ) = ([m.Lac[li(ℓ), c, 1, r] for (c, r) in TROWS], [m.Lbc[li(ℓ), 1 + j, 1] for j in 1:K])
    BQ = Matrix{Float64}[]; yQ = Vector{Float64}[]; BT = Matrix{Float64}[]; yT = Vector{Float64}[]
    for ℓ in fitlags
        if form == :integrated
            Bs = [(w, bB(q)) for (q, w) in quadw(ℓ)]
            push!(BT, dt .* sum(w .* b[1] for (w, b) in Bs)); push!(BQ, dt .* sum(w .* b[2] for (w, b) in Bs))
            C1 = bC(ℓ); C0 = bC(ℓ - 1); push!(yT, C1[1] .- C0[1]); push!(yQ, C1[2] .- C0[2])
        else
            w = lp_weights(lags, dt, ℓ; bw=bw); qs = [q for q in eachindex(lags) if w[q] != 0]
            T_, Q_ = bB(ℓ); push!(BT, T_); push!(BQ, Q_)
            Cs = [bC(lags[q]) for q in qs]
            push!(yT, sum(w[q] .* C[1] for (q, C) in zip(qs, Cs))); push!(yQ, sum(w[q] .* C[2] for (q, C) in zip(qs, Cs)))
        end
    end
    B = vcat(BQ..., BT...); y = vcat(yQ..., yT...)
    kind = vcat(fill(1, K * length(fitlags)), fill(2, 9 * length(fitlags)))
    lagof = vcat(repeat(fitlags; inner=K), repeat(fitlags; inner=9))
    return (B=B, y=y, kind=kind, lag=lagof)
end

jvar(reps, n) = (n - 1) / n .* sum(r -> (r .- sum(reps) ./ n) .^ 2, reps)
wls(B, y, w) = (Bw = B .* sqrt.(w); (Bw' * Bw) \ (Bw' * (y .* sqrt.(w))))

"""Full-sample and jackknife equations for the window; `libs` = :qt (q + targets), :q or :t."""
function build(Z::SpinSums, fitlags; form=:integrated, bw=1.0)
    n = Z.ntraj
    E = equations(Z, collect(1:n), fitlags; form=form, bw=bw)
    EJ = Vector{Any}(undef, n)
    Threads.@threads for k in 1:n
        EJ[k] = equations(Z, setdiff(1:n, k), fitlags; form=form, bw=bw)
    end
    v = jvar([e.y for e in EJ], n)
    w = similar(v)
    for kd in (1, 2)
        sel = E.kind .== kd; w[sel] .= 1 ./ max.(v[sel], 1e-2 * median(v[sel]))
    end
    return (E=E, EJ=EJ, v=v, w=w)
end
function fit(Bd, set; rows=trues(length(Bd.E.y)))
    E = Bd.E; w = Bd.w[rows]; B = E.B[rows, set]; y = E.y[rows]
    c = wls(B, y, w); n = length(Bd.EJ)
    cr = [wls(e.B[rows, set], e.y[rows], w) for e in Bd.EJ]; se = sqrt.(jvar(cr, n))
    r = y .- B * c; χ2 = sum(w .* r .^ 2) / (length(y) - length(set))
    return (c=c, se=se, chi2=χ2, res=r)
end

# local fields on the (m_z, m_⊥) grid and errors, as in run_spin_generic.jl
const CMP = BSON.load(get(ENV, "SPIN_REFERENCE", joinpath(@__DIR__, "..", "output", "spin_reference.bson")))
"""Symmetric parts of the fields of `set` at the sampled grid states (m_⊥, 0, m_z) of local_fields."""
function sym_fields(lib, set)
    mz = CMP[:mz]; mp = CMP[:mp]; sup = CMP[:support]; out = Vector{Vector{Matrix{Float64}}}()
    for (a, z) in enumerate(mz), (b, p) in enumerate(mp)
        sup[a, b] || continue
        m = (p, 0.0, z)
        push!(out, [(F = permutedims(reshape(collect(SB.mobility_field(lib[k], m)[1]), 3, 3)); (F .+ F') ./ 2) for k in set])
    end
    return out
end
"""Weighted least squares with the symmetric part of the mobility constrained to be positive semidefinite at the
sampled grid states (Eq. basis_wls of the paper), as a convex program solved by Clarabel."""
function wls_psd(B, y, w, Ds)
    sw = sqrt.(w); Bw = B .* sw; yw = y .* sw; s = sqrt(sum(abs2, yw))
    model = JuMP.Model(Clarabel.Optimizer); JuMP.set_silent(model)
    JuMP.set_attribute(model, "chordal_decomposition_enable", false)      # 3 x 3 cones: no decomposition needed
    n = size(B, 2); JuMP.@variable(model, c[1:n]); JuMP.@variable(model, t)
    JuMP.@constraint(model, [t; (Bw * c .- yw) ./ s] in JuMP.SecondOrderCone())
    for Dk in Ds
        D = sum(c[j] .* Dk[j] for j in 1:n)
        JuMP.@constraint(model, [D[1, 1] D[1, 2] D[1, 3]; D[2, 1] D[2, 2] D[2, 3]; D[3, 1] D[3, 2] D[3, 3]] in JuMP.PSDCone())
    end
    JuMP.@objective(model, Min, t); JuMP.optimize!(model)
    return JuMP.value.(c)
end
function fit_psd(Bd, set, lib; rows=trues(length(Bd.E.y)))
    E = Bd.E; w = Bd.w[rows]; B = E.B[rows, set]; y = E.y[rows]; Ds = sym_fields(lib, set)
    c = wls_psd(B, y, w, Ds); n = length(Bd.EJ)
    cr = [wls_psd(e.B[rows, set], e.y[rows], w, Ds) for e in Bd.EJ]; se = sqrt.(jvar(cr, n))
    r = y .- B * c; χ2 = sum(w .* r .^ 2) / (length(y) - length(set))
    return (c=c, se=se, chi2=χ2, res=r)
end
function local_fields(lib, c)
    mz = CMP[:mz]; mp = CMP[:mp]; sup = CMP[:support]
    out_ = [zeros(length(mz), length(mp)) for _ in 1:3]; mineig = Inf
    for (a, z) in enumerate(mz), (b, p) in enumerate(mp)
        m = (p, 0.0, z); ρ = p^2 + z^2; B = zeros(3, 3)
        for k in eachindex(lib)
            c[k] == 0 && continue
            B .+= c[k] .* permutedims(reshape(collect(SB.mobility_field(lib[k], m)[1]), 3, 3))
        end
        D = (B .+ B') ./ 2; A = (B .- B') ./ 2; mh = collect(m) ./ sqrt(ρ)
        λl = dot(mh, D * mh); λp = (tr(D) - λl) / 2
        Cm = permutedims(reshape(collect(SB.crossmat(m)), 3, 3))
        out_[1][a, b] = λp; out_[2][a, b] = λl; out_[3][a, b] = sum(A .* Cm) / sum(Cm .^ 2)
        sup[a, b] && (mineig = min(mineig, minimum(eigvals(Symmetric(D)))))
    end
    return out_, mineig
end
function maperr(maps)
    Wt = CMP[:weights]; truth = CMP[:maps]["truth"]
    wm(v) = sum(Wt .* ifelse.(isfinite.(v), v, 0.0))
    return [sqrt(wm((maps[r] .- truth[r]) .^ 2) / wm(truth[r] .^ 2)) for r in 1:3]
end
function ctrue_vec(Z::SpinSums)
    meta = Z.S[:meta]; Θ = meta["Theta"]; fn = SB.mobility_field_name.(Z.lib); ct = zeros(Z.K)
    fi(nm) = findfirst(==(nm), fn)
    ct[fi("I")] = Θ * meta["eps"]; ct[fi("rho I")] = Θ * meta["alpha_perp"]
    ct[fi("m m^T")] = Θ * (meta["alpha_parallel"] - meta["alpha_perp"]); ct[fi("[m]x")] = -meta["gamma"] * Θ
    return ct
end

"""Backward elimination (smallest |c|/SE removed) with six-fold held-out residuals and the one-SE rule, on the rows
`rows` (e.g. the conjugate-observable block), as in run_spin_generic.jl."""
function select_fields(Z::SpinSums, Bd, fitlags; rows=Bd.E.kind .== 1, form=:integrated, bw=1.0, nfold=6)
    n = Z.ntraj; folds = [collect(f:nfold:n) for f in 1:nfold]
    Etr = Vector{Any}(undef, nfold); Ete = Vector{Any}(undef, nfold)
    Threads.@threads for f in 1:nfold
        Etr[f] = equations(Z, setdiff(1:n, folds[f]), fitlags; form=form, bw=bw)
        Ete[f] = equations(Z, folds[f], fitlags; form=form, bw=bw)
    end
    w = Bd.w[rows]; S = collect(1:Z.K); steps = Any[]
    while !isempty(S)
        f = fit(Bd, S; rows=rows)
        cv = [begin ct = wls(Etr[g].B[rows, S], Etr[g].y[rows], w)
                    mean(w .* (Ete[g].y[rows] .- Ete[g].B[rows, S] * ct) .^ 2) end for g in 1:nfold]
        push!(steps, (set=copy(S), cv=cv, chi2=f.chi2))
        length(S) == 1 && break
        deleteat!(S, argmin(abs.(f.c) ./ f.se))
    end
    cvm = [mean(s.cv) for s in steps]; jb = argmin(cvm)
    dse = [std(s.cv .- steps[jb].cv) / sqrt(nfold) for s in steps]
    jsel = findlast(j -> cvm[j] <= cvm[jb] + dse[j], eachindex(steps))
    return (steps=steps, selected=jsel, set=sort(steps[jsel].set), cvm=cvm, dse=dse)
end

"""Generalized selection: elimination path from fits on `fitrows`; held-out residual on `evalrows`."""
function select_fields2(Z::SpinSums, Bd, fitlags; fitrows=trues(length(Bd.E.y)), evalrows=Bd.E.kind .== 2,
                        form=:integrated, bw=1.0, nfold=6, nse=1.0)
    n = Z.ntraj; folds = [collect(f:nfold:n) for f in 1:nfold]
    Etr = Vector{Any}(undef, nfold); Ete = Vector{Any}(undef, nfold)
    Threads.@threads for f in 1:nfold
        Etr[f] = equations(Z, setdiff(1:n, folds[f]), fitlags; form=form, bw=bw)
        Ete[f] = equations(Z, folds[f], fitlags; form=form, bw=bw)
    end
    wf = Bd.w[fitrows]; we = Bd.w[evalrows]; S = collect(1:Z.K); steps = Any[]
    while !isempty(S)
        f = fit(Bd, S; rows=fitrows)
        cv = [begin ct = wls(Etr[g].B[fitrows, S], Etr[g].y[fitrows], wf)
                    mean(we .* (Ete[g].y[evalrows] .- Ete[g].B[evalrows, S] * ct) .^ 2) end for g in 1:nfold]
        push!(steps, (set=copy(S), cv=cv, chi2=f.chi2))
        length(S) == 1 && break
        deleteat!(S, argmin(abs.(f.c) ./ f.se))
    end
    cvm = [mean(s.cv) for s in steps]; jb = argmin(cvm)
    dse = [std(s.cv .- steps[jb].cv) / sqrt(nfold) for s in steps]
    jsel = findlast(j -> cvm[j] <= cvm[jb] + nse * dse[j], eachindex(steps))
    return (steps=steps, selected=jsel, set=sort(steps[jsel].set), cvm=cvm, dse=dse)
end
