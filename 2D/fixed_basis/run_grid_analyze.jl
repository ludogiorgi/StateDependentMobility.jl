#!/usr/bin/env julia
# Two-degree basis search of the fixed-basis calibration (Sec. 2.3) for the 2D system.
# For every candidate (P_D, P_R) and every pair of libraries it computes the identifiability
# diagnostics η_G and η_B, the weighted least-squares coefficients with jackknife errors, the
# residual on held-out trajectories, and, for assessment only, the errors of the mobility
# fields and the oracle fit to the targets implied by the reference mobility.
#   julia --project=2D/fixed_basis --threads auto 2D/fixed_basis/run_grid_analyze.jl output/grid/gridsums.bson output/grid/results.bson
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, Statistics, Printf, LinearAlgebra, Random
const FB = FixedBasis2D

blob = BSON.load(ARGS[1]); outpath = ARGS[2]
G = blob[:G]; dirs = blob[:dirs]; st = blob[:st]; means = blob[:means]
dt = blob[:save_dt]; xr = blob[:xr]; yr = blob[:yr]; cfg = blob[:config]
K = G.K; ntraj = length(G.N0)
lagidx_fit = findall(l -> cfg["fit"]["lag_min"] <= l <= cfg["fit"]["lag_max"], G.lags_B)
PDs = 0:Int(cfg["basis"]["max_sym_degree"]); PRs = 0:Int(cfg["basis"]["max_circ_degree"])
const NFOLD = 6
folds = [collect(f:NFOLD:ntraj) for f in 1:NFOLD]

report = IOBuffer()
out(a...) = (println(a...); println(report, a...))
outf(fmt, a...) = (s = Printf.format(Printf.Format(fmt), a...); print(s); print(report, s))

# ---------------------------------------------------------------------------
# primitive estimates: full sample, jackknife replicates, cross-validation folds
# ---------------------------------------------------------------------------
allidx = collect(1:ntraj)
P0 = FB.grid_primitives(G, allidx, dt)
PJ = Vector{Any}(undef, ntraj)
Threads.@threads for i in 1:ntraj
    PJ[i] = FB.grid_primitives(G, setdiff(allidx, i), dt)
end
PTR = [FB.grid_primitives(G, setdiff(allidx, f), dt) for f in folds]
PTE = [FB.grid_primitives(G, f, dt) for f in folds]
# held-out equations use the mean mobility of the training trajectories
PTE = [merge(PTE[f], (Φ=PTR[f].Φ,)) for f in 1:NFOLD]
RRm = FB.trajmean0(G.RR, G.N0, allidx)
RRJ = [FB.trajmean0(G.RR, G.N0, setdiff(allidx, i)) for i in 1:ntraj]
ΦSE = FB.jackknife_se(P0.Φ, [p.Φ for p in PJ])
out("Two-degree basis search, ", ntraj, " trajectories, ", NFOLD, " folds; fit lags ",
    G.lags_B[lagidx_fit[1]] * dt, "..", G.lags_B[lagidx_fit[end]] * dt)
outf("Phi = [%.5f %.5f; %.5f %.5f] ± [%.5f %.5f; %.5f %.5f]\n", P0.Φ'..., ΦSE'...)
XSm = FB.trajmean0(G.XS, G.N0, allidx)
outf("Stein check E[(x-mu) s^T] = [%.5f %.5f; %.5f %.5f]\n", XSm'...)
Rm = FB.trajmean0(G.Rsum, G.N0, allidx)
outf("max |E[q_kn]| / rms(q_kn) = %.2e\n", maximum(abs(Rm[k, n]) / sqrt(RRm[k, k, n]) for k in 1:K, n in 1:5 if RRm[k, k, n] > 0))

# ---------------------------------------------------------------------------
# reference fields (assessment only)
# ---------------------------------------------------------------------------
_, states, meta = load_states(normpath(joinpath(dirname(ARGS[1]), "..", "data", "sim_alpha3.h5")))
Xall = reshape(permutedims(states[blob[:start]:end, :, :], (1, 3, 2)), :, 2)
XSUP = FB.support_points(Xall, xr, yr)[1]
XPSD = FB.support_points(Xall, xr, yr; nx=80, ny=80)[1]
Ssub = Xall[rand(MersenneTwister(7), 1:size(Xall, 1), 400_000), :]
# errors are measured against the reference circulation of the implicit score (optional third argument)
xg, yg, rgrid = length(ARGS) >= 3 ? BSON.load(ARGS[3])[:refgrid] : blob[:refgrid]
F = FB.RefField(meta, xg, yg, rgrid)
d11r, d12r, d22r = FB.dref_entries(Ssub, meta); rref = FB.ref_r(F, Ssub)
nD = sqrt(mean((d11r .- mean(d11r)) .^ 2 .+ 2 .* (d12r .- mean(d12r)) .^ 2 .+ (d22r .- mean(d22r)) .^ 2))
function field_err(f)
    eD = sqrt(mean((f.d11 .- d11r) .^ 2 .+ 2 .* (f.d12 .- d12r) .^ 2 .+ (f.d22 .- d22r) .^ 2)) / nD
    return eD, sqrt(mean((f.r .- rref) .^ 2)) / std(rref)
end
Hs = hcat([FB.h_and_grad(Ssub, st, means, d.a, d.b)[1] for d in dirs]...)
# best representation in L2(p): each entry of D_ref and r_ref projected on the centered monomials
repD = Dict{Int, Float64}(); repR = Dict{Int, Float64}()
for P in PDs
    ks = [findall(d -> d.dir == ℓ && d.a + d.b <= P, dirs) for ℓ in 1:3]
    proj(t, k) = isempty(k) ? zero(t) : Hs[:, k] * (Hs[:, k] \ t)
    e11 = d11r .- mean(d11r); e12 = d12r .- mean(d12r); e22 = d22r .- mean(d22r)
    num = mean((proj(e11, ks[1]) .- e11) .^ 2 .+ 2 .* (proj(e12, ks[3]) .- e12) .^ 2 .+ (proj(e22, ks[2]) .- e22) .^ 2)
    repD[P] = sqrt(num) / nD
end
for P in PRs
    k = findall(d -> d.dir == 4 && d.a + d.b <= P, dirs)
    rc = rref .- mean(rref)
    repR[P] = isempty(k) ? 1.0 : norm(Hs[:, k] * (Hs[:, k] \ rc) .- rc) / norm(rc)
end
out("best L2(p) representation error of D_ref: ", join([@sprintf("P_D=%d %.3f", P, repD[P]) for P in PDs], ", "))
out("best L2(p) representation error of r_ref: ", join([@sprintf("P_R=%d %.3f", P, repR[P]) for P in PRs], ", "))
# exact symmetric coefficients of D_ref (degree 2) in the basis
csym_ref = zeros(K)
for (ℓ, t) in ((1, d11r .- mean(d11r)), (2, d22r .- mean(d22r)), (3, d12r .- mean(d12r)))
    ks = findall(d -> d.dir == ℓ && d.a + d.b <= 2, dirs)
    csym_ref[ks] .= Hs[:, ks] \ t
end

# direction scales: RMS of the coordinate responses (stationary quantity)
κ = 1 ./ sqrt.([RRm[k, k, 1] + RRm[k, k, 2] for k in 1:K])

# ---------------------------------------------------------------------------
# initial-time library: Gram diagnostics
# ---------------------------------------------------------------------------
const NS = Dict(:coord => [1, 2], :quad => [1, 2, 3, 4, 5])
gramstats = Dict{Tuple{Symbol, Int, Int}, Any}()
for φs in (:coord, :quad), PD in PDs, PR in PRs
    ks = FB.candidate_ks(dirs, PD, PR); isempty(ks) && continue
    Dk = Diagonal(κ[ks])
    gm(R) = Dk * dropdims(sum(R[ks, ks, NS[φs]]; dims=3); dims=3) * Dk
    Gm = gm(RRm); GJ = [gm(R) for R in RRJ]
    λ = eigvals(Symmetric(Gm))
    gramstats[(φs, PD, PR)] = (etaG=FB.etaG_rel(Gm, GJ), ratio=λ[1] / λ[end], lmin=λ[1], lmax=λ[end])
end
for φs in (:coord, :quad)
    out("\neta_G, initial library ", φs, " (rows P_D, columns P_R = ", collect(PRs), ")")
    for PD in PDs
        out(@sprintf("  P_D=%d  ", PD), join([haskey(gramstats, (φs, PD, PR)) ? @sprintf("%7.3f", gramstats[(φs, PD, PR)].etaG) : "      -" for PR in PRs], " "))
    end
end

# ---------------------------------------------------------------------------
# fits
# ---------------------------------------------------------------------------
min_eig_on(Z, ks, c, Φ) = (f = FB.mobility_fields(Z, st, means, dirs[ks], c, Φ);
    minimum(FB.min_eig_2x2.(f.d11, f.d12, f.d22)))

"""WLS on normalized columns; positivity on the coarse support grid when violated."""
function fit_wls(B, y, w, ks, Φ; force=nothing)
    isempty(ks) && return Float64[], false
    Bn = B[:, ks] .* κ[ks]'
    cn = (Bn .* sqrt.(w)) \ (y .* sqrt.(w))
    c = κ[ks] .* cn
    need = force === nothing ? min_eig_on(XPSD, ks, c, Φ) < 1e-3 : force
    need || return c, false
    cc, _ = FB.solve_wls(B[:, ks], y, w, dirs[ks], Φ; Zpsd=XPSD, st=st, means=means, floor=1e-3)
    return cc, true
end

wres(B, y, w, ks, c) = isempty(ks) ? y .* sqrt.(w) : (y .- B[:, ks] * c) .* sqrt.(w)

# GRID_QONLY=1 adds the library of the responses alone (no target rows), used to check selection on the responses
const LIBS = get(ENV, "GRID_QONLY", "0") == "1" ? [(:quad, :Q), (:quad, :TQ)] : [(:coord, :T), (:coord, :TQ), (:quad, :T), (:quad, :TQ)]
libname(l) = string(l[1] == :coord ? "phi=x,y" : "phi=x,y,u2,uv,v2", "; psi=",
                    l[2] == :T ? "targets" : (l[2] == :Q ? "responses" : "targets+responses"))
targetrows(l) = l[2] == :Q ? Int[] : collect(1:9)
results = Dict{Any, Any}()
designs = Dict{Any, Any}()
for lib in LIBS
    ns = NS[lib[1]]; resp = lib[2] != :T; ms = targetrows(lib)
    B0, y0, yref0, kind, lagof = FB.grid_design(P0, K, ns, ms, resp, lagidx_fit)
    DJ = [FB.grid_design(p, K, ns, ms, resp, lagidx_fit) for p in PJ]
    BJ = [d[1] for d in DJ]; yJ = [d[2] for d in DJ]
    ybar = sum(yJ) ./ ntraj
    vy = (ntraj - 1) / ntraj .* vec(sum(r -> (r .- ybar) .^ 2, yJ))
    w = similar(vy)
    for kd in (1, 2)
        sel = kind .== kd; any(sel) || continue
        w[sel] .= 1 ./ max.(vy[sel], 1e-2 * median(vy[sel]))
    end
    DTR = [FB.grid_design(p, K, ns, ms, resp, lagidx_fit) for p in PTR]
    DTE = [FB.grid_design(p, K, ns, ms, resp, lagidx_fit) for p in PTE]
    designs[lib] = (B=B0, y=y0, yref=yref0, kind=kind, lagof=lagof, w=w, ySE=sqrt.(vy))
    out("\n=== library: ", libname(lib), "  rows = ", length(y0), " (", count(==(1), kind), " target, ",
        count(==(2), kind), " response)")
    out(" P_D P_R  K | eta_G  eta_B | chi2/dof chi2_T/dof | CV/row      | D err  r err | oracle D  r  | constr")
    for PD in PDs, PR in PRs
        ks = FB.candidate_ks(dirs, PD, PR)
        nk = length(ks)
        if nk > 0
            Bw = (B0[:, ks] .* κ[ks]') .* sqrt.(w)
            ηB = FB.eta_rel(Bw, [(b[:, ks] .* κ[ks]') .* sqrt.(w) for b in BJ])
            sv = svdvals(Bw)
        else
            ηB = 0.0; sv = Float64[]
        end
        c, constrained = fit_wls(B0, y0, w, ks, P0.Φ)
        cJ = Vector{Vector{Float64}}(undef, ntraj)
        Threads.@threads for i in 1:ntraj
            cJ[i] = fit_wls(BJ[i], yJ[i], w, ks, PJ[i].Φ; force=constrained)[1]
        end
        cSE = nk > 0 ? FB.jackknife_se(c, cJ) : Float64[]
        r = wres(B0, y0, w, ks, c)
        chi2 = sum(abs2, r) / (length(y0) - nk)
        chi2T = sum(abs2, r[kind .== 1]) / (count(==(1), kind) - nk)
        cv = zeros(NFOLD); cvT = zeros(NFOLD)
        Threads.@threads for f in 1:NFOLD
            cf, _ = fit_wls(DTR[f][1], DTR[f][2], w, ks, PTR[f].Φ; force=constrained)
            rr = wres(DTE[f][1], DTE[f][2], w, ks, cf)
            cv[f] = mean(abs2, rr); cvT[f] = mean(abs2, rr[DTE[f][4] .== 1])
        end
        cor, _ = fit_wls(B0, yref0, w, ks, P0.Φ; force=false)
        eD, er = field_err(FB.mobility_fields(Ssub, st, means, dirs[ks], c, P0.Φ))
        oD, or_ = field_err(FB.mobility_fields(Ssub, st, means, dirs[ks], cor, P0.Φ))
        # distance between the fit and the oracle fit (estimation error), normalized like the field errors
        fc = FB.mobility_fields(Ssub, st, means, dirs[ks], c, P0.Φ)
        fo = FB.mobility_fields(Ssub, st, means, dirs[ks], cor, P0.Φ)
        sD = sqrt(mean((fc.d11 .- fo.d11) .^ 2 .+ 2 .* (fc.d12 .- fo.d12) .^ 2 .+ (fc.d22 .- fo.d22) .^ 2)) / nD
        sR = sqrt(mean((fc.r .- fo.r) .^ 2)) / std(rref)
        etaG = nk > 0 ? gramstats[(lib[1], PD, PR)].etaG : 0.0
        minλ = nk > 0 ? min_eig_on(XSUP, ks, c, P0.Φ) : eigmin(Symmetric((P0.Φ .+ P0.Φ') ./ 2))
        results[(lib, PD, PR)] = Dict(:ks => ks, :K => nk, :c => c, :cSE => cSE, :cJ => cJ, :constrained => constrained,
            :etaB => ηB, :etaG => etaG, :sv => sv, :chi2 => chi2, :chi2T => chi2T, :cv => cv, :cvT => cvT,
            :errD => eD, :errr => er, :c_oracle => cor, :oracleD => oD, :oracler => or_, :estD => sD, :estr => sR,
            :minlambda => minλ)
        outf("  %d   %d  %2d | %5.3f %6.3f | %8.2f %8.2f | %8.3f±%.3f | %.3f %.3f | %.3f %.3f | %s\n",
            PD, PR, nk, etaG, ηB, chi2, chi2T, mean(cv), std(cv) / sqrt(NFOLD), eD, er, oD, or_, constrained ? "yes" : "no")
    end
end

# ---------------------------------------------------------------------------
# selection: identifiable candidates, smallest K within one standard error of the best
# held-out residual (paired over folds)
# ---------------------------------------------------------------------------
selected = Dict{Any, Any}()
for lib in LIBS
    cand = [(PD, PR) for PD in PDs, PR in PRs if (results[(lib, PD, PR)][:etaB] < 1 && results[(lib, PD, PR)][:etaG] < 1)]
    best = argmin(c -> mean(results[(lib, c...)][:cv]), cand)
    cvb = results[(lib, best...)][:cv]
    ok = filter(cand) do c
        d = results[(lib, c...)][:cv] .- cvb
        mean(d) <= std(d) / sqrt(NFOLD)
    end
    sort!(ok; by=c -> (FB.ncandidate(c...), c[1]))
    selected[lib] = ok[1]
    for c in cand
        d = results[(lib, c...)][:cv] .- cvb
        results[(lib, c...)][:cvdiff] = (mean(d), std(d) / sqrt(NFOLD))
    end
    out(@sprintf("\nselection, %s: best CV at (P_D,P_R)=%s; selected %s (K=%d); accepted %s",
        libname(lib), string(best), string(ok[1]), FB.ncandidate(ok[1]...), string(ok)))
end

# ---------------------------------------------------------------------------
# lag-resolved identifiability of single-lag designs (target block, response block)
# ---------------------------------------------------------------------------
perlag = Dict{Any, Any}()
for (PD, PR) in unique(vcat([(2, 2)], collect(values(selected)))), φs in (:coord, :quad), kd in (:T, :Q)
    ks = FB.candidate_ks(dirs, PD, PR); ns = NS[φs]
    η = zeros(length(G.lags_B)); smin = zeros(length(G.lags_B))
    for li in eachindex(G.lags_B)
        d0 = FB.grid_design(P0, K, ns, kd == :T ? (1:9) : Int[], kd == :Q, [li])
        dJ = [FB.grid_design(p, K, ns, kd == :T ? (1:9) : Int[], kd == :Q, [li]) for p in PJ]
        yb = sum(d[2] for d in dJ) ./ ntraj
        vy = (ntraj - 1) / ntraj .* vec(sum(d -> (d[2] .- yb) .^ 2, dJ))
        w = 1 ./ max.(vy, 1e-2 * median(vy))
        Bw = (d0[1][:, ks] .* κ[ks]') .* sqrt.(w)
        η[li] = FB.eta_rel(Bw, [(d[1][:, ks] .* κ[ks]') .* sqrt.(w) for d in dJ])
        smin[li] = svdvals(Bw)[end]
    end
    perlag[((PD, PR), φs, kd)] = (eta=η, smin=smin)
    out(@sprintf("per-lag eta_B (P_D,P_R)=(%d,%d) %s %s: ", PD, PR, φs, kd),
        join([@sprintf("%.2f:%.2f", G.lags_B[i] * dt, η[i]) for i in eachindex(G.lags_B) if G.lags_B[i] in (1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200)], " "))
end

BSON.bson(outpath, Dict(:results => results, :selected => selected, :gramstats => gramstats, :perlag => perlag,
    :Phi => P0.Φ, :PhiSE => ΦSE, :dirs => dirs, :st => st, :means => means, :kappa => κ, :csym_ref => csym_ref,
    :repD => repD, :repR => repR, :lagsB => G.lags_B, :lagidx_fit => lagidx_fit, :libs => LIBS, :PDs => collect(PDs),
    :PRs => collect(PRs), :refgrid => blob[:refgrid], :refgrid_assess => (xg, yg, rgrid), :xr => xr, :yr => yr, :designs => designs, :dt => dt))
write(replace(outpath, ".bson" => "_report.txt"), String(take!(report)))
println("saved ", outpath)
