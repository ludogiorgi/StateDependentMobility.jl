#!/usr/bin/env julia
# Numbers of the two-degree basis search quoted in the manuscript: Gram spectra, coefficients of the
# selected model against the reference, the diffusion tensor in raw monomials with jackknife errors,
# sensitivity to the fitted-lag window.
#   julia --project=2D/fixed_basis --threads auto 2D/fixed_basis/run_grid_summary.jl output/grid
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, Statistics, Printf, LinearAlgebra, Random
const FB = FixedBasis2D
D = ARGS[1]
blob = BSON.load(joinpath(D, "gridsums.bson")); R = BSON.load(joinpath(D, "results.bson"))
G = blob[:G]; dirs = R[:dirs]; st = R[:st]; means = R[:means]; κ = R[:kappa]; K = length(dirs); dt = R[:dt]
ntraj = length(G.N0); allidx = collect(1:ntraj)
report = IOBuffer()
out(a...) = (println(a...); println(report, a...))
outf(fmt, a...) = (s = Printf.format(Printf.Format(fmt), a...); print(s); print(report, s))
SEL = ((:quad, :TQ), 2, 2)
lab(d) = string(("D11", "D22", "D12", "r")[d.dir], "·h", d.a, d.b)

# --- Gram spectra -------------------------------------------------------------------------------
gs = R[:gramstats]
out("Gram ratio lambda_min/lambda_max (normalized), coordinates vs quadratic tests")
for (PD, PR) in ((2, 0), (2, 1), (2, 2), (2, 3), (2, 4))
    outf("  (P_D,P_R)=(%d,%d): coord %.2e (eta_G %.3f)   quad %.2e (eta_G %.3f)\n", PD, PR,
        gs[(:coord, PD, PR)].ratio, gs[(:coord, PD, PR)].etaG, gs[(:quad, PD, PR)].ratio, gs[(:quad, PD, PR)].etaG)
end
outf("  max eta_G over the grid: coord %.3f, quad %.3f\n", maximum(v.etaG for (k, v) in gs if k[1] == :coord),
    maximum(v.etaG for (k, v) in gs if k[1] == :quad))
RRm = FB.trajmean0(G.RR, G.N0, allidx)
spectra = Dict{Symbol, Vector{Float64}}()
for (φs, ns) in ((:coord, [1, 2]), (:quad, 1:5))
    ks = FB.candidate_ks(dirs, 2, 2); Dk = Diagonal(κ[ks])
    Gm = Dk * dropdims(sum(RRm[ks, ks, ns]; dims=3); dims=3) * Dk
    λ = eigvals(Symmetric(Gm)); spectra[φs] = λ
    out("  spectrum (2,2) ", φs, ": ", join([@sprintf("%.2e", l) for l in λ], " "))
end

# --- identifiability summary per library ----------------------------------------------------------
for lib in R[:libs]
    ok = [(PD, PR) for PD in R[:PDs], PR in R[:PRs] if R[:results][(lib, PD, PR)][:etaB] < 1 && R[:results][(lib, PD, PR)][:K] > 0]
    out("identifiable (eta_B<1) ", lib, ": ", ok)
    outf("   eta_B at (2,2) = %.3f\n", R[:results][(lib, 2, 2)][:etaB])
end

# --- selected model -------------------------------------------------------------------------------
r = R[:results][SEL]; ks = r[:ks]
out("\nselected ", SEL, "  K = ", length(ks), "  constrained = ", r[:constrained], "  chi2/dof = ", round(r[:chi2]; digits=3),
    " chi2_T/dof = ", round(r[:chi2T]; digits=3), "  min eig D on support = ", round(r[:minlambda]; digits=4))
csr = R[:csym_ref]
zs = Float64[]
for (j, k) in enumerate(ks)
    d = dirs[k]; d.dir == 4 && continue
    z = (r[:c][j] - csr[k]) / r[:cSE][j]; push!(zs, z)
    outf("   %-10s fit % .5f ± %.5f  exact % .5f  z % .2f\n", lab(d), r[:c][j], r[:cSE][j], csr[k], z)
end
outf("   symmetric coefficients: max |z| = %.2f, rms z = %.2f\n", maximum(abs, zs), sqrt(mean(zs .^ 2)))
# circulation vs the least-squares projection of r_ref, and vs the oracle fit
for (j, k) in enumerate(ks)
    dirs[k].dir == 4 || continue
    jo = j
    outf("   %-10s fit % .5f ± %.5f  oracle % .5f  z % .2f\n", lab(dirs[k]), r[:c][j], r[:cSE][j], r[:c_oracle][jo],
        (r[:c][j] - r[:c_oracle][jo]) / r[:cSE][j])
end
outf("   errors: D %.3f r %.3f | oracle D %.3f r %.3f | fit-oracle distance D %.3f r %.3f | representation D %.3f r %.3f\n",
    r[:errD], r[:errr], r[:oracleD], r[:oracler], r[:estD], r[:estr], R[:repD][2], R[:repR][2])
for key in (((:coord, :T), 2, 2), ((:coord, :TQ), 2, 2), ((:quad, :T), 2, 2), ((:quad, :T), 2, 3), ((:quad, :TQ), 2, 4), ((:quad, :TQ), 3, 2))
    q = R[:results][key]
    outf("   %-26s eta_B %.3f chi2 %.2f chi2_T %.2f | D %.3f r %.3f | oracle %.3f %.3f | max coef SE %.3f | constrained %s\n",
        string(key), q[:etaB], q[:chi2], q[:chi2T], q[:errD], q[:errr], q[:oracleD], q[:oracler], maximum(q[:cSE]), q[:constrained])
end
# selection details: held-out residual relative to the best, per P_D
out("\nheld-out residual / best, library ", SEL[1])
best = minimum(mean(R[:results][(SEL[1], PD, PR)][:cv]) for PD in R[:PDs], PR in R[:PRs] if R[:results][(SEL[1], PD, PR)][:etaB] < 1)
for PD in R[:PDs]
    out(@sprintf("  P_D=%d ", PD), join([@sprintf("%8.3f", mean(R[:results][(SEL[1], PD, PR)][:cv]) / best) for PR in R[:PRs]], " "))
end
for PD in R[:PDs], PR in R[:PRs]
    q = R[:results][(SEL[1], PD, PR)]
    haskey(q, :cvdiff) && outf("  (%d,%d) CV - best = %.3f ± %.3f (per row)\n", PD, PR, q[:cvdiff]...)
end

# --- raw-monomial diffusion tensor with jackknife errors (including Φ) --------------------------------
PJ = [FB.grid_primitives(G, setdiff(allidx, i), dt) for i in 1:ntraj]
function raw_poly(ks, c, Φ)
    f(x, y) = FB.mobility_fields([Float64(x) Float64(y)], st, means, dirs[ks], c, Φ)
    o = zeros(3, 6)
    for (k, s) in enumerate((:d11, :d12, :d22))
        g(x, y) = getfield(f(x, y), s)[1]
        c0 = g(0, 0); cx = (g(1, 0) - g(-1, 0)) / 2; cy = (g(0, 1) - g(0, -1)) / 2
        cxx = (g(1, 0) + g(-1, 0)) / 2 - c0; cyy = (g(0, 1) + g(0, -1)) / 2 - c0
        o[k, :] .= (c0, cx, cy, cxx, g(1, 1) - c0 - cx - cy - cxx - cyy, cyy)
    end
    return o
end
exact = [0.185 0.228 -0.033 0.072 -0.0072 0.0261; 0.0515 0.0894 0.12315 0.0234 0.03735 0.0234;
         0.15445 -0.021 0.1794 0.01305 0.009 0.0612]
Pfit = raw_poly(ks, r[:c], R[:Phi]); PJr = [raw_poly(ks, r[:cJ][i], PJ[i].Φ) for i in 1:ntraj]
SE = FB.jackknife_se(Pfit, PJr)
out("\ndiffusion tensor of the selected model, raw monomials [1, x, y, x^2, xy, y^2]")
rawz = Float64[]
for (k, nm) in enumerate(("D11", "D12", "D22"))
    out(nm, " fit   ", join([@sprintf("% .4f(%d)", Pfit[k, j], round(Int, 1e4 * SE[k, j])) for j in 1:6], "  "))
    out(nm, " exact ", join([@sprintf("% .5f", exact[k, j]) for j in 1:6], "  "))
    append!(rawz, (Pfit[k, :] .- exact[k, :]) ./ SE[k, :])
end
outf("max |z| of raw coefficients = %.2f\n", maximum(abs, rawz))

# --- fitted-lag window ----------------------------------------------------------------------------
P0 = FB.grid_primitives(G, allidx, dt)
Xall = let (_, s, _) = load_states(normpath(joinpath(D, "..", "data", "sim_alpha3.h5"))); reshape(permutedims(s[blob[:start]:end, :, :], (1, 3, 2)), :, 2) end
_, _, meta = load_states(normpath(joinpath(D, "..", "data", "sim_alpha3.h5")))
XPSD = FB.support_points(Xall, R[:xr], R[:yr]; nx=80, ny=80)[1]
Ssub = Xall[rand(MersenneTwister(7), 1:size(Xall, 1), 400_000), :]
xg, yg, rgrid = haskey(R, :refgrid_assess) ? R[:refgrid_assess] : R[:refgrid]; F = FB.RefField(meta, xg, yg, rgrid)
d11r, d12r, d22r = FB.dref_entries(Ssub, meta); rref = FB.ref_r(F, Ssub)
nD = sqrt(mean((d11r .- mean(d11r)) .^ 2 .+ 2 .* (d12r .- mean(d12r)) .^ 2 .+ (d22r .- mean(d22r)) .^ 2))
out("\nfitted-lag window (selected libraries and basis)")
windowres = []
for (a, b) in ((5, 50), (5, 100), (5, 200), (20, 100), (1, 100))
    li = findall(l -> a <= l <= b, G.lags_B)
    B, y, _, kind, _ = FB.grid_design(P0, K, 1:5, 1:9, true, li)
    DJ = [FB.grid_design(p, K, 1:5, 1:9, true, li) for p in PJ]
    yb = sum(d[2] for d in DJ) ./ ntraj
    vy = (ntraj - 1) / ntraj .* vec(sum(d -> (d[2] .- yb) .^ 2, DJ))
    w = similar(vy)
    for kd in (1, 2); sel = kind .== kd; w[sel] .= 1 ./ max.(vy[sel], 1e-2 * median(vy[sel])); end
    Bw = (B[:, ks] .* κ[ks]') .* sqrt.(w)
    ηB = FB.eta_rel(Bw, [(d[1][:, ks] .* κ[ks]') .* sqrt.(w) for d in DJ])
    c = κ[ks] .* (Bw \ (y .* sqrt.(w)))
    cJ = [κ[ks] .* (((DJ[i][1][:, ks] .* κ[ks]') .* sqrt.(w)) \ (DJ[i][2] .* sqrt.(w))) for i in 1:ntraj]
    cSE = FB.jackknife_se(c, cJ)
    f = FB.mobility_fields(Ssub, st, means, dirs[ks], c, P0.Φ)
    eD = sqrt(mean((f.d11 .- d11r) .^ 2 .+ 2 .* (f.d12 .- d12r) .^ 2 .+ (f.d22 .- d22r) .^ 2)) / nD
    er = sqrt(mean((f.r .- rref) .^ 2)) / std(rref)
    zmax = maximum(abs((c[j] - csr[k]) / cSE[j]) for (j, k) in enumerate(ks) if dirs[k].dir != 4)
    outf("  lags %.2f-%.2f: eta_B %.3f | D %.3f r %.3f | max |z| sym %.2f\n", a * dt, b * dt, ηB, eD, er, zmax)
end

BSON.bson(joinpath(D, "summary.bson"), Dict(:spectra => spectra, :rawfit => Pfit, :rawSE => SE, :exact => exact))
write(joinpath(D, "summary_report.txt"), String(take!(report)))
