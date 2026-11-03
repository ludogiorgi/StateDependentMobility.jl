#!/usr/bin/env julia
# Sampling-interval calibration with the stationary energy score shared across intervals.
# Reads per-interval lag sums and the common score evaluated on every saved state.
# Usage: julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/dtstudy/run_spin_dt_iscore.jl DATA.h5 OUT.bson GENERIC.bson [TMAX] [FORMS] [NLAG]
include(joinpath(@__DIR__, "spin_dt_fit.jl"))
using HDF5
const O = joinpath(@__DIR__, "..", "output")
times, states, meta = SB.load_spin(ARGS[1]); outpath = ARGS[2]
const GEN = ARGS[3]
const TMAX = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 0.876
const FORMS = length(ARGS) >= 5 ? Symbol.(split(ARGS[5], ",")) : [:integrated]
const NLAG = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 30
const QS = (1, 2, 4, 8, 16)
const SCORES = ["iscore"]
const PSD = get(ENV, "PSD", "0") == "1"      # diffusion constrained positive semidefinite on the sampled states
# EXT_COEFS: HDF5 file with groups q<q>/{c, se, chi2} of the fields of SET, fitted elsewhere (e.g. on the spin-length
# and collective-magnetization equations); their field and drift errors replace the rows of those q
const EXT = haskey(ENV, "EXT_COEFS") ? h5open(ENV["EXT_COEFS"], "r") do h
    Dict(parse(Int, k[2:end]) => (c=read(h[k]["c"]), se=read(h[k]["se"]), chi2=read(h[k]["chi2"])) for k in keys(h))
end : nothing
nt, N, _, ntraj = size(states); start = SB.burnin_start_index(nt, 0.1)
sumsfile(sc, q) = joinpath(O, get(ENV, "OUTSUB", "fine"), "dtstudy", "q$q", "spin_sums_nn_q$(q)_L$(NLAG).bson")
SET = Int.(BSON.load(GEN)[:reported][:set])
println("field set ", SET)

# Evaluation frames for the drift error with the shared network and analytic score.
fr = start:1000:nt
Xe = Float64.(states[fr, :, :, :])                     # frames × site × comp × traj
Snn = Dict(q => zeros(size(Xe)) for q in QS)
for q in QS, f in filter(endswith(".h5"), readdir(joinpath(O, get(ENV, "OUTSUB", "fine"), "score_q$q"); join=true))
    h5open(f, "r") do g
        tr = read(g["traj"]); sc = g["score"]
        for (j, k) in enumerate(tr); Snn[q][:, :, :, k] .= Float64.(sc[fr, :, :, j]); end
    end
end
βg = (50.0, -50.0, 1.75, 2.5)
score_exact(X) = vcat([collect(SB.score_site(X, i, N, βg))' for i in 1:N]...)
lib = SB.mobility_library(); K = length(lib)
"""Drift B ŝ + row divergence of the onsite mobility with coefficients c, at every site of every frame."""
function drift(c, scorefun)
    F = zeros(size(Xe))
    nz = findall(!iszero, c)
    Threads.@threads for k in axes(Xe, 4)
        for t in axes(Xe, 1)
            X = Xe[t, :, :, k]; S = scorefun(X, t, k)
            for i in 1:N
                m = (X[i, 1], X[i, 2], X[i, 3]); B = ntuple(_ -> 0.0, 9); rd = SB.ZERO3
                for j in nz
                    Fk, _, rdiv = SB.mobility_field(lib[j], m)
                    B = map((x, y) -> x + c[j] * y, B, Fk); rd = map((x, y) -> x + c[j] * y, rd, rdiv)
                end
                d = SB.matvec(B, (S[i, 1], S[i, 2], S[i, 3]))
                for a in 1:3; F[t, i, a, k] = d[a] + rd[a]; end
            end
        end
    end
    return F
end
Z1 = SpinSums(sumsfile("iscore", 2)); ct = ctrue_vec(Z1)
Ftrue = drift(ct, (X, t, k) -> score_exact(X))
eF(F) = sqrt(sum(abs2, F .- Ftrue) / sum(abs2, Ftrue))
scorefun(q) = (X, t, k) -> Snn[q][t, :, :, k]
for q in QS
    @printf("drift error of the true mobility with the q = %d score %.4f\n", q, eF(drift(ct, scorefun(q))))
end

rows = Any[]
for sc in SCORES, q in QS, form in FORMS
    Z = SpinSums(sumsfile(sc, q))
    Lmax = min(floor(Int, TMAX / Z.dt + 1e-9), Z.lags[end] - (form == :integrated ? 1 : 5)); fl = collect(1:Lmax)
    Bd = build(Z, fl; form=form); f = PSD ? fit_psd(Bd, SET, lib) : fit(Bd, SET)
    if EXT !== nothing && haskey(EXT, q)           # coefficients calibrated on other equations (EXT_COEFS)
        f = EXT[q]
    end
    c = zeros(K); c[SET] .= f.c; se = zeros(K); se[SET] .= f.se
    maps, mineig = local_fields(Z.lib, c); e = maperr(maps)
    ef = eF(drift(c, scorefun(q)))
    ecoef = norm(c .- ct) / norm(ct)
    push!(rows, (score=sc, q=q, dt=Z.dt, form=form, nlags=length(fl), c=c, se=se, chi2=f.chi2, maperr=e, mineig=mineig,
                 eF=ef, ecoef=ecoef, maps=maps))
    @printf("%-8s q=%2d dt=%.4f %-10s nl %2d | e⊥ %.4f e∥ %.4f e× %.4f eF %.4f ecoef %.4f chi2 %8.2f mineig %+.4f\n",
            sc, q, Z.dt, form, length(fl), e..., ef, ecoef, f.chi2, mineig)
end
BSON.bson(outpath, Dict(:rows => rows, :set => SET, :ctrue => ct, :tmax => TMAX, :lib => lib))
println("saved ", outpath)
