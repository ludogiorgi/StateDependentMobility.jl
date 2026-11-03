#!/usr/bin/env julia
# Calibration diagnostics for the two-degree basis search with the stationary energy score.
# Writes calib_2d.h5 for paper_figures/make_figures_fb.py.
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, HDF5, KernelDensity, Statistics, Printf, LinearAlgebra, Random
const FB = FixedBasis2D
BLAS.set_num_threads(8)
O = joinpath(@__DIR__, "output"); GD = joinpath(O, "grid"); OUT = abspath(ARGS[1])
ND = get(ENV, "SCORE_DIR", joinpath(O, "iscore_fig"))
R = BSON.load(joinpath(ND, "results.bson")); SM = BSON.load(joinpath(ND, "summary.bson"))
dirs = R[:dirs]; st = R[:st]; means = R[:means]; Φ = R[:Phi]; PDs = R[:PDs]; PRs = R[:PRs]
SEL = ((:quad, :TQ), 2, 2)
grid(f) = [f(PD, PR) for PD in PDs, PR in PRs]
libkey = Dict((:coord, :T) => "coord_T", (:coord, :TQ) => "coord_TQ", (:quad, :T) => "quad_T", (:quad, :TQ) => "quad_TQ")

# ---------------------------------------------------------------------------------------------
# identifiability (calib_2d.h5) and selection (select_2d.h5)
# ---------------------------------------------------------------------------------------------
h5open(joinpath(OUT, "calib_2d.h5"), "w") do h5
    h5["PD"] = PDs; h5["PR"] = PRs
    for (lib, nm) in libkey
        h5["etaB/$nm"] = grid((a, b) -> (a, b) == (0, 0) ? NaN : R[:results][(lib, a, b)][:etaB])
    end
    for φs in (:coord, :quad)
        h5["etaG/$φs"] = grid((a, b) -> (a, b) == (0, 0) ? NaN : R[:gramstats][(φs, a, b)].etaG)
        λ = SM[:spectra][φs]; h5["spectrum/$φs"] = λ ./ λ[end]
    end
    lagsB = R[:lagsB]; h5["perlag/tau"] = lagsB .* R[:dt]
    for (k, nm) in (((:coord, :Q), "coord_Q"), ((:quad, :T), "quad_T"), ((:quad, :Q), "quad_Q"))
        h5["perlag/$nm"] = R[:perlag][((2, 2), k...)].eta
    end
    h5["fit_window"] = [lagsB[R[:lagidx_fit][1]], lagsB[R[:lagidx_fit][end]]] .* R[:dt]
end
println("calib_2d.h5 written")
