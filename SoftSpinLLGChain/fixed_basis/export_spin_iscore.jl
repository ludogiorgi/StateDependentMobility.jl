#!/usr/bin/env julia
# Export the main spin calibration, field errors and forward correlations.
# Inputs: fine-data calibration, spin_reference.bson, selected neural evaluation and forward statistics.
# Usage: NEURAL_EVAL=eval.h5 julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/export_spin_iscore.jl EXPORT_DIR
include(joinpath(@__DIR__, "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, HDF5, Statistics, Printf
const SB = SpinFixedBasis
include(joinpath(@__DIR__, "src", "spin_final_stats.jl"))
O = joinpath(@__DIR__, "output"); OUT = abspath(ARGS[1]); mkpath(OUT)
ND = joinpath(O, get(ENV, "SPIN_ND", "fine")); ST = BSON.load(joinpath(ND, "stein.bson"))
Gen = BSON.load(joinpath(ND, get(ENV, "SPIN_GEN_FILE", "spin_generic.bson"))); R = Gen[:res]
EV = BSON.load(get(ENV, "SPIN_FWD_EVAL", joinpath(ND, "spin_forward_all_sw.bson")))[:runs]
gruns = Dict{String, Any}(replace(k, "/iscore" => "") => v for (k, v) in EV if endswith(k, "/iscore"))
haskey(ENV, "SPIN_NETWORK_RUN") && (gruns["network"] = gruns[ENV["SPIN_NETWORK_RUN"]])   # the Sec. 3.3 neural model
FW = BSON.load(get(ENV, "SPIN_FW_DATA", joinpath(O, "fine", "spin_forward_data.bson"))); fl = FW[:floor]      # data curves, lags and floors
Cmp = BSON.load(get(ENV, "SPIN_REFERENCE", joinpath(O, "spin_reference.bson")))
libs = String.(Gen[:libs]); lib = Tuple{Symbol, Symbol}[Tuple(f) for f in Gen[:lib]]; K = length(lib)
ctrue = Float64.(Gen[:ctrue])

mz = Cmp[:mz]; mp = Cmp[:mp]; Wt = Cmp[:weights]; sup = Cmp[:support]; truth = Cmp[:maps]["truth"]
# neural mobility maps (lambda_perp, lambda_par, c_x) of the conditional-score calibration with the new scores
NE = ENV["NEURAL_EVAL"]
@assert isapprox(h5read(NE, "/maps/mz"), mz) && isapprox(h5read(NE, "/maps/mperp"), mp)
nnmaps = [permutedims(h5read(NE, "/maps/nn/$f")) for f in ("lambda_perp", "lambda_par", "c_x")]   # h5py (mz, mp) order
wm(v) = sum(Wt .* ifelse.(isfinite.(v), v, 0.0))
nrm = [sqrt(wm(truth[r] .^ 2)) for r in 1:3]
maperr(maps) = [sqrt(wm((maps[r] .- truth[r]) .^ 2)) / nrm[r] for r in 1:3]
function fields(c)
    out_ = [zeros(length(mz), length(mp)) for _ in 1:3]
    for (a, z) in enumerate(mz), (b, p) in enumerate(mp)
        m = (p, 0.0, z); ρ = p^2 + z^2; B = zeros(3, 3)
        for k in 1:K
            c[k] == 0 && continue
            B .+= c[k] .* permutedims(reshape(collect(SB.mobility_field(lib[k], m)[1]), 3, 3))
        end
        D = (B .+ B') ./ 2; A = (B .- B') ./ 2; mh = collect(m) ./ sqrt(ρ)
        λl = mh' * D * mh; Cm = permutedims(reshape(collect(SB.crossmat(m)), 3, 3))
        out_[1][a, b] = (sum(D[i, i] for i in 1:3) - λl) / 2; out_[2][a, b] = λl; out_[3][a, b] = sum(A .* Cm) / sum(Cm .^ 2)
    end
    return out_
end
fitted = (:ss_x, :nn_x, :ss_z, :nn_z)
# Evaluate cached curves on the common normalization and lag window.
function fwdv(run)
    err = metrics(run.curves, FW[:data].curves, FW[:lagt])
    return [mean([err[k] for k in fitted]), err[:rho], err[:bond]]
end

# calibration diagnostics: score selection, mean mobility, identifiability and coefficients of the reported set
phi_bw = get(ENV, "SPIN_PHI_BW", joinpath(ND, "phi_bandwidth.h5"))
bw = h5read(phi_bw, "/bw"); av = h5read(phi_bw, "/a"); cv = h5read(phi_bw, "/c")
Mt = h5read(phi_bw, "/Mtrue_mean")
h5open(joinpath(OUT, "calib_spin.h5"), "w") do h5
    h5["bandwidth"] = bw; h5["a_rel"] = av ./ Mt[1, 1]; h5["c_rel"] = cv ./ Mt[3, 3]
    h5["stein/labels"] = String.(ST[:labels]); h5["stein/deficit"] = 100 .* (1 .+ ST[:value]); h5["stein/se"] = 100 .* ST[:se]
    h5["libs"] = libs; h5["perlag/tau"] = Float64.(Gen[:perlags]) .* Gen[:dt]
    h5["fit_window"] = [Gen[:fitlags][1], Gen[:fitlags][end]] .* Gen[:dt]
    Sref = Int.(Gen[:Sref]); h5["coef/fields"] = String.(Gen[:fnames][Sref])
    h5["coef/true"] = ctrue[Sref]
    for L in libs
        h5["perlag/$L"] = Float64.(Gen[:etalag][L]); h5["stacked/$L"] = Gen[:refits][L][:etaB]
        h5["coef/$L/c"] = Float64.(Gen[:refits][L][:c][Sref]); h5["coef/$L/se"] = Float64.(Gen[:refits][L][:se][Sref])
        # identifiability and admissibility of every subset along the elimination path of this library
        st = R[L][:steps]
        h5["paths/$L/nfields"] = [length(s[:set]) for s in st]; h5["paths/$L/etaB"] = Float64[s[:etaB] for s in st]
        h5["paths/$L/mineig"] = Float64[s[:mineig] for s in st]; h5["paths/$L/selected"] = R[L][:selected]
    end
end
println("calib_spin.h5 written")

# selection along the elimination paths
h5open(joinpath(OUT, "spin_accuracy.h5"), "w") do h5
    h5["libs"] = libs
    for L in libs
        st = R[L][:steps]; nf = [length(s[:set]) for s in st]; cvm = [mean(s[:cv]) for s in st]
        h5["$L/nfields"] = nf; h5["$L/cv_rel"] = cvm ./ minimum(cvm)
        h5["$L/map_err"] = hcat([Float64.(s[:maperr]) for s in st]...)
        h5["$L/fwd"] = hcat([haskey(gruns, "$L | $n") ? (gruns["$L | $n"].curves !== nothing ? fwdv(gruns["$L | $n"]) : fill(Inf, 3)) : fill(NaN, 3) for n in nf]...)
        h5["$L/selected"] = R[L][:selected]
    end
    rp = Gen[:reported]
    h5["reported/nfields"] = length(rp[:set]); h5["reported/map_err"] = Float64.(rp[:maperr]); h5["reported/fwd"] = fwdv(gruns["reported"])
    h5["phi/map_err"] = maperr(Cmp[:maps]["phi"]); h5["phi/fwd"] = fwdv(gruns["phi"])
    h5["map_err_network"] = maperr(nnmaps)
    h5["fwd_true"] = fwdv(gruns["true"]); h5["fwd_network"] = fwdv(gruns["network"])
    h5["fwd_true_nnscore"] = fwdv(gruns["true"])
    fr = fields(Float64.(rp[:c]))
    h5["mz"] = mz; h5["mp"] = mp; h5["support"] = Int.(sup); h5["norm"] = nrm
    for r in 1:3
        h5["maps/truth/$r"] = truth[r]; h5["maps/basis/$r"] = fr[r]; h5["maps/network/$r"] = nnmaps[r]
    end
    h5["err_basis"] = maperr(fr); h5["err_network"] = maperr(nnmaps)
    @printf("field errors (lambda_perp, lambda_par, c_x): basis %s | network %s\n", join([@sprintf("%.4f", v) for v in maperr(fr)], " "),
        join([@sprintf("%.4f", v) for v in maperr(nnmaps)], " "))
end
println("spin_accuracy.h5 written")

# Simulated correlations on the same observed-variance scale for every model.
h5open(joinpath(OUT, "spin_forward2.h5"), "w") do h5
    h5["t"] = FW[:lagt]
    for k in (:ss_x, :nn_x, :ss_z, :nn_z, :Mz, :rho, :bond, :mz2)
        c0 = observed_scale(FW[:data].curves, k)
        h5["data/$k"] = FW[:data].curves[k] ./ c0; h5["data/$(k)_se"] = FW[:data].se[k] ./ c0
        for (nm, run) in (("phi", gruns["phi"]), ("basis", gruns["reported"]), ("network", gruns["network"]))
            h5["$nm/$k"] = run.curves[k] ./ c0; h5["$nm/$(k)_se"] = run.se[k] ./ c0
        end
    end
end
println("spin_forward2.h5 written")

