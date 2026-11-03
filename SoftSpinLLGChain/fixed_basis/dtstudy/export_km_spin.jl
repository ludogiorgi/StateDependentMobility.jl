#!/usr/bin/env julia
# Plot data of the soft-spin sampling-interval comparison (km_spin.h5): Kramers–Moyal fits and forward runs (km/),
# and the shared-score fixed-basis and neural calibrations.
#   julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/dtstudy/export_km_spin.jl paper_figures/output/export_nn [tag]
include(joinpath(@__DIR__, "..", "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, HDF5, Printf, Statistics
include(joinpath(@__DIR__, "..", "src", "spin_final_stats.jl"))
O = joinpath(@__DIR__, "..", "output"); OUT = abspath(ARGS[1]); mkpath(OUT)
qs = [1, 2, 4, 8, 16]; dts = 0.0365 .* qs
FW = BSON.load(get(ENV, "SPIN_FW_DATA", joinpath(O, "fine", "spin_forward_data.bson"))); dd = FW[:dens]["data"]
const FKEYS = [:ss_x, :nn_x, :ss_z, :nn_z, :Mz, :rho, :bond, :mz2]
const DKEYS = [:r, :z, :x, :bond, :zp]
"""Integrated absolute density difference (bin widths included), as in the KM report."""
const DENS_SYM = get(ENV, "SPIN_DENS_SYM", "0") == "1"   # symmetrize in m_z (m -> -m symmetry): removes the branch imbalance of finite runs
zsym(H) = DENS_SYM ? (H .+ reverse(H; dims=1)) ./ 2 : H
function densL1(dm, k)
    k == :zp && return sum(abs.(zsym(dm[:zp]) .- zsym(dd[:zp]))) * step(D2_EDGES.z) * step(D2_EDGES.p)
    return sum(abs.(dm[k] .- dd[k])) * step(DENS_EDGES[k])
end
"""Drift error stored by spin_neural.py evaluate (JSON report attribute)."""
JSON_eF(f) = (m = match(r"\"e_F\": ([0-9.eE+-]+)", h5readattr(f, "/")["report"]); m === nothing ? NaN : parse(Float64, m[1]))
fwdvec(r) = r === nothing || r.curves === nothing ? fill(Inf, length(FKEYS)) : [r.err[k] for k in FKEYS]
densvec(r) = r === nothing || r.dens === nothing ? fill(Inf, length(DKEYS)) : [densL1(r.dens, k) for k in DKEYS]
h5open(joinpath(OUT, "km_spin.h5"), "w") do h5
    h5["dt"] = dts; h5["fkeys"] = String.(FKEYS); h5["dkeys"] = String.(DKEYS); h5["floor"] = [FW[:floor][k] for k in FKEYS]
    # sampling level of the density errors (dtstudy/spin_density_floor.jl, with the same SPIN_DENS_SYM)
    DF = get(ENV, "SPIN_DENS_FLOOR", joinpath(O, get(ENV, "OUTSUB", "fine"), "spin_density_floor.bson"))
    if isfile(DF)
        B = BSON.load(DF); B[:sym] == DENS_SYM || error("density floor computed with SPIN_DENS_SYM = $(B[:sym])")
        h5["floorDens"] = [B[:floorDens][k] for k in DKEYS]
    end
    KL = "km_free"       # score-free drift and diffusion fits
    KS = get(ENV, "KM_SUB", "fine")
    KR = BSON.load(joinpath(O, KS, "spin_$KL.bson"))[:rows]
    kf = joinpath(O, KS, "spin_forward_$KL.bson")
    KE = isfile(kf) ? BSON.load(kf) : Dict(:runs => Dict{String, Any}(), :dens => Dict{String, Any}())
    kr(v, q) = KR[findfirst(r -> r.score == "kmlib/$v" && r.q == q, KR)]
    kw(v, q) = (nm = "kmlib/$v/q$q"; haskey(KE[:runs], nm) ? (r = KE[:runs][nm]; (curves=r.curves, err=r.err,
                dens=(r.curves === nothing ? nothing : KE[:dens][nm]))) : nothing)
    for v in ("raw", "centered", "extrapolated")
        any(r -> r.score == "kmlib/$v", KR) || continue      # the score-free fits have no extrapolated variant
        h5["km/$v/eperp"] = [kr(v, q).maperr[1] for q in qs]; h5["km/$v/epar"] = [kr(v, q).maperr[2] for q in qs]
        h5["km/$v/ecross"] = [kr(v, q).maperr[3] for q in qs]; h5["km/$v/eF"] = [kr(v, q).eF for q in qs]
        h5["km/$v/mineig"] = [kr(v, q).mineig for q in qs]
        runs = [kw(v, q) for q in qs]
        h5["km/$v/fwd"] = hcat([r === nothing ? fill(NaN, length(FKEYS)) : fwdvec(r) for r in runs]...)
        h5["km/$v/dens"] = hcat([r === nothing ? fill(NaN, length(DKEYS)) : densvec(r) for r in runs]...)
    end
    # Shared stationary energy score: fits of run_spin_dt_iscore.jl and
    # GPU forward runs (scores/forward_spin_torch.py) evaluated by run_spin_nn_forward_eval.jl
    SUB = get(ENV, "OUTSUB", "fine")
    fi = get(ENV, "SPIN_DT_FILE", joinpath(O, SUB, "spin_dt_w3_sw.bson"))
    ff = get(ENV, "SPIN_FWD_EVAL", joinpath(O, SUB, "spin_forward_all_sw.bson"))
    fkey(form, q) = "iscore/$form/q$q"
    if isfile(fi)
        R = BSON.load(fi)[:rows]
        EV = isfile(ff) ? BSON.load(ff) : Dict(:runs => Dict{String, Any}(), :dens => Dict{String, Any}())
        withdens(nm) = haskey(EV[:runs], nm) ? (r = EV[:runs][nm]; (curves=r.curves, err=r.err,
            dens=(r.curves === nothing ? nothing : EV[:dens][nm]))) : nothing
        for form in (:derivative, :integrated)
            any(r -> r.form == form, R) || continue
            rs = [R[findfirst(r -> r.q == q && r.form == form, R)] for q in qs]
            pre = "fb/iscore/$form"
            h5["$pre/eperp"] = [r.maperr[1] for r in rs]; h5["$pre/epar"] = [r.maperr[2] for r in rs]
            h5["$pre/ecross"] = [r.maperr[3] for r in rs]; h5["$pre/eF"] = [r.eF for r in rs]
            h5["$pre/ecoef"] = [r.ecoef for r in rs]; h5["$pre/chi2"] = [r.chi2 for r in rs]
            h5["$pre/mineig"] = [r.mineig for r in rs]
            runs = [withdens(fkey(form, q)) for q in qs]
            if any(!isnothing, runs)
                h5["$pre/fwd"] = hcat(fwdvec.(runs)...); h5["$pre/dens"] = hcat(densvec.(runs)...)
            else                                   # forward runs not available yet
                h5["$pre/fwd"] = fill(NaN, length(FKEYS), length(qs)); h5["$pre/dens"] = fill(NaN, length(DKEYS), length(qs))
            end
        end
        rt = withdens("true/iscore"); rt === nothing || (h5["ref/iscore/fwd"] = fwdvec(rt); h5["ref/iscore/dens"] = densvec(rt))
        # intervals calibrated on the spin-length and collective-magnetization equations (SPIN_ALT_Q, e.g. "16")
        altq = parse.(Int, filter(!isempty, split(get(ENV, "SPIN_ALT_Q", ""), ",")))
        h5["fb/iscore/integrated/alt"] = [q in altq ? 1 : 0 for q in qs]
    end
    # Exact-mobility forward control on the shared stationary score.
    EVr = isfile(ff) ? BSON.load(ff) : Dict(:runs => Dict{String, Any}(), :dens => Dict{String, Any}())
    nm = get(ENV, "SPIN_REF_TRUE", "true/iscore")
    if haskey(EVr[:runs], nm)
        t = (curves=EVr[:runs][nm].curves, err=EVr[:runs][nm].err, dens=EVr[:dens][nm])
        h5["ref/true/fwd"] = fwdvec(t); h5["ref/true/dens"] = densvec(t)
    else
        h5["ref/true/fwd"] = fill(NaN, length(FKEYS)); h5["ref/true/dens"] = fill(NaN, length(DKEYS))
    end
    # neural mobility calibrated with the conditional-score identity at each sampling interval (scores/spin_neural.py):
    # field errors on the weights and true maps of spin_reference.bson, drift error, and forward runs evaluated by
    # run_spin_nn_forward_eval.jl as neural/q<q>/iscore
    NN = get(ENV, "SPIN_NEURAL_DIR", joinpath(@__DIR__, "..", "..", "..", "scores", "output", "sampling_spin"))
    evals = [begin f = joinpath(NN, "q$q", "main", "selected_eval.h5"); isfile(f) ? f : nothing end for q in qs]
    if any(!isnothing, evals)
        Cmp = BSON.load(get(ENV, "SPIN_REFERENCE", joinpath(O, "spin_reference.bson"))); Wt = Cmp[:weights]; truth = Cmp[:maps]["truth"]
        wm(v) = sum(Wt .* ifelse.(isfinite.(v), v, 0.0))
        maperr(maps) = [sqrt(wm((maps[r] .- truth[r]) .^ 2)) / sqrt(wm(truth[r] .^ 2)) for r in 1:3]
        errs = [f === nothing ? fill(NaN, 3) :
                maperr([permutedims(h5read(f, "/maps/nn/$m")) for m in ("lambda_perp", "lambda_par", "c_x")]) for f in evals]
        h5["nn/eperp"] = [e[1] for e in errs]; h5["nn/epar"] = [e[2] for e in errs]; h5["nn/ecross"] = [e[3] for e in errs]
        h5["nn/eF"] = [f === nothing ? NaN : JSON_eF(f) for f in evals]
        EVn = isfile(ff) ? BSON.load(ff) : Dict(:runs => Dict{String, Any}(), :dens => Dict{String, Any}())
        wd(nm) = haskey(EVn[:runs], nm) ? (r = EVn[:runs][nm]; (curves=r.curves, err=r.err,
            dens=(r.curves === nothing ? nothing : EVn[:dens][nm]))) : nothing
        runs = [wd(q == 1 && !haskey(EVn[:runs], "neural/q1/iscore") ? "network/iscore" : "neural/q$q/iscore") for q in qs]   # q = 1: the Sec. 3.3 model
        h5["nn/fwd"] = hcat([r === nothing ? fill(NaN, length(FKEYS)) : fwdvec(r) for r in runs]...)
        h5["nn/dens"] = hcat([r === nothing ? fill(NaN, length(DKEYS)) : densvec(r) for r in runs]...)
        for (q, e) in zip(qs, errs); @printf("neural q=%2d: e_perp %.4f e_par %.4f e_x %.4f\n", q, e...); end
    end
end
println("km_spin.h5 written")
