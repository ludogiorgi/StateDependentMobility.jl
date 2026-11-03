#!/usr/bin/env julia
# Plot data of the 2D sampling-interval comparison (km_2d.h5): Kramers–Moyal fits and forward runs (km/), and the
# shared-score fixed-basis calibrations (dtstudy/run_dt2d.jl, run_dt2d_forward.jl).
#   julia --project=2D/fixed_basis 2D/fixed_basis/dtstudy/export_km_2d.jl paper_figures/output/export_nn [tag]
using BSON, HDF5, Printf
O = joinpath(@__DIR__, "..", "output"); OUT = abspath(ARGS[1]); mkpath(OUT)
qs = [1, 2, 5, 10, 20, 50]; dts = 0.01 .* qs
TAGS = length(ARGS) >= 2 ? String.(split(ARGS[2], ",")) : ["iscore"]
Rs = [BSON.load(joinpath(O, "dtstudy", "dt2d_$T.bson")) for T in TAGS]
FWDs = [BSON.load(joinpath(O, "dtstudy", "dt2d_$(T)_forward.bson")) for T in TAGS]
R = Dict(:rows => vcat([r[:rows] for r in Rs]...)); FWD = merge(FWDs[1], Dict(:runs => merge([F[:runs] for F in FWDs]...)))
row(key) = R[:rows][findfirst(r -> r.key == key, R[:rows])]
# stationary-moment error: equal-time covariances C_mn(0) of the forward-run statistics on the RMSE scales
Cd0 = FWD[:data].C[1, :, :]; scd = FWD[:data].scale
momerr(C) = sqrt(sum(((C[1, :, :] .- Cd0) ./ scd) .^ 2) / length(Cd0))
dv(r) = any(e -> !isfinite(e) || e > 1e3, r.err)          # diverged simulation: no meaningful statistics
h5open(joinpath(OUT, "km_2d.h5"), "w") do h5
    h5["dt"] = dts; h5["groups"] = String.(FWD[:groups]); h5["floor"] = FWD[:floor]; h5["floorL1"] = FWD[:floorL1]
    KL = "kmfree"       # score-free drift and diffusion libraries
    KR = BSON.load(joinpath(O, "dtstudy", "dt2d_$KL.bson"))[:rows]; KF = BSON.load(joinpath(O, "dtstudy", "dt2d_$(KL)_forward.bson"))[:runs]
    kr(v, q) = KR[findfirst(r -> r.key == "kmlib/$v/q$q", KR)]
    for v in ("raw", "centered", "extrapolated")
        any(r -> r.key == "kmlib/$v/q1", KR) || continue      # the score-free study has no extrapolated variant
        h5["km/$v/eD"] = [kr(v, q).eD for q in qs]; h5["km/$v/eF"] = [kr(v, q).eF for q in qs]
        h5["km/$v/er"] = [kr(v, q).er for q in qs]; h5["km/$v/mineig"] = [kr(v, q).mineig for q in qs]
        h5["km/$v/fwd"] = hcat([(r = KF["kmlib/$v/q$q"]; dv(r) ? fill(Inf, length(r.err)) : r.err) for q in qs]...)
        h5["km/$v/L1"] = [(r = KF["kmlib/$v/q$q"]; dv(r) ? Inf : r.L1) for q in qs]
        h5["km/$v/mom"] = [(r = KF["kmlib/$v/q$q"]; dv(r) ? Inf : momerr(r.C)) for q in qs]
    end
    for sc in ("iscore",), form in ("derivative", "integrated")
        any(r -> r.key == "$sc/$form/q1", R[:rows]) || continue
        rs = [row("$sc/$form/q$q") for q in qs]
        for k in (:eD, :er, :eF, :ecD, :chi2, :mineig)
            h5["fb/$sc/$form/$k"] = [getproperty(r, k) for r in rs]
        end
        runs = [FWD[:runs]["$sc/$form/q$q"] for q in qs]
        h5["fb/$sc/$form/fwd"] = hcat([r.err for r in runs]...); h5["fb/$sc/$form/L1"] = [r.L1 for r in runs]
        h5["fb/$sc/$form/mom"] = [dv(r) ? Inf : momerr(r.C) for r in runs]
    end
    for sc in ("iscore",)
        haskey(FWD[:runs], "ref/$sc") || continue
        r = FWD[:runs]["ref/$sc"]; h5["ref/$sc/fwd"] = r.err; h5["ref/$sc/L1"] = r.L1; h5["ref/$sc/mom"] = momerr(r.C)
    end
    t = BSON.load(joinpath(O, "km", "forward_true.bson"))[:result]; h5["ref/true/fwd"] = t.err; h5["ref/true/L1"] = t.L1
    h5["ref/true/mom"] = momerr(t.C)
    MF = joinpath(O, "dtstudy", "dt2d_moment_floor.bson")      # dt2d_moment_floor.jl
    isfile(MF) && (h5["floorMom"] = BSON.load(MF)[:floorMom])
    # neural mobility calibrated with the conditional-score identity on the subsampled data (run_dt2d_neural.jl)
    NN = get(ENV, "NEURAL2D_BSON", joinpath(O, "dtstudy", "dt2d_neural.bson"))
    if isfile(NN)
        B = BSON.load(NN); rows = Dict(r.q => r for r in B[:rows]); ng = length(FWD[:floor])
        for k in (:eD, :er, :eF)
            h5["nn/$k"] = [haskey(rows, q) ? getproperty(rows[q], k) : NaN for q in qs]
        end
        h5["nn/fwd"] = hcat([haskey(B[:runs], "neural/q$q") ? B[:runs]["neural/q$q"].err : fill(NaN, ng) for q in qs]...)
        h5["nn/L1"] = [haskey(B[:runs], "neural/q$q") ? B[:runs]["neural/q$q"].L1 : NaN for q in qs]
        h5["nn/mom"] = [haskey(B[:runs], "neural/q$q") ? (r = B[:runs]["neural/q$q"]; dv(r) ? Inf : momerr(r.C)) : NaN for q in qs]
    end
end
println("km_2d.h5 written")
