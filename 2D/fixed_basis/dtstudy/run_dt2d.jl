#!/usr/bin/env julia
# Sampling-interval study of the 2D fixed-basis calibration: the selected (2,2) basis fitted on the data subsampled
# to Δt = 0.01 q, with the derivative and integrated identities and the stationary scores named in the fourth
# argument. For "iscore" the score is the local energy network of the full record, the same at every q.
#   julia --project=2D/fixed_basis -t 8 2D/fixed_basis/dtstudy/run_dt2d.jl output/dtstudy/dt2d.bson [tmax] [phi] [scores] [forms]
include(joinpath(@__DIR__, "dt2d_fit.jl"))
outpath = ARGS[1]
const TMAXF = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1.0
const PHI = length(ARGS) >= 3 ? Symbol(ARGS[3]) : :slope
const QS = (1, 2, 5, 10, 20, 50)
const SCS = length(ARGS) >= 4 ? String.(split(ARGS[4], ",")) : ["iscore"]
const FORMS = length(ARGS) >= 5 ? Symbol.(split(ARGS[5], ",")) : [:integrated]
rows = Any[]
for sk in SCS
    E0 = setup(sk); T = truth(E0)
    for q in QS, form in FORMS
        E = sk == "iscore" ? merge(E0, (score=iscore_q(q),)) : E0
        S = FB.eval_score(E.score, E.Ssub)
        dt = 0.01q; lb = fitlags(dt, TMAXF)
        t = @elapsed begin
            G, _ = sums(E, q, form, lb)
            r = calibrate(E, G, dt, form, lb; phi=PHI)
        end
        f = FB.mobility_fields(E.Ssub, E.st, E.means, E.dirs[E.ks], r.c, r.Φ); e = errors(E, T, f, S)
        mineig = minimum(FB.min_eig_2x2.(f.d11, f.d12, f.d22))
        push!(rows, (key="$sk/$form/q$q", score=sk, q=q, dt=dt, form=form, Φ=r.Φ, c=r.c, se=r.se, ks=E.ks, chi2=r.chi2,
                     nlags=r.nlags, eD=e.eD, er=e.er, eF=e.eF, ecD=e.ecD, cD=e.cD, cDtrue=e.cDtrue, mineig=mineig))
        @printf("%-8s q=%2d dt=%.2f %-10s nl %2d | eD %.4f er %.4f eF %.4f ecD %.4f chi2 %7.2f mineig %+.4f (%.0f s)\n",
                sk, q, dt, form, r.nlags, e.eD, e.er, e.eF, e.ecD, r.chi2, mineig, t); flush(stdout)
    end
end
BSON.bson(outpath, Dict(:rows => rows, :tmax => TMAXF, :phi => PHI))
println("saved ", outpath)
