#!/usr/bin/env julia
# Fixed-basis calibration of the soft-spin mobility on the generic onsite library (mobility_library in
# src/generic.jl), for the three future-time libraries (targets, responses q, q + targets), with sparse selection:
# backward elimination by the jackknife t-statistic and the held-out residual over six folds of trajectories with
# the one-standard-error rule. Derivative identity (local cubic, bandwidth `bw` saved steps) or integrated identity.
#   julia --project=SoftSpinLLGChain/fixed_basis --threads auto SoftSpinLLGChain/fixed_basis/run_spin_generic.jl \
#       output/generic/spin_sums_generic_q1.bson output/generic/spin_generic.bson [first_lag last_lag bw [integrated]]
include(joinpath(@__DIR__, "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, Statistics, Printf, LinearAlgebra
const SB = SpinFixedBasis

S = BSON.load(ARGS[1]); outpath = ARGS[2]; mkpath(dirname(outpath))
firstlag = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
lastlag = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 24
const BW = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 1.0
const INTEGRATED = length(ARGS) >= 6 && ARGS[6] == "integrated"
La = S[:La]; Lb = S[:Lb]; counts = S[:counts]; n = S[:n]; N = S[:N]; dt = S[:dt]; lags = S[:lags]
lib = Tuple{Symbol, Symbol}[Tuple(f) for f in S[:lib]]; K = length(lib); Gn = K + 1
fnames = SB.mobility_field_name.(lib)
ntraj = length(n); meta = S[:meta]; Θ = meta["Theta"]
Cmp = BSON.load(get(ENV, "SPIN_REFERENCE", joinpath(@__DIR__, "output", "spin_reference.bson")))
report = IOBuffer()
out(a...) = (println(a...); println(report, a...))
outf(fmt, a...) = (s = Printf.format(Printf.Format(fmt), a...); print(s); print(report, s))
out("Generic mobility library (", K, " fields); lags ", firstlag, "..", lastlag, " (t <= ", round(lastlag * dt; digits=4),
    "), ", INTEGRATED ? "integrated identity" : "local-polynomial bandwidth $BW saved steps")

# true mobility in the library: c0 I + c⊥ (ρ I − m m^T) + c∥ m m^T + c× [m]×
ctrue = zeros(K); fi(nm) = findfirst(==(nm), fnames)
c0, cp, cl, cx = Θ * meta["eps"], Θ * meta["alpha_perp"], Θ * meta["alpha_parallel"], -meta["gamma"] * Θ
ctrue[fi("I")] = c0; ctrue[fi("rho I")] = cp; ctrue[fi("m m^T")] = cl - cp; ctrue[fi("[m]x")] = cx

const TR = 3     # r ∈ (0, +1, −1) stored in La[:, :, :, 1:3]
function means(k)
    cnt = reshape(sum(counts[:, k]; dims=2), :); ntot = sum(n[k])
    μR = dropdims(mean(reshape(sum(S[:rsum][:, k]; dims=2) ./ ntot, N, 3, Gn); dims=1); dims=1)   # [d, g]
    Lam = dropdims(sum(La[:, :, :, :, k]; dims=5); dims=5) ./ (N .* cnt)
    Lbm = dropdims(sum(Lb[:, :, :, k]; dims=4); dims=4) ./ (N .* cnt)
    Lac = [Lam[ℓ, c, g, r] - μR[c, 1] * μR[c, g] for ℓ in axes(Lam, 1), c in 1:3, g in 1:Gn, r in 1:TR]
    Lbc = [Lbm[ℓ, j, g] - sum(μR[d, j] * μR[d, g] for d in 1:3) for ℓ in axes(Lbm, 1), j in 1:Gn, g in 1:Gn]
    return (Lac=Lac, Lbc=Lbc)
end
function lp_weights(target; degree=3, bw=BW, cutoff=4.0)
    v = (lags .- target) ./ bw
    sel = findall(abs.(v) .<= cutoff)
    Kw = exp.(-v[sel] .^ 2 ./ 2)
    X = hcat([v[sel] .^ q ./ factorial(q) for q in 0:degree]...)
    w = zeros(length(lags))
    w[sel] .= ((X' * Diagonal(Kw) * X) \ (X' * Diagonal(Kw)))[2, :] ./ (bw * dt)
    return w
end
fitlags = collect(firstlag:lastlag); PERLAGS = collect(1:min(48, lags[end] - 4))
lagidx(ℓ) = findfirst(==(ℓ), lags)
Wd = Dict(ℓ => lp_weights(ℓ) for ℓ in unique(vcat(fitlags, PERLAGS)))
const TROWS = [(c, r) for c in 1:3 for r in 1:TR]
blockB(m, li) = ([m.Lac[li, c, 1 + k, r] for (c, r) in TROWS, k in 1:K], [m.Lbc[li, 1 + j, 1 + k] for j in 1:K, k in 1:K])
blockC(m, li) = ([m.Lac[li, c, 1, r] for (c, r) in TROWS], [m.Lbc[li, 1 + j, 1] for j in 1:K])
quadw(ℓ) = ℓ == 1 ? [(0, 9 / 24), (1, 19 / 24), (2, -5 / 24), (3, 1 / 24)] :
                    [(ℓ - 2, -1 / 24), (ℓ - 1, 13 / 24), (ℓ, 13 / 24), (ℓ + 1, -1 / 24)]
function lag_rows(m, ℓ)
    if INTEGRATED
        Bs = [(w, blockB(m, lagidx(q))) for (q, w) in quadw(ℓ)]
        BT = dt .* sum(w .* b[1] for (w, b) in Bs); BQ = dt .* sum(w .* b[2] for (w, b) in Bs)
        C1 = blockC(m, lagidx(ℓ)); C0 = blockC(m, lagidx(ℓ - 1))
        return (BT=BT, yT=C1[1] .- C0[1], BQ=BQ, yQ=C1[2] .- C0[2])
    end
    w = Wd[ℓ]; BT, BQ = blockB(m, lagidx(ℓ))
    qs = [q for q in eachindex(lags) if w[q] != 0]
    Cs = [blockC(m, q) for q in qs]
    return (BT=BT, yT=sum(w[q] .* C[1] for (q, C) in zip(qs, Cs)), BQ=BQ, yQ=sum(w[q] .* C[2] for (q, C) in zip(qs, Cs)))
end
const LIBS = ["targets", "q", "q + targets"]
function analyze(k)
    m = means(k)
    rows = Dict(ℓ => lag_rows(m, ℓ) for ℓ in unique(vcat(fitlags, PERLAGS)))
    lib_ = Dict{String, Any}()
    fr = [rows[ℓ] for ℓ in fitlags]
    lib_["targets"] = (vcat([r.BT for r in fr]...), vcat([r.yT for r in fr]...))
    lib_["q"] = (vcat([r.BQ for r in fr]...), vcat([r.yQ for r in fr]...))
    lib_["q + targets"] = (vcat(lib_["q"][1], lib_["targets"][1]), vcat(lib_["q"][2], lib_["targets"][2]))
    pr = [rows[ℓ] for ℓ in PERLAGS]
    perlag = Dict("targets" => [(r.BT, r.yT) for r in pr], "q" => [(r.BQ, r.yQ) for r in pr],
                  "q + targets" => [(vcat(r.BQ, r.BT), vcat(r.yQ, r.yT)) for r in pr])
    return (lib=lib_, perlag=perlag, G=m.Lbc[lagidx(0), 2:end, 2:end])
end

println("full sample, ", ntraj, " jackknife replicates and 6 folds...")
F = analyze(collect(1:ntraj))
J = Vector{Any}(undef, ntraj)
Threads.@threads for k in 1:ntraj
    J[k] = analyze(setdiff(1:ntraj, k))
end
folds = [collect(f:6:ntraj) for f in 1:6]
Ftr = Vector{Any}(undef, 6); Fte = Vector{Any}(undef, 6)
Threads.@threads for f in 1:6
    Ftr[f] = analyze(setdiff(1:ntraj, folds[f])); Fte[f] = analyze(folds[f])
end
jvar(reps) = (ntraj - 1) / ntraj .* sum(r -> (r .- sum(reps) ./ ntraj) .^ 2, reps)
jop(reps) = (rb = sum(reps) ./ ntraj; sqrt((ntraj - 1) / ntraj * sum(r -> opnorm(r .- rb)^2, reps)))
wls(B, y, w) = (Bw = B .* sqrt.(w); (Bw' * Bw) \ (Bw' * (y .* sqrt.(w))))
cert(B, Br, w) = size(B, 1) < size(B, 2) ? Inf : (Rinv = inv(qr(B .* sqrt.(w)).R); jop([(b .* sqrt.(w)) * Rinv for b in Br]))
function gram_cert(cols)
    Gf = F.G[cols, cols]; Dn = Diagonal(1 ./ sqrt.(abs.(diag(Gf))))
    Gih = inv(sqrt(Symmetric(Dn * Gf * Dn)))
    return (λ=eigvals(Symmetric(Dn * Gf * Dn)), η=jop([Gih * (Dn * j.G[cols, cols] * Dn) * Gih for j in J]))
end

# local fields on the (m_z, m_⊥) grid: λ∥ = m̂ᵀ D m̂, λ⊥ = (tr D − λ∥)/2, c× = (A : [m]×)/‖[m]×‖²
mz = Cmp[:mz]; mp = Cmp[:mp]; Wt = Cmp[:weights]; sup = Cmp[:support]; truth = Cmp[:maps]["truth"]
function local_fields(c)
    out_ = [zeros(length(mz), length(mp)) for _ in 1:3]; mineig = Inf
    for (a, z) in enumerate(mz), (b, p) in enumerate(mp)
        m = (p, 0.0, z); ρ = p^2 + z^2
        B = zeros(3, 3)
        for k in 1:K
            c[k] == 0 && continue
            Fk = SB.mobility_field(lib[k], m)[1]
            B .+= c[k] .* permutedims(reshape(collect(Fk), 3, 3))
        end
        D = (B .+ B') ./ 2; A = (B .- B') ./ 2
        mh = collect(m) ./ sqrt(ρ)
        λl = dot(mh, D * mh); λp = (tr(D) - λl) / 2
        Cm = permutedims(reshape(collect(SB.crossmat(m)), 3, 3))
        out_[1][a, b] = λp; out_[2][a, b] = λl; out_[3][a, b] = sum(A .* Cm) / sum(Cm .^ 2)
        sup[a, b] && (mineig = min(mineig, minimum(eigvals(Symmetric(D)))))
    end
    return out_, mineig
end
wm(v) = sum(Wt .* ifelse.(isfinite.(v), v, 0.0))
maperr(maps) = [sqrt(wm((maps[r] .- truth[r]) .^ 2) / wm(truth[r] .^ 2)) for r in 1:3]

res = Dict{String, Any}()
for lib_name in LIBS
    B, y = F.lib[lib_name]; Br = [j.lib[lib_name][1] for j in J]; yr = [j.lib[lib_name][2] for j in J]
    v = jvar(yr)
    if lib_name == "q + targets"
        nq = K * length(fitlags)
        flo = vcat(fill(1e-2 * median(v[1:nq]), nq), fill(1e-2 * median(v[nq+1:end]), length(v) - nq))
    else
        flo = fill(1e-2 * median(v), length(v))
    end
    w = 1 ./ max.(v, flo)
    out("\nlibrary ", lib_name, ": ", length(y), " equations")
    steps = Any[]; Sset = collect(1:K)
    while !isempty(Sset)
        c = wls(B[:, Sset], y, w)
        cr = [wls(b[:, Sset], yy, w) for (b, yy) in zip(Br, yr)]
        se = sqrt.(jvar(cr))
        χ2 = sum(w .* (y .- B[:, Sset] * c) .^ 2) / (length(y) - length(Sset))
        ηB = cert(B[:, Sset], [b[:, Sset] for b in Br], w)
        cv = [begin
                  ct = wls(Ftr[f].lib[lib_name][1][:, Sset], Ftr[f].lib[lib_name][2], w)
                  mean(w .* (Fte[f].lib[lib_name][2] .- Fte[f].lib[lib_name][1][:, Sset] * ct) .^ 2)
              end for f in 1:6]
        cfull = zeros(K); cfull[Sset] .= c; sefull = zeros(K); sefull[Sset] .= se
        maps, mineig = local_fields(cfull)
        me = maperr(maps)
        push!(steps, (set=copy(Sset), c=cfull, se=sefull, chi2=χ2, etaB=ηB, cv=cv, maperr=me, mineig=mineig))
        outf("  %2d fields  chi2 %10.3f  eta_B %.4f  held-out %.4e  maps %.4f %.4f %.4f  min eig D %+.4f\n",
             length(Sset), χ2, ηB, mean(cv), me..., mineig)
        length(Sset) == 1 && break
        deleteat!(Sset, argmin(abs.(c) ./ se))
    end
    cvm = [mean(s.cv) for s in steps]; jb = argmin(cvm)
    dse = [std(s.cv .- steps[jb].cv) / sqrt(6) for s in steps]
    jsel = findlast(j -> cvm[j] <= cvm[jb] + dse[j], eachindex(steps))
    s = steps[jsel]
    out("  selected: ", length(s.set), " fields: ", join([@sprintf("%s %.5f(%.5f)", fnames[k], s.c[k], s.se[k]) for k in s.set], ", "))
    out("  true:      ", join([@sprintf("%s %.5f", fnames[k], ctrue[k]) for k in findall(!iszero, ctrue)], ", "))
    res[lib_name] = (steps=steps, selected=jsel, w=w, dse=dse)
end
# reported calibration: fields selected on the response library, coefficients refitted on responses and targets
# SPIN_FIXED_SET=<bson of a previous run> refits the field set selected there (sampling-interval study)
Sref = haskey(ENV, "SPIN_FIXED_SET") ? Int.(BSON.load(ENV["SPIN_FIXED_SET"])[:Sref]) : sort(res["q"].steps[res["q"].selected].set)
let lib_name = "q + targets", w = res["q + targets"].w
    B, y = F.lib[lib_name]; Br = [j.lib[lib_name][1] for j in J]; yr = [j.lib[lib_name][2] for j in J]
    c = wls(B[:, Sref], y, w); cr = [wls(b[:, Sref], yy, w) for (b, yy) in zip(Br, yr)]; se = sqrt.(jvar(cr))
    χ2 = sum(w .* (y .- B[:, Sref] * c) .^ 2) / (length(y) - length(Sref))
    ηB = cert(B[:, Sref], [b[:, Sref] for b in Br], w)
    cfull = zeros(K); cfull[Sref] .= c; sefull = zeros(K); sefull[Sref] .= se
    maps, mineig = local_fields(cfull); me = maperr(maps)
    global reported = (set=Sref, c=cfull, se=sefull, chi2=χ2, etaB=ηB, maperr=me, mineig=mineig)
    out(haskey(ENV, "SPIN_FIXED_SET") ? "\nreported calibration (field set of the native interval, refitted on q + targets): " :
        "\nreported calibration (fields selected on q, refitted on q + targets): ",
        join([@sprintf("%s %.5f(%.5f)", fnames[k], cfull[k], sefull[k]) for k in Sref], ", "))
    outf("  chi2 %.3f  eta_B %.4f  maps %.4f %.4f %.4f  min eig D %+.4f\n", χ2, ηB, me..., mineig)
end
# the reported set fitted with each library alone (identifiability and coefficients for the calibration figure)
refits = Dict{String, Any}()
for lib_name in LIBS
    B, y = F.lib[lib_name]; Br = [j.lib[lib_name][1] for j in J]; yr = [j.lib[lib_name][2] for j in J]; w = res[lib_name].w
    c = wls(B[:, Sref], y, w); se = sqrt.(jvar([wls(b[:, Sref], yy, w) for (b, yy) in zip(Br, yr)]))
    cfull = zeros(K); cfull[Sref] .= c; sefull = zeros(K); sefull[Sref] .= se
    refits[lib_name] = (c=cfull, se=sefull, etaB=cert(B[:, Sref], [b[:, Sref] for b in Br], w))
    outf("  reported set with %-12s eta_B %.4f\n", lib_name, refits[lib_name].etaB)
end
# identifiability of the reported set under each library, per lag
etalag = Dict{String, Any}()
for lib_name in LIBS
    etalag[lib_name] = [begin
        Bl, yl = F.perlag[lib_name][j]; Brl = [jj.perlag[lib_name][j][1] for jj in J]; yrl = [jj.perlag[lib_name][j][2] for jj in J]
        v = jvar(yrl); wl = 1 ./ max.(v, 1e-2 * median(v))
        cert(Bl[:, Sref], [b[:, Sref] for b in Brl], wl)
    end for j in eachindex(PERLAGS)]
end
gsel = gram_cert(Sref); gfull = gram_cert(collect(1:K))
out(@sprintf("\nGram of the selected set: eta_G = %.4f, eigenvalues %s;  full library: eta_G = %.4f, min eigenvalue %.2e",
             gsel.η, string(round.(gsel.λ; sigdigits=3)), gfull.η, minimum(gfull.λ)))
BSON.bson(outpath, Dict(:res => res, :reported => reported, :refits => refits, :lib => lib, :fnames => fnames, :ctrue => ctrue, :fitlags => fitlags,
    :perlags => PERLAGS, :etalag => etalag, :Sref => Sref, :gram_sel => gsel, :gram_full => gfull, :dt => dt,
    :bw => BW, :integrated => INTEGRATED, :libs => LIBS))
write(replace(outpath, ".bson" => "_report.txt"), String(take!(report)))
println("saved ", outpath)
