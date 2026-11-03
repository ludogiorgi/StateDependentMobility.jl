#!/usr/bin/env julia
# Plot data of the final Sec. 3.2 figures (identifiability, accuracy of the three calibrations, forward
# validation) for paper_figures/make_figures_fb.py.
#   julia --project=2D/fixed_basis --threads 18 2D/fixed_basis/export_nn_final_2d.jl paper_figures/output/export_fb
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, HDF5, Statistics, Printf, LinearAlgebra, Random, Flux
const FB = FixedBasis2D
include(joinpath(@__DIR__, "src", "forward_metrics.jl"))
BLAS.set_num_threads(8)
O = joinpath(@__DIR__, "output"); OUT = abspath(ARGS[1])
ND = get(ENV, "SCORE_DIR", joinpath(O, "iscore_fig"))
R1 = BSON.load(joinpath(ND, "results.bson")); G1 = BSON.load(joinpath(ND, "gridsums.bson"))[:G]
FW = BSON.load(joinpath(ND, "forward_nn.bson")); runs = FW[:runs]
RMSE = BSON.load(joinpath(ND, "forward_rmse.bson"))
forward_error(key) = RMSE[:errors][key]
st = R1[:st]; means = R1[:means]; dirs = R1[:dirs]; Φ = R1[:Phi]; PDs = R1[:PDs]; PRs = R1[:PRs]
LIB = (:quad, :TQ)
_, states, meta = load_states(joinpath(O, "data", "sim_alpha3.h5"))
start = burnin_start_index(size(states, 1), 0.1)
F1 = FB.RefField(meta, R1[:refgrid_assess]...)

# reference fields and error norms (as in run_grid_analyze.jl)
Xall = reshape(permutedims(states[start:end, :, :], (1, 3, 2)), :, 2)
Ssub = Xall[rand(MersenneTwister(7), 1:size(Xall, 1), 400_000), :]
d11r, d12r, d22r = FB.dref_entries(Ssub, meta); rref = FB.ref_r(F1, Ssub)
nD = sqrt(mean((d11r .- mean(d11r)) .^ 2 .+ 2 .* (d12r .- mean(d12r)) .^ 2 .+ (d22r .- mean(d22r)) .^ 2))
field_err(f) = (sqrt(mean((f.d11 .- d11r) .^ 2 .+ 2 .* (f.d12 .- d12r) .^ 2 .+ (f.d22 .- d22r) .^ 2)) / nD,
                sqrt(mean((f.r .- rref) .^ 2)) / std(rref))
md = BSON.load(get(ENV, "NEURAL_MODEL", joinpath(@__DIR__, "..", "output", "neural_iscore", "runs", "run_001", "data", "mobility_model.bson")))
nnet = md[:host_model]; μin = Float64.(vec(md[:input_mean])); σin = Float64.(vec(md[:input_scale]))
softplus(z) = log1p(exp(-abs(z))) + max(z, 0)
function nn_fields(P::Matrix{Float64})
    raw = Float64.(nnet(Float32.(permutedims((P .- μin') ./ σin'))))
    l11 = softplus.(raw[1, :]); l21 = raw[2, :]; l22 = softplus.(raw[3, :]); a12 = raw[4, :]
    return (d11=l11 .^ 2 .+ 1e-5, d12=l11 .* l21, d22=l21 .^ 2 .+ l22 .^ 2 .+ 1e-5, r=.-a12)
end
nnD, nnr = field_err(nn_fields(Ssub))

# jackknife errors of the field errors of the stationary-score basis (replicates of c and Φ)
ntraj = length(G1.N0); allidx = collect(1:ntraj)
ΦJ = [FB.grid_primitives(G1, setdiff(allidx, i), 0.01).Φ for i in 1:ntraj]
res(PD, PR) = R1[:results][(LIB, PD, PR)]
function err_se(PR)
    r = res(2, PR); isempty(r[:ks]) && return (NaN, NaN)
    e = [field_err(FB.mobility_fields(Ssub, st, means, dirs[r[:ks]], r[:cJ][i], ΦJ[i])) for i in 1:ntraj]
    return FB.jackknife_se(r[:errD], first.(e)), FB.jackknife_se(r[:errr], last.(e))
end
seS = [err_se(PR) for PR in PRs]

h5open(joinpath(OUT, "accuracy_2d.h5"), "w") do h5
    h5["PD"] = collect(PDs); h5["PR"] = collect(PRs); h5["selected"] = [2, 2]
    # selection: held-out residual of the response equations (results_qonly.bson, run_grid_analyze.jl with
    # GRID_QONLY=1) when available, otherwise of all equations of the libraries
    qf = joinpath(ND, "results_qonly.bson")
    rsel = isfile(qf) ? (Rq = BSON.load(qf); (PD, PR) -> Rq[:results][((:quad, :Q), PD, PR)]) : res
    best = minimum(mean(rsel(a, b)[:cv]) for a in PDs, b in PRs if rsel(a, b)[:etaB] < 1)
    grid(f) = [f(PD, PR) for PD in PDs, PR in PRs]
    h5["cv_rel"] = grid((a, b) -> mean(rsel(a, b)[:cv]) / best)
    h5["cv_rel_se"] = grid((a, b) -> std(rsel(a, b)[:cv] ./ best) / sqrt(length(rsel(a, b)[:cv])))
    h5["etaB"] = grid((a, b) -> rsel(a, b)[:etaB])
    h5["selection_library"] = isfile(qf) ? "responses" : "targets+responses"
    # along P_D = 2
    h5["basisS/etaB"] = [res(2, b)[:etaB] for b in PRs]
    h5["basisS/errD"] = [res(2, b)[:errD] for b in PRs]; h5["basisS/errD_se"] = first.(seS)
    h5["basisS/errr"] = [res(2, b)[:errr] for b in PRs]; h5["basisS/errr_se"] = last.(seS)
    h5["basisS/K"] = [res(2, b)[:K] for b in PRs]
    h5["network/errD"] = nnD; h5["network/errr"] = nnr
    h5["repR"] = [R1[:repR][p] for p in PRs]
    # Forward RMSE (groups: targets, quadratic tests, quartic, r2 ACF).
    fw(key) = haskey(runs, key) ? forward_error(key) : fill(NaN, 4)
    h5["fwd/basisS"] = hcat([fw("basisS/$b") for b in PRs]...)      # (group, PR)
    for k in ("network", "ref/denoising", "phi/denoising")
        h5["fwd/" * replace(k, "/" => "_")] = fw(k)
    end
    # Both reference entries contain the shared stationary energy score.
    h5["fwd/ref_implicit"] = fw("ref/denoising"); h5["fwd/phi_implicit"] = fw("phi/denoising")
    # coefficients of the selected basis against the exact coefficients of D_ref (symmetric directions)
    r = res(2, 2); js = [j for (j, k) in enumerate(r[:ks]) if dirs[k].dir != 4]
    h5["coef/fit"] = r[:c][js]; h5["coef/se"] = r[:cSE][js]; h5["coef/exact"] = R1[:csym_ref][r[:ks][js]]
    # absolute forward errors and density L1 for the appendix table
    for k in ("network", "ref/denoising", "phi/denoising", "basisS/2")
        h5["abs/" * replace(k, "/" => "_")] = vcat(forward_error(k), runs[k].L1)
    end
end
println("accuracy_2d.h5 written")

# fields on the manuscript grid: D11, D12, D22, r of the reference and the three calibrations
src = joinpath(OUT, "affine2d_mobility.h5")
xg = h5read(src, "/x"); yg = h5read(src, "/y"); sup = h5read(src, "/support")
P = hcat(vec([x for x in xg, y in yg]), vec([y for x in xg, y in yg]))
rs(v) = reshape(v, length(xg), length(yg))
ref = (d11=FB.dref_entries(P, meta)[1], d12=FB.dref_entries(P, meta)[2], d22=FB.dref_entries(P, meta)[3], r=FB.ref_r(F1, P))
rS = res(2, 2); fS = FB.mobility_fields(P, st, means, dirs[rS[:ks]], rS[:c], Φ)
fN = nn_fields(P)
h5open(joinpath(OUT, "fields_2d.h5"), "w") do h5
    h5["x"] = xg; h5["y"] = yg; h5["support"] = sup
    for (nm, f) in (("reference", ref), ("basisS", fS), ("network", fN))
        for c in (:d11, :d12, :d22, :r)
            h5["$nm/$c"] = rs(getfield(f, c))
        end
    end
    h5["err/basisS"] = [rS[:errD], rS[:errr]]; h5["err/network"] = [nnD, nnr]
    # normalizations of the relative errors: spatial variation of D_ref (Frobenius) and std of r_ref under p_ss
    h5["norm/D"] = nD; h5["norm/r"] = std(rref)
end
println("fields_2d.h5 written")

# forward validation curves
h5open(joinpath(OUT, "forward_2d.h5"), "w") do h5
    h5["tau"] = FW[:tau]
    h5["labels_psi"] = [l[1] for l in FW[:curve_labels]]; h5["labels_phi"] = [l[2] for l in FW[:curve_labels]]
    h5["data/cur"] = FW[:data].cur; h5["data/se"] = FW[:data].se; h5["data/kde"] = FW[:data].kde
    for (k, nm) in (("phi/denoising", "phi"), ("basisS/2", "basisS"), ("network", "network"))
        h5["$nm/cur"] = runs[k].cur; h5["$nm/se"] = runs[k].se; runs[k].kde === nothing || (h5["$nm/kde"] = runs[k].kde)
    end
    h5["kde_x"] = FW[:kde_grid][1]; h5["kde_y"] = FW[:kde_grid][2]; h5["floor"] = FW[:floor]
end
println("forward_2d.h5 written")
@printf("network field errors: D %.3f r %.3f\n", nnD, nnr)
