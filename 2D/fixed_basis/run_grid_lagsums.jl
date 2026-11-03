#!/usr/bin/env julia
# Lagged sums for the two-degree basis search (P_D ≤ 3, P_R ≤ 5), both initial-time
# libraries, and the target and response future-time libraries.
#   julia --project=2D/fixed_basis --threads auto 2D/fixed_basis/run_grid_lagsums.jl 2D/fixed_basis/configs/fit_grid.toml
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, TOML, BSON, Statistics, Printf, LinearAlgebra
const FB = FixedBasis2D
BLAS.set_num_threads(1)

cfgpath = abspath(ARGS[1]); raw = TOML.parsefile(cfgpath); base = dirname(cfgpath)
rp(p) = normpath(joinpath(base, p))
_, states, meta = load_states(rp(raw["data"]["input_hdf5"]))
start = burnin_start_index(size(states, 1), Float64(raw["data"]["burnin_fraction"]))
X = reshape(permutedims(states[start:end, :, :], (1, 3, 2)), :, 2)
st = FB.Standardization(vec(mean(X; dims=1)), vec(std(X; dims=1)))
score = FB.load_score(raw["score"], rp)

PDmax = Int(raw["basis"]["max_sym_degree"]); PRmax = Int(raw["basis"]["max_circ_degree"])
means = FB.monomial_means(X, st, max(PDmax, PRmax))
dirs = FB.basis_directions(PDmax, PRmax)
phis = vcat(FB.PHI_COORD, FB.PHI_QUAD)
psis = FB.psi_library(Int(raw["library"]["psi_max_degree"]))
psi_center = [mean(FB.psi_values(p, X)) for p in psis]

# reference circulation, used only for assessment
pad = Float64(raw["reference"]["grid_pad_fraction"])
xr = (minimum(X[:, 1]), maximum(X[:, 1])); yr = (minimum(X[:, 2]), maximum(X[:, 2]))
xr = (xr[1] - pad * (xr[2] - xr[1]), xr[2] + pad * (xr[2] - xr[1]))
yr = (yr[1] - pad * (yr[2] - yr[1]), yr[2] + pad * (yr[2] - yr[1]))
ng = Int(raw["reference"]["grid_n"])
xg, yg, rgrid = FB.estimate_r_field(score, meta, xr, yr; nx=ng, ny=ng, ridge=Float64(raw["reference"]["ridge"]))
F = FB.RefField(meta, xg, yg, rgrid)

lg = raw["lags"]
lags_C = collect(0:Int(lg["correlation_support_max"]))
lags_B = sort(unique(vcat(Int.(lg["design_lags_short"]), collect(Int(lg["design_lag_step"]):Int(lg["design_lag_step"]):Int(lg["design_lag_max"])))))
@printf("K_max = %d directions, %d initial observables, %d design lags\n", length(dirs), length(phis), length(lags_B))
t = @elapsed G = FB.accumulate_grid_sums(states, start, score, st, means, dirs, phis, psis, psi_center, F, lags_C, lags_B)
@printf("grid sums accumulated in %.1f s\n", t)
out = rp(raw["output"]["gridsums_bson"]); mkpath(dirname(out))
BSON.bson(out, Dict(:G => G, :st => st, :means => means, :dirs => dirs, :phis => phis, :psis => psis,
    :psi_center => psi_center, :refgrid => (xg, yg, rgrid), :xr => xr, :yr => yr, :start => start,
    :save_dt => 0.01, :config => raw))
println("saved ", out)
