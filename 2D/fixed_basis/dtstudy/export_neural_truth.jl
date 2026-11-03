#!/usr/bin/env julia
# Reference fields and shared network score on the fixed evaluation sample for neural2d_torch.py evaluate.
# julia --project=2D/fixed_basis 2D/fixed_basis/dtstudy/export_neural_truth.jl [OUT.h5]
include(joinpath(@__DIR__, "dt2d_fit.jl"))
using HDF5

E0 = setup("iscore"); T = truth(E0); S = FB.eval_score(iscore_q(1), E0.Ssub)
out = isempty(ARGS) ? joinpath(O, "dtstudy", "truth2d.h5") : ARGS[1]
mkpath(dirname(abspath(out)))
h5open(out, "w") do f
    f["X"] = E0.Ssub; f["d11"] = T.d11; f["d12"] = T.d12; f["d22"] = T.d22
    f["r"] = T.r; f["F"] = T.F; f["s"] = S
end
println("saved ", out)
