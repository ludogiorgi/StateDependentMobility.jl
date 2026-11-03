#!/usr/bin/env julia
# Assemble fixed-basis and neural forward statistics for export_nn_final_2d.jl.
# Reads run_iscore_forward.jl and run_neural_iscore_eval.jl outputs; SCORE_DIR selects the bundle.
include(joinpath(@__DIR__, "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, Flux
O = joinpath(@__DIR__, "output"); ND = get(ENV, "SCORE_DIR", joinpath(O, "iscore_fig")); mkpath(ND)
FW = BSON.load(joinpath(O, "iscore", "forward_iscore.bson"), @__MODULE__)
NE = BSON.load(joinpath(O, "iscore", "neural_iscore_eval.bson"), @__MODULE__)
runs = Dict{String, Any}(k => FW[:runs][k] for k in keys(FW[:runs]) if startswith(k, "basisS/"))
runs["network"] = NE[:runs]["network/iscore"]
runs["ref/denoising"] = FW[:runs]["ref/iscore"]; runs["phi/denoising"] = FW[:runs]["phi/iscore"]   # same slots, new score
BSON.bson(joinpath(ND, "forward_nn.bson"), merge(FW, Dict(:runs => runs)))
BSON.bson(joinpath(ND, "forward_rmse.bson"), Dict(:errors => Dict(k => r.err for (k, r) in runs), :tau => FW[:tau],
    :tmax => 4.0, :normalization => "observed standard deviations"))
for k in sort(collect(keys(runs))); println(rpad(k, 16), round.(runs[k].err ./ FW[:floor]; digits=2), "  L1 ", round(runs[k].L1; digits=4)); end
