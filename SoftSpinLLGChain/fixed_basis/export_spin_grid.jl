#!/usr/bin/env julia
# Export the common local-spin assessment grid for the score-free KM fit.
# Usage: julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/export_spin_grid.jl OUT.h5
using BSON, HDF5

function export_spin_grid(path)
    cmp = BSON.load(get(ENV, "SPIN_REFERENCE", joinpath(@__DIR__, "output", "spin_reference.bson")))
    mkpath(dirname(abspath(path)))
    h5open(path, "w") do h
        h["mz"] = cmp[:mz]; h["mp"] = cmp[:mp]
        h["weights"] = cmp[:weights]; h["support"] = Int8.(cmp[:support])
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    export_spin_grid(ARGS[1])
end
