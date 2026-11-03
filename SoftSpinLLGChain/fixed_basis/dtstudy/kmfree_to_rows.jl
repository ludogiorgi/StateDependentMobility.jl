#!/usr/bin/env julia
# Rows and forward-run evaluations of the score-free Kramers–Moyal fits of the soft-spin chain (scores/km_spin_free.py),
# in the layout read by export_km_spin.jl with KM_LIB=km_free: output/<sub>/spin_km_free.bson (rows with score
# "kmlib/<variant>", field errors, drift error, minimum eigenvalue) and spin_forward_km_free.bson (runs "kmlib/<v>/q<q>").
#   julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/dtstudy/kmfree_to_rows.jl COEFS.h5 EVAL.bson OUTDIR
using BSON, HDF5
coefs, evalf, outd = ARGS
R = h5read(coefs, "/rows")                      # (6, nrows) in Julia order: q, variant, e_perp, e_par, e_F, mineig
R = size(R, 1) == 6 ? R : permutedims(R)
rows = [(score="kmlib/" * (R[2, j] == 0 ? "raw" : "centered"), q=Int(R[1, j]), maperr=[R[3, j], R[4, j], NaN],
         eF=R[5, j], mineig=R[6, j]) for j in axes(R, 2)]
BSON.bson(joinpath(outd, "spin_km_free.bson"), Dict(:rows => rows))
E = BSON.load(evalf)
runs = Dict{String, Any}(); dens = Dict{String, Any}()
for (k, r) in E[:runs]
    nm = replace(k, "kmfree/" => "kmlib/"); runs[nm] = r; haskey(E[:dens], k) && (dens[nm] = E[:dens][k])
end
BSON.bson(joinpath(outd, "spin_forward_km_free.bson"), Dict(:runs => runs, :dens => dens))
println("wrote ", length(rows), " rows and ", length(runs), " runs")
