#!/usr/bin/env julia
# Coefficient vectors on the generic onsite library for the GPU forward integrator scores/forward_spin_torch.py.
# Each spec is name=file.bson:selector with selector
#   reported          the reported calibration of run_spin_generic.jl
#   true              the true mobility (ctrue)
#   phi               constant closure from a structural fit (BPhi)
#   phi/<a>/<c>/<b>   specified transverse, longitudinal and cross entries
#   path/<lib>/<n>    an n-field step of a generic elimination path
#   q<q>/<form>       a row of a sampling-interval study (dtstudy/run_spin_dt*.jl)
#   julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/export_spin_coefs.jl out.h5 spec...
include(joinpath(@__DIR__, "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, HDF5
const SB = SpinFixedBasis
lib = SB.mobility_library()
names = String[]; cols = Vector{Float64}[]
for spec in ARGS[2:end]
    nm, src = split(spec, "="; limit=2); file, sel = split(src, ":"; limit=2)
    b = BSON.load(String(file))
    c = if sel == "reported"
        Float64.(b[:reported][:c])
    elseif sel == "true"
        Float64.(b[:ctrue])
    elseif sel == "phi" || startswith(sel, "phi/")
        B = if sel == "phi"
            b[:BPhi]
        else
            _, a, c, cross = split(sel, "/")
            av, cv, bv = parse.(Float64, (a, c, cross))
            [av -bv 0.0; bv av 0.0; 0.0 0.0 cv]
        end
        cphi = zeros(length(lib)); fnames = SB.mobility_field_name.(lib)
        cphi[findfirst(==("I"), fnames)] = B[1, 1]
        cphi[findfirst(==("e e^T"), fnames)] = B[3, 3] - B[1, 1]
        cphi[findfirst(==("[e]x"), fnames)] = B[2, 1]
        cphi
    elseif startswith(sel, "path/")
        _, L, n = split(sel, "/")
        step = only(filter(s -> length(s[:set]) == parse(Int, n), b[:res][L][:steps]))
        Float64.(step[:c])
    else
        qs, form = split(sel, "/"); q = parse(Int, qs[2:end])
        r = only(filter(r -> r.q == q && String(r.form) == form, b[:rows]))
        Float64.(r.c)
    end
    length(c) == length(lib) || error("coefficient vector of $nm has length $(length(c))")
    push!(names, nm); push!(cols, c)
    println(nm, ": ", join(["$(lib[k][1]) $(lib[k][2]) $(round(c[k]; sigdigits=5))" for k in findall(!iszero, c)], "; "))
end
h5open(ARGS[1], "w") do f
    f["names"] = names
    f["c"] = hcat(cols...)
    f["lib"] = ["$(p) $(g)" for (p, g) in lib]
end
println("saved ", ARGS[1])
