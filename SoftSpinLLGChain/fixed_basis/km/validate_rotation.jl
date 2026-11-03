#!/usr/bin/env julia
# Analytic diagnostic: finite-angle deterministic rotation creates a nonzero raw second moment.
# No fitted estimator, parameter, or forward model is selected using this diagnostic.
using LinearAlgebra, BSON
include(joinpath(@__DIR__,"..","..","..","2D","fixed_basis","km","common.jl"))
function rotation_diagnostic()
    rows=[];omega=2.
    chord(h)=[cos(omega*h)-1,sin(omega*h),0.]
    raw(h)=(v=chord(h);v*v'/(2h))
    for h in (.0365,.073,.146,.292,.584)
        a=raw(h);b=2a-raw(2h)
        push!(rows,(h=h,raw_radial=a[1,1],extrapolated_radial=b[1,1],extrapolated_minimum_eigenvalue=minimum(eigvals(Symmetric(b))),centered_norm=0.))
    end
    @assert all(r->r.raw_radial>0&&r.extrapolated_minimum_eigenvalue<0,rows)
    p=joinpath(run_output(joinpath(@__DIR__,"..","output","km")),"rotation_diagnostic.bson")
    save_new(p,Dict(:omega=>omega,:rows=>rows,:description=>"Exact deterministic rotation: true diffusion and exactly centered second moment vanish; extrapolated raw moments can be indefinite."))
    foreach(println,rows)
end
rotation_diagnostic()
