#!/usr/bin/env julia
# Analytic finite-interval OU check and independent PSD projection validation.
include(joinpath(@__DIR__,"run_km_2d.jl"))
function validate()
    rng=MersenneTwister(73);x=randn(rng,10000);V=hcat(ones(length(x)),x,x.^2,x.^3);W=V[:,1:3]
    kappa=1.7;diff=.6;rows=[]
    for h in (.01,.02,.04,.08,.16)
        fitlag(l)=begin
            t=l*h;e=exp(-kappa*t);meaninc=(e-1).*x
            variance=diff*(1-e^2)/kappa
            lagF=scaled_solve(V'V,V'*(meaninc/t))
            lagD=scaled_solve(W'W,W'*((variance.+meaninc.^2)/(2t)))
            centered=scaled_solve(W'W,W'*(fill(variance/(2t),length(x))))
            @assert isapprox(lagF,[0.,(e-1)/t,0.,0.];atol=1e-12)
            @assert isapprox(lagD,[variance/(2t),0.,(e-1)^2/(2t)];atol=1e-12)
            @assert isapprox(centered,[variance/(2t),0.,0.];atol=1e-12)
            lagF,lagD
        end
        f,d=fitlag(1);f2,d2=fitlag(2);ft=[0.,-kappa,0.,0.];dt=[diff,0.,0.]
        push!(rows,(h=h,raw_F=norm(f-ft),extrap_F=norm(2*f-f2-ft),raw_D=norm(d-dt),extrap_D=norm(2*d-d2-dt)))
    end
    @assert rows[1].extrap_F<rows[1].raw_F && rows[1].extrap_D<rows[1].raw_D
    maxerror=0.
    for _ in 1:1000
        A=randn(rng,2,2);A=(A+A')/2;e=eigen(Symmetric(A));ref=e.vectors*Diagonal(max.(e.values,0.))*e.vectors'
        a,b,c,n=project2(A[1,1],A[1,2],A[2,2]);B=[a b;b c]
        maxerror=max(maxerror,maximum(abs.(B-ref)))
        @assert n==count(<(0.),e.values)
    end
    @assert maxerror<1e-12
    save_new(joinpath(OUT,"analytic_validation.bson"),Dict(:ou=>rows,:max_psd_error=>maxerror))
    println("analytic OU and PSD validation passed; maximum PSD difference ",maxerror)
end
validate()
