#!/usr/bin/env julia
# Run from the code repository: julia --project=2D/fixed_basis -t 8 2D/fixed_basis/km/run_km_2d.jl fit
# Modes: fit, prepare, control, forward, report. Existing output files are never overwritten.
include(joinpath(@__DIR__, "..", "src", "FixedBasis2D.jl"))
using .FixedBasis2D, BSON, Random, Statistics, LinearAlgebra, Printf
const FB = FixedBasis2D
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "src", "forward_metrics.jl"))
const O = joinpath(@__DIR__, "..", "output")
const OUT = run_output(joinpath(O, "km"))
const QS = (1, 2, 5, 10, 20, 50)
const VARIANTS = ("raw", "centered", "extrapolated")
const POW3 = [(d-b,b) for d in 0:3 for b in 0:d]
const POW2 = POW3[1:6]
const GROUPS = [("targets", [(m, n) for m in 1:9 for n in 1:2]),
                ("quadratic tests", [(m, n) for m in 1:5 for n in 3:5]),
                ("quartic psi", [(m, n) for m in 10:14 for n in 1:2]),
                ("r2 ACF", [(15, 6)])]
const CURVES = vcat([(1, 2), (2, 1), (3, 1), (5, 2), (14, 1), (10, 2), (12, 1), (11, 2), (13, 1), (15, 6), (1, 1), (2, 2)],
                    [(m, n) for m in 1:9 for n in 1:2])
const LAGS = collect(0:500)
const TMAX = findlast(l -> l * 0.01 <= FORWARD_TMAX, LAGS)
const psis = FB.psi_library(4)
psifun(X) = hcat([FB.psi_values(p, X) for p in psis]..., X[:, 1] .^ 2 .+ X[:, 2] .^ 2)
phifun(X) = hcat(X[:, 1], X[:, 2], X[:, 1] .^ 2, X[:, 1] .* X[:, 2], X[:, 2] .^ 2, X[:, 1] .^ 2 .+ X[:, 2] .^ 2)

# Verbatim statistics body from run_iscore_forward.jl.
function stats(S, s0)
    cc = FB.correlation_curves(S, s0, LAGS, psifun, phifun)
    Xs = reshape(permutedims(S[s0:end, :, :], (1, 3, 2)), :, 2)
    pv = vec(var(psifun(Xs); dims=1, corrected=false)); fv = vec(var(phifun(Xs); dims=1, corrected=false))
    C = cc.C .- reshape(cc.psimean, 1, :, 1) .* reshape(cc.phimean, 1, 1, :)
    scale = sqrt.(pv * fv')
    nrun = size(cc.Ctraj, 4)
    cur = zeros(length(LAGS), length(CURVES)); se = similar(cur)
    for (j, (m, n)) in enumerate(CURVES)
        A = cc.Ctraj[:, m, n, :] .- cc.psimean[m] * cc.phimean[n]
        cur[:, j] .= vec(mean(A; dims=2)); se[:, j] .= vec(std(A; dims=2)) ./ sqrt(nrun)
    end
    return (C=C, scale=scale, cur=cur, se=se, X=Xs)
end
gerr(Cm, Cd) = [mean([sqrt(mean(((Cm[1:TMAX, m, n] .- Cd[1:TMAX, m, n]) ./ sd.scale[m, n]) .^ 2)) for (m, n) in ch]) for (_, ch) in GROUPS]
function hist2(X)
    H = zeros(60, 60)
    for i in axes(X, 1)
        a = searchsortedlast(edges[1], X[i, 1]); b = searchsortedlast(edges[2], X[i, 2])
        (1 <= a <= 60 && 1 <= b <= 60) && (H[a, b] += 1)
    end
    return H ./ size(X, 1)
end

@inline monomials(x,y) = (1.0,x,y,x*x,x*y,y*y,x*x*x,x*x*y,x*y*y,y*y*y)
function design(X)
    V = Matrix{Float64}(undef,size(X,1),10)
    for i in axes(X,1)
        v=monomials(X[i,1],X[i,2])
        for a in 1:10; V[i,a]=v[a]; end
    end
    V
end

function raw_part(S, k, q, lag, dt)
    idx=sample_indices(size(S,1),q,lag,FB.burnin_start_index)
    X=Float64.(S[idx,:,k]); dx=Float64.(S[idx .+ lag*q,:,k]).-X
    V=design(X); W=V[:,1:6]
    Y=hcat(dx[:,1].^2,dx[:,1].*dx[:,2],dx[:,2].^2)./(2lag*dt)
    (F=(A=V'V,b=V'dx./(lag*dt)), D=(A=W'W,b=W'Y), n=length(idx))
end

function centered_part(S,k,q,dt,drifts,groups)
    idx=sample_indices(size(S,1),q,1,FB.burnin_start_index)
    X=Float64.(S[idx,:,k]); dx=Float64.(S[idx .+ q,:,k]).-X
    V=design(X); W=V[:,1:6]; bs=Array{Float64}(undef,6,3,length(drifts))
    for r in eachindex(drifts)
        if r>1 && k in groups[r-1]; bs[:,:,r].=0; continue; end
        residual=dx .-dt.*(V*drifts[r])
        Y=hcat(residual[:,1].^2,residual[:,1].*residual[:,2],residual[:,2].^2)./(2dt)
        bs[:,:,r].=W'Y
    end
    bs
end

function fit_at(S,q,dt;threaded=true)
    groups=[[k] for k in axes(S,3)]
    parts=[trajectory_map(k->raw_part(S,k,q,l,dt),size(S,3);threaded) for l in 1:2]
    f1,jf1,cf=fit_replicates([p.F for p in parts[1]],groups)
    d1,jd1,cd=fit_replicates([p.D for p in parts[1]],groups)
    f2,jf2,_=fit_replicates([p.F for p in parts[2]],groups)
    d2,jd2,_=fit_replicates([p.D for p in parts[2]],groups)
    bctr=trajectory_map(k->centered_part(S,k,q,dt,vcat([f1],jf1),groups),size(S,3);threaded)
    A=ordered_sum([p.D.A for p in parts[1]]); bc=ordered_sum(bctr)
    dc=scaled_solve(A,bc[:,:,1])
    jdc=[scaled_solve(A.-parts[1][g[1]].D.A,bc[:,:,r+1]) for (r,g) in enumerate(groups)]
    fits=Dict("raw"=>(F=f1,D=d1,jF=jf1,jD=jd1),
        "centered"=>(F=f1,D=dc,jF=jf1,jD=jdc),
        "extrapolated"=>(F=2 .* f1.-f2,D=2 .* d1.-d2,jF=[2a-b for (a,b) in zip(jf1,jf2)],jD=[2a-b for (a,b) in zip(jd1,jd2)]))
    return fits,(drift_condition=cf,diffusion_condition=cd,counts=[p.n for p in parts[1]],groups=groups)
end

function true_coefficients(meta)
    F=zeros(10,2); F[2,1]=-1;F[3,1]=-meta.omega;F[7,1]=-1;F[9,1]=-1
    F[2,2]=meta.omega;F[3,2]=-1;F[8,2]=-1;F[10,2]=-1
    B=(meta.B0,meta.B1,meta.B2); powers=((0,0),(1,0),(0,1));D=zeros(6,3)
    for a in 1:3,b in 1:3
        p=powers[a].+powers[b]; j=findfirst(==(p),POW2); C=B[a]*B[b]'/2
        D[j,1]+=C[1,1];D[j,2]+=C[1,2];D[j,3]+=C[2,2]
    end
    F,D
end

function fit_main(S,meta,dt0,Xall)
    Ssub=Xall[rand(MersenneTwister(7),1:size(Xall,1),400_000),:]
    V=design(Ssub); W=V[:,1:6];Ft,Dt=true_coefficients(meta)
    Fref=V*Ft; Dref=W*Dt
    @assert maximum(abs.(Dref-hcat(FB.dref_entries(Ssub,meta)...)))<1e-12
    normF=mean(sum((Fref.-mean(Fref;dims=1)).^2;dims=2))
    normD=mean((Dref[:,1].-mean(Dref[:,1])).^2 .+2 .* (Dref[:,2].-mean(Dref[:,2])).^2 .+(Dref[:,3].-mean(Dref[:,3])).^2)
    evaluation=Dict(:samples=>Ssub,:Ftrue=>Fref,:Dtrue=>Dref,:powersF=>POW3,:powersD=>POW2,:normF2=>normF,:normD2=>normD)
    ep=joinpath(OUT,"evaluation.bson")
    isfile(ep) ? (@assert isequal(BSON.load(ep),evaluation)) : save_new(ep,evaluation)
    for q in QS
        all(isfile(joinpath(OUT,"fit_q$(q)_$(n).bson")) for n in VARIANTS)&&continue
        t=time(); fits,diag=fit_at(S,q,q*dt0;threaded=true)
        repeat,diag2=fit_at(S,q,q*dt0;threaded=false)
        @assert isequal(fits,repeat) "1/8-thread determinism failed"
        @assert isequal(diag,diag2)
        for name in VARIANTS
            r=fits[name]; Fhat=V*r.F;Dhat=W*r.D
            eF=sqrt(mean(sum((Fhat.-Fref).^2;dims=2))/normF)
            eD=sqrt(mean((Dhat[:,1]-Dref[:,1]).^2 .+2 .*(Dhat[:,2]-Dref[:,2]).^2 .+(Dhat[:,3]-Dref[:,3]).^2)/normD)
            save_new(joinpath(OUT,"fit_q$(q)_$(name).bson"),Dict(:q=>q,:dt=>q*dt0,:variant=>name,:F=>r.F,:D=>r.D,
                :drift=>coefficient_diagnostics(r.F,Ft,r.jF),:diffusion=>coefficient_diagnostics(r.D,Dt,r.jD),
                :powersF=>POW3,:powersD=>POW2,:Fhat=>Fhat,:Dhat=>Dhat,:eF=>eF,:eD=>eD,:diagnostics=>diag,
                :deterministic=>true,:runtime=>time()-t,:script_sha256=>source_hash(@__FILE__)))
            @printf("2D q=%d %-12s eF %.6g eD %.6g\n",q,name,eF,eD);flush(stdout)
        end
    end
end

@inline function project2(a,b,c)
    gap=hypot(a-c,2b); lm=(a+c-gap)/2;lp=(a+c+gap)/2
    if lm<0
        if lp<=0;return 0.0,0.0,0.0,2;end
        w=lp/gap;return w*(a-lm),w*b,w*(c-lm),1
    end
    a,b,c,0
end

function integrate(F,D,Z0;dt=.005,nsteps=22000,burn=2000,save_every=2,seed=2026)
    rng=MersenneTwister(seed);Z=copy(Z0);n=size(Z,1);out=Array{Float64}(undef,(nsteps-burn)÷save_every,2,n)
    xi=zeros(n,2);clip=0;neig=0;nclamp=0;diverged=falses(n);si=0
    for st in 1:nsteps
        randn!(rng,xi)
        for i in 1:n
            diverged[i] && continue
            x=clamp(Z[i,1],box[1]...);y=clamp(Z[i,2],box[2]...)
            nclamp+=(x!=Z[i,1]||y!=Z[i,2]);v=monomials(x,y)
            f1=0.;f2=0.;a=0.;b=0.;c=0.
            for j in 1:10;f1+=v[j]*F[j,1];f2+=v[j]*F[j,2];end
            for j in 1:6;a+=v[j]*D[j,1];b+=v[j]*D[j,2];c+=v[j]*D[j,3];end
            a,b,c,nneg=project2(a,b,c);clip+=(nneg>0);neig+=nneg
            l11=sqrt(max(a,0.));l21=l11>0 ? b/l11 : 0.;l22=sqrt(max(c-l21*l21,0.))
            Z[i,1]+=dt*f1+sqrt(2dt)*l11*xi[i,1]
            Z[i,2]+=dt*f2+sqrt(2dt)*(l21*xi[i,1]+l22*xi[i,2])
            diverged[i]=!all(isfinite,@view(Z[i,:]))||maximum(abs,@view(Z[i,:]))>1e6
        end
        if st>burn&&(st-burn)%save_every==0;si+=1;out[si,:,:].=permutedims(Z);end
    end
    return out,(clipped_blocks=clip,clipped_eigenvalues=neig,floor_fraction=clip/(n*nsteps),clamp_fraction=nclamp/(n*nsteps),diverged=findall(diverged))
end

function forward_job(name,F,D,Z0)
    t=time();S,diag=integrate(F,D,Z0)
    if !isempty(diag.diverged)
        save_new(joinpath(OUT,"forward_$(name).bson"),Dict(:key=>name,:failed=>true,:diag=>diag,:runtime=>time()-t));return
    end
    s=stats(S,1)
    result=(key=name,err=gerr(s.C,sd.C),C=s.C,L1=sum(abs.(hist2(s.X).-Hd)),cur=s.cur,se=s.se,diag=diag)
    save_new(joinpath(OUT,"forward_$(name).bson"),Dict(:result=>result,:runtime=>time()-t,:protocol=>(nruns=1024,dt=.005,nsteps=22000,burn=2000,save_every=2,seed=2026),:floor=>floor_model,:floorL1=>floorL1))
    @printf("2D forward %s errors %s density %.6g runtime %.1fs\n",name,string(result.err),result.L1,time()-t);flush(stdout)
end

function report_main()
    p=joinpath(OUT,"km_2d_report.txt");ispath(p)&&error("Output already exists")
    open(p,"w") do io
        println(io,"2D KM: true-containing degree-3 drift / degree-2 diffusion; raw, centered, two-lag extrapolation")
        println(io,"q dt variant coeff_F coeff_D eF eD correlations[targets,quadratic,quartic,r2] density_L1 clipped_blocks diverged runtime_seconds")
        for q in QS,name in VARIANTS
            f=BSON.load(joinpath(OUT,"fit_q$(q)_$(name).bson"));fw=joinpath(OUT,"forward_q$(q)_$(name).bson")
            r=isfile(fw) ? BSON.load(fw) : nothing
            @printf(io,"%d %.5g %s %.8g %.8g %.8g %.8g ",q,f[:dt],name,f[:drift].relative_l2,f[:diffusion].relative_l2,f[:eF],f[:eD])
            if r===nothing;println(io,"PENDING");elseif get(r,:failed,false);println(io,"DIVERGED ",r[:diag]);else
                s=r[:result];println(io,join(s.err," ")," ",s.L1," ",s.diag.clipped_blocks," ",length(s.diag.diverged)," ",r[:runtime]);end
        end
        for name in ("true","true_reference")
            p=joinpath(OUT,"forward_$(name).bson");isfile(p)||continue
            r=BSON.load(p);s=r[:result];println(io,"CONTROL ",name," ",join(s.err," ")," density_L1 ",s.L1," clipped ",s.diag.clipped_blocks," runtime ",r[:runtime])
            println(io,"Sampling floor ",r[:floor]," density floor ",r[:floorL1]," control/floor ",s.err./r[:floor]," ",s.L1/r[:floorL1])
            println(io,"Strict control-within-floor check: ",all(s.err.<=r[:floor])&&s.L1<=r[:floorL1] ? "PASS" : "FAIL")
        end
        println(io,"Runtime is wall time under concurrent jobs. Estimator runtime, including all variants and the determinism repeat, is in summary.tsv.")
        println(io,"The source box clamps field-evaluation coordinates; it does not reflect the state. Negative diffusion eigenvalues are clipped to zero.")
    end
end

function main()
    mode=isempty(ARGS) ? "fit" : ARGS[1];mkpath(OUT)
    mode=="report" && return report_main()
    times,S,meta=FB.load_states(joinpath(O,"data","sim_alpha3.h5"))
    start=FB.burnin_start_index(size(S,1),.1)
    Xall=reshape(permutedims(S[start:end,:,:],(1,3,2)),:,2)
    mode=="fit" && return fit_main(S,meta,times[2]-times[1],Xall)
    global lo=vec(minimum(Xall;dims=1));global hi=vec(maximum(Xall;dims=1));global pad=0.1 .* (hi.-lo)
    global box=((lo[1]-pad[1],hi[1]+pad[1]),(lo[2]-pad[2],hi[2]+pad[2]))
    global edges=[range(lo[i]-pad[i],hi[i]+pad[i],length=61) for i in 1:2]
    mode!="prepare"&&!isfile(joinpath(OUT,"data_statistics.bson"))&&error("Run prepare before forward simulations")
    cached=BSON.load(get(ENV,"KM_FORWARD_REFERENCE",joinpath(O,"iscore","forward_iscore.bson")))
    if mode=="prepare"
        global sd=stats(S,start);global Hd=hist2(sd.X)
        halfstats=stats(S[:,:,1:2:end],start)
        half=gerr(halfstats.C,sd.C)
        halfL1=sum(abs.(hist2(halfstats.X).-Hd))
        Tdata=size(S,3)*(size(S,1)-start)*0.01;Tmodel=1024*100.0
        floor_model=half.*sqrt(1+Tdata/Tmodel);floorL1=halfL1*sqrt(1+Tdata/Tmodel)
        comparison=(cached_C_available=hasproperty(cached[:data],:C),
            max_curve_difference=maximum(abs.(sd.cur-cached[:data].cur)),
            max_floor_difference=maximum(abs.(floor_model-cached[:floor])),density_floor_difference=floorL1-cached[:floorL1])
        save_new(joinpath(OUT,"data_statistics.bson"),Dict(:data=>(C=sd.C,scale=sd.scale,cur=sd.cur,se=sd.se),:hist=>Hd,
            :floor=>floor_model,:floorL1=>floorL1,:half=>half,:halfL1=>halfL1,:data_duration=>Tdata,:model_duration=>Tmodel,:cached_comparison=>comparison))
        println("Independent data/floor comparison: ",comparison);return
    end
    isfile(joinpath(OUT,"data_statistics.bson")) && (cached=BSON.load(joinpath(OUT,"data_statistics.bson")))
    global sd=cached[:data];global floor_model=cached[:floor];global floorL1=cached[:floorL1]
    # Recomputed data statistics follow the current source protocol; the archived curves match exactly.
    global Hd=hist2(Xall)
    Z0=Xall[rand(MersenneTwister(11),1:size(Xall,1),1024),:]
    if mode=="control"
        F,D=true_coefficients(meta);return forward_job("true",F,D,Z0)
    elseif mode=="forward"
        jobs=[(q,n) for q in QS for n in VARIANTS if !isfile(joinpath(OUT,"forward_q$(q)_$(n).bson"))]
        Threads.@threads for j in eachindex(jobs)
            q,n=jobs[j];f=BSON.load(joinpath(OUT,"fit_q$(q)_$(n).bson"));forward_job("q$(q)_$(n)",f[:F],f[:D],Z0)
        end
    else;error("Unknown mode $mode");end
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
