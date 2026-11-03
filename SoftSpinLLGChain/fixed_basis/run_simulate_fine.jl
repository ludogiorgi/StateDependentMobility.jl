#!/usr/bin/env julia
# Euler-Maruyama simulation of the periodic soft-spin chain.
# Uses the fixed seed, initial distribution, duration and output interval in configs/sim_fine.toml.
# Usage: julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/run_simulate_fine.jl OUTPUT.h5 [STEP]
using HDF5, Random, Printf, TOML
const SPIN_CHANNELS = 3
Base.@kwdef struct SpinParams
    N::Int = 12; lambda::Float64 = 10.0; mstar::Float64 = 1.0; J::Float64 = 0.35; K::Float64 = 0.50
    theta::Float64 = 0.20; gamma::Float64 = 4.0; alpha_perp::Float64 = 0.25; alpha_parallel::Float64 = 0.03; eps::Float64 = 1.0e-2
end
periodic(i::Int, N::Int) = mod1(i, N)
meq(p::SpinParams) = sqrt(p.mstar^2 + p.K / p.lambda)
cross3(a1, a2, a3, b1, b2, b3) = (a2 * b3 - a3 * b2, a3 * b1 - a1 * b3, a1 * b2 - a2 * b1)
function effective_field!(H, x, p::SpinParams)
    N = p.N
    @inbounds for i in 1:N
        im = periodic(i - 1, N); ip = periodic(i + 1, N)
        x1, x2, x3 = x[i, 1], x[i, 2], x[i, 3]
        r2 = x1 * x1 + x2 * x2 + x3 * x3
        common = -p.lambda * (r2 - p.mstar^2)
        H[i, 1] = common * x1 + p.J * (x[im, 1] + x[ip, 1] - 2.0 * x1)
        H[i, 2] = common * x2 + p.J * (x[im, 2] + x[ip, 2] - 2.0 * x2)
        H[i, 3] = common * x3 + p.J * (x[im, 3] + x[ip, 3] - 2.0 * x3) + p.K * x3
    end
    return H
end
function apply_A(x1, x2, x3, v1, v2, v3, p::SpinParams)
    r2 = x1 * x1 + x2 * x2 + x3 * x3; dotmv = x1 * v1 + x2 * v2 + x3 * v3
    base = p.eps + p.alpha_perp * r2; coeff = p.alpha_parallel - p.alpha_perp
    return (base * v1 + coeff * x1 * dotmv, base * v2 + coeff * x2 * dotmv, base * v3 + coeff * x3 * dotmv)
end
function apply_sqrt_A(x1, x2, x3, z1, z2, z3, p::SpinParams)
    r2 = x1 * x1 + x2 * x2 + x3 * x3
    if r2 < 1.0e-24
        scale = sqrt(p.eps); return (scale * z1, scale * z2, scale * z3)
    end
    lam_perp = p.eps + p.alpha_perp * r2; lam_para = p.eps + p.alpha_parallel * r2
    dotmz = x1 * z1 + x2 * z2 + x3 * z3; invr2 = 1.0 / r2
    para1 = x1 * dotmz * invr2; para2 = x2 * dotmz * invr2; para3 = x3 * dotmz * invr2
    sperp = sqrt(lam_perp); spara = sqrt(lam_para)
    return (sperp * (z1 - para1) + spara * para1, sperp * (z2 - para2) + spara * para2, sperp * (z3 - para3) + spara * para3)
end
function drift!(out, x, p::SpinParams, H)
    effective_field!(H, x, p)
    div_coeff = p.theta * (4.0 * p.alpha_parallel - 2.0 * p.alpha_perp)
    @inbounds for i in 1:p.N
        x1, x2, x3 = x[i, 1], x[i, 2], x[i, 3]; h1, h2, h3 = H[i, 1], H[i, 2], H[i, 3]
        a1, a2, a3 = apply_A(x1, x2, x3, h1, h2, h3, p); c1, c2, c3 = cross3(x1, x2, x3, h1, h2, h3)
        out[i, 1] = a1 - p.gamma * c1 + div_coeff * x1
        out[i, 2] = a2 - p.gamma * c2 + div_coeff * x2
        out[i, 3] = a3 - p.gamma * c3 + div_coeff * x3
    end
    return out
end
function em_step!(x, p::SpinParams, dt::Float64, rng::AbstractRNG, work)
    drift!(work.drift, x, p, work.field)
    sq = sqrt(2.0 * p.theta * dt)
    @inbounds for i in 1:p.N
        z1, z2, z3 = randn(rng), randn(rng), randn(rng)
        n1, n2, n3 = apply_sqrt_A(x[i, 1], x[i, 2], x[i, 3], z1, z2, z3, p)
        x[i, 1] += dt * work.drift[i, 1] + sq * n1
        x[i, 2] += dt * work.drift[i, 2] + sq * n2
        x[i, 3] += dt * work.drift[i, 3] + sq * n3
    end
    return x
end
function heun_step!(x, p::SpinParams, dt::Float64, rng::AbstractRNG, work)
    drift!(work.drift, x, p, work.field)
    @inbounds for i in 1:p.N, a in 1:3
        work.xp[i, a] = x[i, a] + dt * work.drift[i, a]
    end
    drift!(work.drift2, work.xp, p, work.field)
    sq = sqrt(2.0 * p.theta * dt)
    @inbounds for i in 1:p.N
        z1, z2, z3 = randn(rng), randn(rng), randn(rng)
        n1, n2, n3 = apply_sqrt_A(x[i, 1], x[i, 2], x[i, 3], z1, z2, z3, p)
        x[i, 1] += 0.5dt * (work.drift[i, 1] + work.drift2[i, 1]) + sq * n1
        x[i, 2] += 0.5dt * (work.drift[i, 2] + work.drift2[i, 2]) + sq * n2
        x[i, 3] += 0.5dt * (work.drift[i, 3] + work.drift2[i, 3]) + sq * n3
    end
    return x
end
function initial_state(p::SpinParams, rng::AbstractRNG, noise::Float64, branch::Int)
    x = zeros(Float64, p.N, SPIN_CHANNELS); mz = branch * meq(p)
    @inbounds for i in 1:p.N
        x[i, 1] = noise * randn(rng); x[i, 2] = noise * randn(rng); x[i, 3] = mz + noise * randn(rng)
    end
    return x
end

function main(args=ARGS)
if any(arg -> arg in ("-h", "--help"), args)
    println("run_simulate_fine.jl [OUT.h5] [DT=2.5e-5] [T] [ntraj] [em|heun]; SPIN_REF selects reference metadata.")
    return nothing
end
out = isempty(args) ? get(ENV, "SPIN_DATA", joinpath(@__DIR__, "output", "data", "spin_states_fine.h5")) : args[1]
dt = length(args) >= 2 ? parse(Float64, args[2]) : 2.5e-5
ref = joinpath(@__DIR__, "output", "data", "spin_states.h5")
ref = get(ENV, "SPIN_REF", ref)
meta = if isfile(ref)
    h5open(ref, "r") do f; Dict(k => read(f["metadata/$k"]) for k in keys(f["metadata"])); end
else
    haskey(ENV, "SPIN_REF") && error("SPIN_REF does not exist: $ref")
    TOML.parsefile(joinpath(@__DIR__, "configs", "sim_fine.toml"))["metadata"]
end
p = SpinParams(N=Int(meta["N"]), lambda=meta["lambda"], mstar=meta["mstar"], J=meta["J"], K=meta["K"], theta=meta["Theta"],
               gamma=meta["gamma"], alpha_perp=meta["alpha_perp"], alpha_parallel=meta["alpha_parallel"], eps=meta["eps"])
save_dt = meta["save_dt"]; T1 = length(args) >= 3 ? parse(Float64, args[3]) : meta["T"]
ntraj = length(args) >= 4 ? parse(Int, args[4]) : Int(meta["ntrajectories"])
scheme = length(args) >= 5 ? args[5] : "em"; stepfun! = scheme == "heun" ? heun_step! : em_step!
save_every = round(Int, save_dt / dt); @assert abs(save_every * dt - save_dt) < 1e-12 * save_dt + 1e-15
nsaved = 1 + round(Int, T1 / save_dt); nsteps = (nsaved - 1) * save_every
seed = Int(meta["seed"]); noise = 0.03
println("scheme $scheme, dt = $dt, save_every = $save_every, steps = $nsteps, saved = $nsaved, trajectories = $ntraj"); flush(stdout)
states = Array{Float32}(undef, nsaved, p.N, SPIN_CHANNELS, ntraj)
t0 = time(); done = Threads.Atomic{Int}(0)
Threads.@threads :dynamic for tr in 1:ntraj
    branch = isodd(tr) ? 1 : -1
    rng = MersenneTwister(seed + 1000 * tr)
    x = initial_state(p, rng, noise, branch)
    work = (drift=zeros(p.N, SPIN_CHANNELS), drift2=zeros(p.N, SPIN_CHANNELS), xp=zeros(p.N, SPIN_CHANNELS), field=zeros(p.N, SPIN_CHANNELS))
    saved = 1; states[saved, :, :, tr] .= Float32.(x)
    for step in 1:nsteps
        stepfun!(x, p, dt, rng, work)
        if step % save_every == 0
            saved += 1; states[saved, :, :, tr] .= Float32.(x)
        end
    end
    Threads.atomic_add!(done, 1)
    @printf("trajectory %d done (%d/%d, %.0f s)\n", tr, done[], ntraj, time() - t0); flush(stdout)
end
times = collect(0:save_dt:save_dt * (nsaved - 1))
mkpath(dirname(abspath(out)))
h5open(out, "w") do f
    f["/trajectories/time"] = times
    f["/trajectories/states"] = states
    for (k, v) in meta
        f["/metadata/$k"] = v
    end
    delete_object(f, "/metadata/dt"); f["/metadata/dt"] = dt
    delete_object(f, "/metadata/save_every"); f["/metadata/save_every"] = save_every
    delete_object(f, "/metadata/T"); f["/metadata/T"] = times[end]
    delete_object(f, "/metadata/t1"); f["/metadata/t1"] = times[end]
    delete_object(f, "/metadata/ntrajectories"); f["/metadata/ntrajectories"] = ntraj
    f["/metadata/integrator"] = scheme == "heun" ? "Heun drift, Ito noise" : "Euler-Maruyama"
end
@printf("saved %s (%.0f s)\n", out, time() - t0)

return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
