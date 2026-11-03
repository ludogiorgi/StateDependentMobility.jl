#!/usr/bin/env julia
# Common assessment grid, support, histogram weights and true/constant-mobility maps.
# Usage: julia --project=SoftSpinLLGChain/fixed_basis SoftSpinLLGChain/fixed_basis/export_spin_reference.jl [OUT.bson] [DATA.h5] [CONFIG.toml]
module SpinReference

using BSON, HDF5, KernelDensity, LinearAlgebra, Random, TOML

cross_matrix(m) = [0.0 -m[3] m[2]; m[3] 0.0 -m[1]; -m[2] m[1] 0.0]

function true_block(m, c)
    x = Float64.(m)
    r2 = dot(x, x)
    I3 = Matrix{Float64}(I, 3, 3)
    return c[1] .* I3 .+ c[2] .* (r2 .* I3 .- x * transpose(x)) .+
        c[3] .* (x * transpose(x)) .+ c[4] .* cross_matrix(x)
end

function scalar_projections(block, m)
    x = Float64.(m)
    r = norm(x)
    S = 0.5 .* (Matrix{Float64}(block) .+ transpose(Matrix{Float64}(block)))
    K = 0.5 .* (Matrix{Float64}(block) .- transpose(Matrix{Float64}(block)))
    n = r < 1.0e-10 ? [1.0, 0.0, 0.0] : x ./ r
    P = Matrix{Float64}(I, 3, 3) .- n * transpose(n)
    C = cross_matrix(x)
    denom = sum(abs2, C)
    return 0.5 * tr(P * S * P), dot(n, S * n),
        denom > 1.0e-14 ? sum(K .* C) / denom : NaN
end

function reference_bundle(data, config)
    raw = TOML.parsefile(config)
    g = raw["grid"]; sampling = raw["sampling"]
    mz = collect(range(g["mz_min"], g["mz_max"]; length=g["n_mz"]))
    mp = collect(range(g["mperp_min"], g["mperp_max"]; length=g["n_mperp"]))
    phi = reduce(vcat, [permutedims(Float64.(row)) for row in raw["constant_mobility"]["block"]])
    size(phi) == (3, 3) || error("Constant mobility must be a 3 by 3 block.")
    support_mz = Float64[]; support_mp = Float64[]
    weights = zeros(length(mz), length(mp))
    meta, frames = h5open(data, "r") do h
        states = h["/trajectories/states"]
        nt, N, nc, ntraj = size(states)
        nc == 3 || error("Expected three components per spin.")
        meta = Dict(k => read(h["metadata/$k"]) for k in keys(h["metadata"]))
        # Support uses 500 common random frames after floor(0.1 * nt) + 1.
        first_frame = clamp(floor(Int, sampling["burnin_fraction"] * nt) + 1, 1, nt)
        available = nt - first_frame + 1
        perm = randperm(MersenneTwister(sampling["seed"]), available)
        frames = first_frame .+ sort!(perm[1:min(sampling["frames"], available)] .- 1)
        for frame in frames
            s = Array{Float32, 3}(states[frame, :, :, :])
            for tr in 1:ntraj, i in 1:N
                x, y, z = Float64(s[i, 1, tr]), Float64(s[i, 2, tr]), Float64(s[i, 3, tr])
                push!(support_mp, sqrt(x * x + y * y)); push!(support_mz, z)
            end
        end
        # Histogram burn-in and Float32 radial arithmetic match the assessment weights.
        start = clamp(1 + floor(Int, sampling["burnin_fraction"] * (nt - 1)), 1, nt)
        for k in 1:ntraj
            s = states[start:sampling["histogram_stride"]:nt, :, :, k]
            for t in axes(s, 1), i in 1:N
                x, y, z = s[t, i, 1], s[t, i, 2], s[t, i, 3]
                a = clamp(round(Int, (z - mz[1]) / (mz[2] - mz[1])) + 1, 1, length(mz))
                b = clamp(round(Int, (sqrt(x^2 + y^2) - mp[1]) / (mp[2] - mp[1])) + 1, 1, length(mp))
                weights[a, b] += 1
            end
        end
        meta, frames
    end
    weights ./= sum(weights)
    density = kde((support_mz, support_mp); npoints=(length(mz), length(mp)),
        boundary=((g["mz_min"], g["mz_max"]), (g["mperp_min"], g["mperp_max"]))).density
    maximum(density) > 0 || error("Spin support density is empty.")
    support = BitMatrix(density .>= g["support_density_fraction"] * maximum(density))
    any(support) || error("Spin support mask is empty.")
    c = [meta["Theta"] * meta["eps"], meta["Theta"] * meta["alpha_perp"],
        meta["Theta"] * meta["alpha_parallel"], -meta["gamma"] * meta["Theta"]]
    maps = Dict(k => [zeros(length(mz), length(mp)) for _ in 1:3] for k in ("truth", "phi"))
    for (b, p) in enumerate(mp), (a, z) in enumerate(mz)
        m = [p, 0.0, z]
        for (key, block) in (("truth", true_block(m, c)), ("phi", phi))
            values = scalar_projections(block, m)
            for r in 1:3
                maps[key][r][a, b] = values[r]
            end
        end
    end
    return Dict(:mz => mz, :mp => mp, :support => support, :weights => weights, :maps => maps,
        :phi_block => phi, :true_coefficients => c, :support_frames => frames)
end

function main(args=ARGS)
    if any(a -> a in ("-h", "--help"), args)
        println("export_spin_reference.jl [OUT.bson] [DATA.h5] [CONFIG.toml]")
        return
    end
    length(args) <= 3 || error("Expected at most three arguments.")
    out = length(args) >= 1 ? args[1] : joinpath(@__DIR__, "output", "spin_reference.bson")
    data = length(args) >= 2 ? args[2] : get(ENV, "SPIN_REF", joinpath(@__DIR__, "output", "data", "spin_states.h5"))
    config = length(args) >= 3 ? args[3] : joinpath(@__DIR__, "configs", "reference.toml")
    bundle = reference_bundle(data, config)
    mkpath(dirname(abspath(out)))
    BSON.bson(out, bundle)
    println("Saved spin reference: ", out)
end

end

abspath(PROGRAM_FILE) == (@__FILE__) && SpinReference.main()
