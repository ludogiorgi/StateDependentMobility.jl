"""
    EnergyScore

Julia evaluation of the 2D local energy networks trained in `scores/` (stationary and conditional), for the
calibration, forward-simulation and neural-mobility code. The score is the gradient of the network energy,
propagated forward through the residual SiLU MLP exactly as in `iscore.py`.

    s  = EnergyScore.load_stationary("stat2d.h5");    s(z)            # z :: 2 × n, returns 2 × n
    sc = EnergyScore.load_conditional("cond2d.h5");   sc(x0, xt, t)   # s_{t|0}(xt | x0), 2 × n
"""
module EnergyScore

using HDF5, LinearAlgebra

struct MLP
    Win::Matrix{Float64}; bin::Vector{Float64}
    Wb::Vector{Matrix{Float64}}; bb::Vector{Vector{Float64}}
    wout::Vector{Float64}
    wskip::Vector{Float64}                                          # linear readout of the features
    scale::Float64
end

function read_mlp(h, depth)
    W(k) = permutedims(Float64.(read(h[k])))                       # MLX (out, in) row-major -> Julia (out, in)
    Win = W("net.inp.weight"); bin = Float64.(read(h["net.inp.bias"]))
    Wb = [W("net.blocks.$(j).weight") for j in 0:(depth - 1)]
    bb = [Float64.(read(h["net.blocks.$(j).bias"])) for j in 0:(depth - 1)]
    wout = vec(W("net.out.weight"))
    wskip = haskey(h, "net.skip.weight") ? vec(W("net.skip.weight")) : zeros(size(Win, 2))
    return MLP(Win, bin, Wb, bb, wout, wskip, 1 / sqrt(depth))
end

@inline silu1(z) = (s = 1 / (1 + exp(-z)); (z * s, s * (1 + z * (1 - s))))

"""Gradient of the network output with respect to its inputs along the directions G[d] (F × n each)."""
function grad_dirs(m::MLP, fs::Matrix{Float64}, G::Vector{Matrix{Float64}})
    z = m.Win * fs .+ m.bin
    a = similar(z); d1 = similar(z)
    @inbounds for i in eachindex(z); a[i], d1[i] = silu1(z[i]); end
    h = copy(a)
    Gh = [d1 .* (m.Win * g) for g in G]
    for (W, b) in zip(m.Wb, m.bb)
        z = W * h .+ b
        @inbounds for i in eachindex(z); a[i], d1[i] = silu1(z[i]); end
        for d in eachindex(Gh)
            Gh[d] .+= m.scale .* d1 .* (W * Gh[d])
        end
        h = h .+ m.scale .* a
    end
    return [vec(m.wout' * Gh[d]) .+ vec(m.wskip' * G[d]) for d in eachindex(G)]
end

struct Stationary2D
    net::MLP; xmean::Vector{Float64}; xstd::Vector{Float64}
    fmean::Vector{Float64}; fstd::Vector{Float64}
    A::Matrix{Float64}                                              # confinement -x̃ᵀ A x̃ / 2
end

function load_stationary(path)
    h5open(path, "r") do h
        meta(k) = read(h["meta/" * k])
        meta("system") == "2d" || error("only the 2D stationary network is evaluated in Julia")
        eps = Float64(meta("eps_conf"))
        A = if haskey(h, "conf_L")
            L = tril(permutedims(Float64.(read(h["conf_L"])))); L * L' + eps * I
        else
            eps * Matrix(1.0I, 2, 2)
        end
        Stationary2D(read_mlp(h, Int(meta("depth"))), Float64.(meta("xmean")), Float64.(meta("xstd")),
            Float64.(read(h["_fmean"])), Float64.(read(h["_fstd"])), A)
    end
end

function score(m::Stationary2D, x::AbstractMatrix)
    xs = (Float64.(x) .- m.xmean) ./ m.xstd
    fs = (xs .- m.fmean) ./ m.fstd
    n = size(x, 2)
    G = [zeros(2, n) for _ in 1:2]
    for d in 1:2; G[d][d, :] .= 1 / (m.xstd[d] * m.fstd[d]); end
    g = grad_dirs(m.net, fs, G)
    out = Matrix{Float64}(undef, 2, n)
    Ax = m.A * xs
    for d in 1:2
        out[d, :] .= g[d] .- Ax[d, :] ./ m.xstd[d]
    end
    return out
end
(m::Stationary2D)(z::AbstractMatrix) = Float32.(score(m, z))

struct Conditional2D
    net::MLP; xmean::Vector{Float64}; xstd::Vector{Float64}; dscale::Vector{Float64}
    fmean::Vector{Float64}; fstd::Vector{Float64}
    tmin::Float64; tmax::Float64; nfreq::Int
end

function load_conditional(path)
    h5open(path, "r") do h
        meta(k) = read(h["meta/" * k])
        meta("system") == "2d" || error("only the 2D conditional network is evaluated in Julia")
        Conditional2D(read_mlp(h, Int(meta("depth"))), Float64.(meta("xmean")), Float64.(meta("xstd")),
            Float64.(meta("dscale")), Float64.(read(h["_fmean"])), Float64.(read(h["_fstd"])), Float64(meta("tmin")),
            Float64(meta("tmax")), Int(meta("nfreq")))
    end
end

"""Conditional score s_{t|0}(xt | x0) = ∇_{x0} V for 2 × n states and a common lag t (or a vector of lags)."""
function score(m::Conditional2D, x0::AbstractMatrix, xt::AbstractMatrix, t)
    n = size(x0, 2)
    tv = t isa Number ? fill(Float64(t), n) : Float64.(t)
    rt = sqrt.(tv)
    X0 = Float64.(x0); XT = Float64.(xt)
    u = (log.(tv) .- log(m.tmin)) ./ (log(m.tmax) - log(m.tmin))
    tf = vcat(u', [sin(k * pi * u[i]) for k in 1:m.nfreq, i in 1:n], [cos(k * pi * u[i]) for k in 1:m.nfreq, i in 1:n])
    w = vcat((X0 .- m.xmean) ./ m.xstd, (XT .- X0) ./ (rt' .* m.dscale))           # 4 × n
    pairs = [(i, j) for i in 1:4 for j in i:4]                                        # quadratic features w_i w_j
    ff = vcat(w, vcat([w[i:i, :] .* w[j:j, :] for (i, j) in pairs]...), tf)
    fs = (ff .- m.fmean) ./ m.fstd
    F = size(fs, 1); nq = 4 + length(pairs)
    G = [zeros(F, n) for _ in 1:2]
    for d in 1:2
        J = zeros(4, n)                                                               # ∂w_k / ∂x0_d
        J[d, :] .= 1 / m.xstd[d]; J[2 + d, :] .= -1 ./ (m.dscale[d] .* rt)
        G[d][1:4, :] .= J
        for (p, (i, j)) in enumerate(pairs)
            G[d][4 + p, :] .= J[i, :] .* w[j, :] .+ J[j, :] .* w[i, :]
        end
        G[d][1:nq, :] ./= m.fstd[1:nq]
    end
    g = grad_dirs(m.net, fs, G)
    return permutedims(hcat(g...))
end

end # module
