# Forward simulation and correlation statistics for the soft-spin chain.
using FFTW, Random, Statistics, LinearAlgebra

abstract type SpinModel end

"""Structural score-based model with onsite block c0 I + c⊥ T + c∥ P + c× C and structural score β."""
struct StructuralModel <: SpinModel
    c0::Float64; cperp::Float64; cpar::Float64; ccross::Float64
    β::Vector{Float64}     # (β1, β3, βJ, βK)
end

"""Constant onsite block BΦ = [a −b 0; b a 0; 0 0 c] with structural score β."""
struct ConstantPhiModel <: SpinModel
    a::Float64; b::Float64; c::Float64
    β::Vector{Float64}
end

@inline function score_site(X, i, N, β)
    im = mod1(i - 1, N); ip = mod1(i + 1, N)
    m1, m2, m3 = X[i, 1], X[i, 2], X[i, 3]
    ρ = m1^2 + m2^2 + m3^2
    f = β[1] + β[2] * ρ
    s1 = f * m1 + β[3] * (X[im, 1] + X[ip, 1] - 2m1)
    s2 = f * m2 + β[3] * (X[im, 2] + X[ip, 2] - 2m2)
    s3 = f * m3 + β[3] * (X[im, 3] + X[ip, 3] - 2m3) + β[4] * m3
    return s1, s2, s3
end

function step!(Xn, X, M::StructuralModel, dt, rng, N)
    sq = sqrt(2dt)
    @inbounds for i in 1:N
        s1, s2, s3 = score_site(X, i, N, M.β)
        m1, m2, m3 = X[i, 1], X[i, 2], X[i, 3]
        ρ = m1^2 + m2^2 + m3^2; ms = m1 * s1 + m2 * s2 + m3 * s3
        c1, c2, c3 = m2 * s3 - m3 * s2, m3 * s1 - m1 * s3, m1 * s2 - m2 * s1
        dv = -2M.cperp + 4M.cpar
        b1 = M.c0 * s1 + M.cperp * (ρ * s1 - m1 * ms) + M.cpar * m1 * ms + M.ccross * c1 + dv * m1
        b2 = M.c0 * s2 + M.cperp * (ρ * s2 - m2 * ms) + M.cpar * m2 * ms + M.ccross * c2 + dv * m2
        b3 = M.c0 * s3 + M.cperp * (ρ * s3 - m3 * ms) + M.cpar * m3 * ms + M.ccross * c3 + dv * m3
        ξ1, ξ2, ξ3 = randn(rng), randn(rng), randn(rng)
        λp = max(M.c0 + M.cperp * ρ, 0.0); λl = max(M.c0 + M.cpar * ρ, 0.0)
        r = sqrt(ρ)
        if r > 1e-12
            n1, n2, n3 = m1 / r, m2 / r, m3 / r
            nξ = n1 * ξ1 + n2 * ξ2 + n3 * ξ3
            sp = sqrt(λp); sl = sqrt(λl)
            η1 = sp * (ξ1 - n1 * nξ) + sl * n1 * nξ
            η2 = sp * (ξ2 - n2 * nξ) + sl * n2 * nξ
            η3 = sp * (ξ3 - n3 * nξ) + sl * n3 * nξ
        else
            s0 = sqrt(max(M.c0, 0.0)); η1, η2, η3 = s0 * ξ1, s0 * ξ2, s0 * ξ3
        end
        Xn[i, 1] = m1 + b1 * dt + sq * η1
        Xn[i, 2] = m2 + b2 * dt + sq * η2
        Xn[i, 3] = m3 + b3 * dt + sq * η3
    end
end

function step!(Xn, X, M::ConstantPhiModel, dt, rng, N)
    sq = sqrt(2dt); sa = sqrt(M.a); sc = sqrt(M.c)
    @inbounds for i in 1:N
        s1, s2, s3 = score_site(X, i, N, M.β)
        # drift BΦ s with BΦ = [a −b 0; b a 0; 0 0 c]
        Xn[i, 1] = X[i, 1] + (M.a * s1 - M.b * s2) * dt + sq * sa * randn(rng)
        Xn[i, 2] = X[i, 2] + (M.b * s1 + M.a * s2) * dt + sq * sa * randn(rng)
        Xn[i, 3] = X[i, 3] + M.c * s3 * dt + sq * sc * randn(rng)
    end
end

"""Integrate `ntraj` trajectories; states saved every `save_every` steps after `burn` steps."""
function simulate(M::SpinModel, init::Array{Float64, 3}; dt=2.5e-4, save_every=146, nsave=10000, burn=200_000, seed=1)
    N = size(init, 1); ntraj = size(init, 3)
    out = Array{Float32}(undef, nsave, N, 3, ntraj)
    Threads.@threads for k in 1:ntraj
        rng = MersenneTwister(seed + k)
        X = init[:, :, k]; Xn = similar(X)
        for _ in 1:burn
            step!(Xn, X, M, dt, rng, N); X, Xn = Xn, X
        end
        for s in 1:nsave
            for _ in 1:save_every
                step!(Xn, X, M, dt, rng, N); X, Xn = Xn, X
            end
            out[s, :, :, k] .= X
        end
    end
    return out
end

"""Σ_t a(t+ℓ) b(t) for ℓ = 0..L via FFT (a, b real vectors of equal length)."""
function lagsum(a::AbstractVector{Float64}, b::AbstractVector{Float64}, L::Int)
    n = length(a); m = nextprod([2, 3, 5], 2n)
    A = rfft(vcat(a, zeros(m - n))); B = rfft(vcat(b, zeros(m - n)))
    c = irfft(A .* conj.(B), m)
    return c[1:(L + 1)]
end

"""
Translation-averaged correlation curves C(ℓ), ℓ = 0..L (saved-step lags), for one ensemble.
Observables (all centered by their ensemble mean):
  :ss_x, :ss_y, :ss_z   same-site coordinate autocorrelations
  :nn_x, :nn_y, :nn_z   nearest-neighbour  ⟨m_{i+1,c}(t) m_{i,c}(0)⟩
  :Mz                   site-averaged magnetization M_z autocorrelation
  :rho                  ρ_i = |m_i|² autocorrelation
  :bond                 e_i = m_i ⋅ m_{i+1} autocorrelation
  :mz2                  m_{i,z}² autocorrelation
"""
function spin_curves(states, start::Int, L::Int)
    nt, N, _, ntraj = size(states)
    keys_ = (:ss_x, :ss_y, :ss_z, :nn_x, :nn_y, :nn_z, :Mz, :rho, :bond, :mz2)
    sums = Dict(k => zeros(L + 1, ntraj) for k in keys_)
    cnt = zeros(L + 1, ntraj)
    X = Float64.(states[start:nt, :, :, :])
    T = size(X, 1)
    μ = [mean(X[:, :, c, :]) for c in 1:3]
    ρ = dropdims(sum(X .^ 2; dims=3); dims=3)                      # T × N × K
    bond = dropdims(sum(X .* circshift(X, (0, -1, 0, 0)); dims=3); dims=3)
    mz2 = X[:, :, 3, :] .^ 2
    μρ = mean(ρ); μb = mean(bond); μz2 = mean(mz2)
    Threads.@threads for k in 1:ntraj
        for (c, kss, knn) in ((1, :ss_x, :nn_x), (2, :ss_y, :nn_y), (3, :ss_z, :nn_z))
            for i in 1:N
                a = X[:, i, c, k] .- μ[c]
                sums[kss][:, k] .+= lagsum(a, a, L)
                sums[knn][:, k] .+= lagsum(X[:, mod1(i + 1, N), c, k] .- μ[c], a, L)
            end
        end
        Mz = vec(mean(X[:, :, 3, k]; dims=2)) .- μ[3]
        sums[:Mz][:, k] .+= N .* lagsum(Mz, Mz, L)      # scaled by N to keep a site-like normalization
        for i in 1:N
            a = ρ[:, i, k] .- μρ; sums[:rho][:, k] .+= lagsum(a, a, L)
            a = bond[:, i, k] .- μb; sums[:bond][:, k] .+= lagsum(a, a, L)
            a = mz2[:, i, k] .- μz2; sums[:mz2][:, k] .+= lagsum(a, a, L)
        end
        cnt[:, k] .= N .* (T .- (0:L))
    end
    curves = Dict(k => vec(sum(sums[k]; dims=2)) ./ vec(sum(cnt; dims=2)) for k in keys_)
    return curves
end
