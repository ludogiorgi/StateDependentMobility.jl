# Forward simulation of score-based Langevin models and correlation statistics,
# included into FixedBasis2D.

abstract type MobilityModel end

struct ConstantMobility <: MobilityModel
    Φ::Matrix{Float64}
end

struct PolyMobility <: MobilityModel
    Φ::Matrix{Float64}
    dirs::Vector{BasisDir}
    c::Vector{Float64}
    st::Standardization
    means::Dict
end

struct ReferenceMobility <: MobilityModel
    F::RefField
end

"""Mobility tabulated on a regular grid (e.g. a neural mobility), with bilinear interpolation of
D, r and ∇⋅M; states outside the grid take the values at its boundary."""
struct GridMobility <: MobilityModel
    xg::Vector{Float64}
    yg::Vector{Float64}
    d11::Matrix{Float64}
    d12::Matrix{Float64}
    d22::Matrix{Float64}
    r::Matrix{Float64}
    div1::Matrix{Float64}
    div2::Matrix{Float64}
end

"""Return (d11, d12, d22, r, div1, div2) at the rows of X; M = D + rJ."""
function fields(M::ConstantMobility, X)
    n = size(X, 1); D = (M.Φ .+ M.Φ') ./ 2; r = (M.Φ[2, 1] - M.Φ[1, 2]) / 2
    return (d11=fill(D[1, 1], n), d12=fill(D[1, 2], n), d22=fill(D[2, 2], n), r=fill(r, n),
            div1=zeros(n), div2=zeros(n))
end

fields(M::PolyMobility, X) = mobility_fields(X, M.st, M.means, M.dirs, M.c, M.Φ)

function fields(M::ReferenceMobility, X)
    d11, d12, d22 = dref_entries(X, M.F.meta)
    divD = dref_divergence(X, M.F.meta)
    n = size(X, 1)
    r = Vector{Float64}(undef, n); rx = similar(r); ry = similar(r)
    @inbounds for i in 1:n
        r[i] = bilinear(M.F.r, M.F.xg, M.F.yg, X[i, 1], X[i, 2])
        rx[i] = bilinear(M.F.rx, M.F.xg, M.F.yg, X[i, 1], X[i, 2])
        ry[i] = bilinear(M.F.ry, M.F.xg, M.F.yg, X[i, 1], X[i, 2])
    end
    # ∇⋅(rJ) = J∇r = (−∂y r, ∂x r)
    return (d11=d11, d12=d12, d22=d22, r=r, div1=divD[:, 1] .- ry, div2=divD[:, 2] .+ rx)
end

function fields(M::GridMobility, X)
    n = size(X, 1)
    ev(g) = [bilinear(g, M.xg, M.yg, X[i, 1], X[i, 2]) for i in 1:n]
    return (d11=ev(M.d11), d12=ev(M.d12), d22=ev(M.d22), r=ev(M.r), div1=ev(M.div1), div2=ev(M.div2))
end

"""
Euler–Maruyama (or, with scheme = :heun, Heun predictor-corrector drift with the Ito noise of the start of the
step) integration of dZ = (M ŝ + ∇⋅M) dt + √2 L dW with L Lᵀ = sym(M). Default scheme: ENV["FWD_SCHEME"] or :em.
Model evaluations use states clamped to `box`; diffusion eigenvalues are floored.
Returns states[time, 2, traj] saved every `save_every` steps after `burn` steps,
and diagnostics.
"""
function integrate_model(M::MobilityModel, score, Z0::Matrix{Float64}; dt=0.005, nsteps=20000, burn=2000,
        save_every=2, box=((-Inf, Inf), (-Inf, Inf)), diff_floor=1e-6, seed=1,
        scheme=Symbol(get(ENV, "FWD_SCHEME", "em")))
    rng = MersenneTwister(seed)
    Z = copy(Z0); n = size(Z, 1)
    nsave = (nsteps - burn) ÷ save_every
    out = Array{Float64}(undef, nsave, 2, n)
    nclamp = 0; nfloor = 0; si = 0
    E = similar(Z); Ep = similar(Z); bp = zeros(n, 2)
    for step in 1:nsteps
        @inbounds for i in 1:n
            x = clamp(Z[i, 1], box[1][1], box[1][2]); y = clamp(Z[i, 2], box[2][1], box[2][2])
            nclamp += (x != Z[i, 1]) | (y != Z[i, 2])
            E[i, 1] = x; E[i, 2] = y
        end
        S = eval_score(score, E)
        f = fields(M, E)
        if scheme == :heun          # predictor-corrector drift (Heun), Ito noise of the start of the step
            @inbounds for i in 1:n
                b1 = f.d11[i] * S[i, 1] + (f.d12[i] - f.r[i]) * S[i, 2] + f.div1[i]
                b2 = (f.d12[i] + f.r[i]) * S[i, 1] + f.d22[i] * S[i, 2] + f.div2[i]
                Ep[i, 1] = clamp(E[i, 1] + b1 * dt, box[1][1], box[1][2]); Ep[i, 2] = clamp(E[i, 2] + b2 * dt, box[2][1], box[2][2])
            end
            Sp = eval_score(score, Ep); fp = fields(M, Ep)
            @inbounds for i in 1:n
                bp[i, 1] = fp.d11[i] * Sp[i, 1] + (fp.d12[i] - fp.r[i]) * Sp[i, 2] + fp.div1[i]
                bp[i, 2] = (fp.d12[i] + fp.r[i]) * Sp[i, 1] + fp.d22[i] * Sp[i, 2] + fp.div2[i]
            end
        end
        ξ = randn(rng, n, 2)
        @inbounds for i in 1:n
            d11, d12, d22, r = f.d11[i], f.d12[i], f.d22[i], f.r[i]
            b1 = d11 * S[i, 1] + (d12 - r) * S[i, 2] + f.div1[i]
            b2 = (d12 + r) * S[i, 1] + d22 * S[i, 2] + f.div2[i]
            if scheme == :heun
                b1 = 0.5 * (b1 + bp[i, 1]); b2 = 0.5 * (b2 + bp[i, 2])
            end
            λ = min_eig_2x2(d11, d12, d22)
            if λ < diff_floor
                shift = diff_floor - λ; d11 += shift; d22 += shift; nfloor += 1
            end
            l11 = sqrt(d11); l21 = d12 / l11; l22 = sqrt(max(d22 - l21^2, 0.0))
            sq = sqrt(2dt)
            Z[i, 1] += b1 * dt + sq * l11 * ξ[i, 1]
            Z[i, 2] += b2 * dt + sq * (l21 * ξ[i, 1] + l22 * ξ[i, 2])
        end
        if step > burn && (step - burn) % save_every == 0
            si += 1
            out[si, :, :] .= permutedims(Z)
        end
    end
    total = n * nsteps
    return out, (clamp_fraction=nclamp / total, floor_fraction=nfloor / total)
end

"""
Lagged correlations C[lag, m, n] = mean ψ_m(z_{t+ℓ}) φ_n(z_t) over all trajectories,
plus per-trajectory sums for the jackknife. `psi(X)` and `phi(X)` return n×M matrices.
"""
function correlation_curves(states::Array{Float64, 3}, start::Int, lags::Vector{Int}, psi::Function, phi::Function)
    nt, _, ntraj = size(states)
    C = nothing; N = zeros(length(lags), ntraj); Ψm = nothing; Φm = nothing
    for k in 1:ntraj
        X = states[start:nt, :, k]
        Ψ = psi(X); Φv = phi(X); n = size(X, 1)
        if C === nothing
            C = zeros(length(lags), size(Ψ, 2), size(Φv, 2), ntraj)
            Ψm = zeros(size(Ψ, 2), ntraj); Φm = zeros(size(Φv, 2), ntraj)
        end
        for (li, ℓ) in enumerate(lags)
            C[li, :, :, k] .= transpose(@view Ψ[(1 + ℓ):n, :]) * @view(Φv[1:(n - ℓ), :])
            N[li, k] = n - ℓ
        end
        Ψm[:, k] .= vec(sum(Ψ; dims=1)) ./ n; Φm[:, k] .= vec(sum(Φv; dims=1)) ./ n
    end
    Cmean = dropdims(sum(C; dims=4); dims=4) ./ reshape(sum(N; dims=2), :, 1, 1)
    return (C=Cmean, Ctraj=C ./ reshape(N, size(N, 1), 1, 1, ntraj), psimean=vec(mean(Ψm; dims=2)),
            phimean=vec(mean(Φm; dims=2)))
end
