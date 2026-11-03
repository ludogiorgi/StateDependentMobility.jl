"""
    FixedBasis2D

Fixed-basis mobility calibration for the two-dimensional affine-noise benchmark.
Centered matrix fields define the mobility correction; Gram and lagged-design
matrices assess identifiability. Weighted least squares, positivity constraints
and trajectory validation determine the coefficients.

Conventions: states are stored as `states[time, coordinate, trajectory]`; the
row divergence is `(∇⋅M)_i = Σ_j ∂_j M_ij`; the weighted adjoint acting on an
initial-time observable is `L†_H φ = (Hᵀ s + ∇⋅Hᵀ)⋅∇φ + sym(H):∇²φ`.
"""
module FixedBasis2D

using HDF5
using LinearAlgebra
using Printf
using Random
using Statistics
using TOML
using Flux
using BSON

export SimConfig, simulate_alpha3, load_states, burnin_start_index

# -----------------------------------------------------------------------------
# Reference simulation with a fixed seed and saving schedule.
# -----------------------------------------------------------------------------

struct SimConfig
    omega::Float64
    B0::Matrix{Float64}
    B1::Matrix{Float64}
    B2::Matrix{Float64}
    t0::Float64
    t1::Float64
    dt::Float64
    save_dt::Float64
    ntrajectories::Int
    seed::Int
    x0::Float64
    y0::Float64
end

parse_matrix_2x2(raw) = Float64[raw[1][1] raw[1][2]; raw[2][1] raw[2][2]]

function SimConfig(tbl::Dict)
    s = tbl["simulation"]
    return SimConfig(Float64(s["omega"]), parse_matrix_2x2(s["B0"]), parse_matrix_2x2(s["B1"]),
        parse_matrix_2x2(s["B2"]), Float64(s["t0"]), Float64(s["t1"]), Float64(s["dt"]),
        Float64(s["save_dt"]), Int(s["ntrajectories"]), Int(s["seed"]), Float64(s["x0"]), Float64(s["y0"]))
end

affine_noise_matrix(x::Float64, y::Float64, p::SimConfig) = p.B0 .+ x .* p.B1 .+ y .* p.B2

function affine_langevin_drift(x::Float64, y::Float64, omega::Float64)
    fx = -x^3 - x * y^2 - x - omega * y
    fy = -y^3 - x^2 * y - y + omega * x
    return fx, fy
end

function simulate_alpha3(p::SimConfig)
    nsteps = round(Int, (p.t1 - p.t0) / p.dt)
    save_every = round(Int, p.save_dt / p.dt)
    nsaved = nsteps ÷ save_every + 1
    times = collect(range(p.t0, step=p.save_dt, length=nsaved))
    traj = Array{Float64}(undef, nsaved, 2, p.ntrajectories)
    sqrt_dt = sqrt(p.dt)
    Threads.@threads for k in 1:p.ntrajectories
        rng = MersenneTwister(p.seed + k)
        x = p.x0
        y = p.y0
        traj[1, 1, k] = x
        traj[1, 2, k] = y
        save_idx = 2
        @inbounds for step in 1:nsteps
            fx, fy = affine_langevin_drift(x, y, p.omega)
            bmat = affine_noise_matrix(x, y, p)
            ξ1 = randn(rng)
            ξ2 = randn(rng)
            x += fx * p.dt + sqrt_dt * (bmat[1, 1] * ξ1 + bmat[1, 2] * ξ2)
            y += fy * p.dt + sqrt_dt * (bmat[2, 1] * ξ1 + bmat[2, 2] * ξ2)
            if step % save_every == 0
                traj[save_idx, 1, k] = x
                traj[save_idx, 2, k] = y
                save_idx += 1
            end
        end
    end
    return times, traj
end

function save_simulation(path::AbstractString, p::SimConfig, times, traj)
    mkpath(dirname(path))
    h5open(path, "w") do f
        f["/trajectories/time"] = times
        f["/trajectories/states"] = traj
        f["/metadata/omega"] = p.omega
        f["/metadata/B0"] = p.B0
        f["/metadata/B1"] = p.B1
        f["/metadata/B2"] = p.B2
        f["/metadata/dt"] = p.dt
        f["/metadata/save_dt"] = p.save_dt
        f["/metadata/seed"] = p.seed
    end
end

function load_states(path::AbstractString)
    times = h5read(path, "/trajectories/time")
    states = h5read(path, "/trajectories/states")
    meta = h5open(path, "r") do f
        (omega=read(f["/metadata/omega"]), B0=read(f["/metadata/B0"]),
         B1=read(f["/metadata/B1"]), B2=read(f["/metadata/B2"]))
    end
    return times, states, meta
end

burnin_start_index(nsaved::Int, frac::Float64) = clamp(1 + floor(Int, frac * (nsaved - 1)), 1, nsaved)

# -----------------------------------------------------------------------------
# Stationary score helpers: the MLP output is regressed on -ξ/σ².
# -----------------------------------------------------------------------------

function build_score_mlp(widths::Vector{Int})
    layers = Any[]
    d = 2
    for w in widths
        push!(layers, Dense(d => w, tanh))
        d = w
    end
    push!(layers, Dense(d => 2))
    return Chain(layers...)
end

function score_training_samples(states, start_idx::Int, data_every::Int, max_samples::Int, rng)
    nt, _, ntraj = size(states)
    n = cld((nt - start_idx + 1) * ntraj, data_every)
    raw = Matrix{Float32}(undef, 2, n)
    cursor = 1
    flat = 1
    @inbounds for k in 1:ntraj, t in start_idx:nt
        if (flat - 1) % data_every == 0
            raw[1, cursor] = states[t, 1, k]
            raw[2, cursor] = states[t, 2, k]
            cursor += 1
        end
        flat += 1
    end
    raw = raw[:, 1:(cursor - 1)]
    if size(raw, 2) > max_samples
        raw = raw[:, randperm(rng, size(raw, 2))[1:max_samples]]
    end
    return raw
end

dsm_loss(model, batch, sigma, noise) =
    (sigma^2 / size(batch, 1)) * mean(sum(abs2, model(batch .+ noise) .+ noise ./ sigma^2; dims=1))

function train_score(data::Matrix{Float32}; sigma=0.05f0, widths=[128, 64], epochs=100,
        batch_size=4126, learning_rate=1e-4, final_learning_rate=learning_rate, antithetic=false,
        seed=20260406, verbose=true)
    rng = MersenneTwister(seed)
    Random.seed!(seed)
    model = build_score_mlp(widths)
    opt = Flux.setup(Flux.Adam(learning_rate), model)
    history = Float64[]
    for epoch in 1:epochs
        lr = learning_rate * (final_learning_rate / learning_rate)^((epoch - 1) / max(epochs - 1, 1))
        Flux.adjust!(opt, lr)
        perm = randperm(rng, size(data, 2))
        losses = Float64[]
        for start in 1:batch_size:size(data, 2)
            idx = perm[start:min(start + batch_size - 1, end)]
            batch = data[:, idx]
            noise = sigma .* randn(rng, Float32, size(batch))
            if antithetic
                batch = hcat(batch, batch)
                noise = hcat(noise, -noise)
            end
            l, g = Flux.withgradient(m -> dsm_loss(m, batch, sigma, noise), model)
            Flux.update!(opt, model, g[1])
            push!(losses, l)
        end
        push!(history, mean(losses))
        verbose && (epoch == 1 || epoch % 10 == 0) && @printf("score epoch %3d  loss %.6e\n", epoch, history[end])
    end
    return model, history
end

"""Evaluate the learned score on an `n×2` Float64 matrix of states."""
function eval_score(model, X::AbstractMatrix{Float64}; batch=262144)
    n = size(X, 1)
    out = Matrix{Float64}(undef, n, 2)
    for start in 1:batch:n
        stop = min(start + batch - 1, n)
        z = Float32.(permutedims(@view X[start:stop, :]))
        out[start:stop, :] .= permutedims(Float64.(model(z)))
    end
    return out
end

# -----------------------------------------------------------------------------
# Alternative stationary score: implicit (Hyvärinen) score matching on the class
# of gradients of polynomials, s = ∇g, g = Σ θ_ab u^a v^b (standardized u, v).
# The objective E[½|∇g|² + Δg] is quadratic in θ, so the estimate solves a
# linear system and satisfies E[∇m_j ⋅ ŝ] = −E[Δm_j] exactly for every monomial
# m_j of the class (the weak Stein identities of the class).
# -----------------------------------------------------------------------------

struct PolyScore
    mu::Vector{Float64}
    sd::Vector{Float64}
    exps::Vector{Tuple{Int, Int}}
    theta::Vector{Float64}
end

function poly_grad_lap(X::AbstractMatrix{Float64}, mu, sd, exps)
    u = (X[:, 1] .- mu[1]) ./ sd[1]
    v = (X[:, 2] .- mu[2]) ./ sd[2]
    n = size(X, 1)
    G1 = Matrix{Float64}(undef, n, length(exps))
    G2 = similar(G1)
    L = similar(G1)
    for (j, (a, b)) in enumerate(exps)
        ua = u .^ a; vb = v .^ b
        G1[:, j] .= a == 0 ? 0.0 : a .* u .^ (a - 1) .* vb ./ sd[1]
        G2[:, j] .= b == 0 ? 0.0 : b .* ua .* v .^ (b - 1) ./ sd[2]
        L[:, j] .= (a < 2 ? 0.0 : a * (a - 1) .* u .^ (a - 2) .* vb ./ sd[1]^2) .+
                   (b < 2 ? 0.0 : b * (b - 1) .* ua .* v .^ (b - 2) ./ sd[2]^2)
    end
    return G1, G2, L
end

"""Normal-equation sums (A, b, n) of the ISM objective over the rows of X."""
function ism_sums(X, mu, sd, exps)
    G1, G2, L = poly_grad_lap(X, mu, sd, exps)
    return transpose(G1) * G1 .+ transpose(G2) * G2, vec(sum(L; dims=1)), size(X, 1)
end

function fit_poly_score(A::Matrix{Float64}, b::Vector{Float64}, n, mu, sd, exps; ridge=1e-10)
    Am = A ./ n; bm = b ./ n
    θ = -((Am + ridge * tr(Am) / size(Am, 1) * I) \ bm)
    return PolyScore(collect(mu), collect(sd), exps, θ)
end

"""ISM objective E[½|∇g|² + Δg] of a fitted polynomial score on the rows of X."""
function ism_objective(ps::PolyScore, X)
    G1, G2, L = poly_grad_lap(X, ps.mu, ps.sd, ps.exps)
    s1 = G1 * ps.theta; s2 = G2 * ps.theta
    return mean(0.5 .* (s1 .^ 2 .+ s2 .^ 2) .+ L * ps.theta)
end

function eval_score(ps::PolyScore, X::AbstractMatrix{Float64}; batch=1_000_000)
    n = size(X, 1)
    out = Matrix{Float64}(undef, n, 2)
    for start in 1:batch:n
        stop = min(start + batch - 1, n)
        G1, G2, _ = poly_grad_lap(X[start:stop, :], ps.mu, ps.sd, ps.exps)
        out[start:stop, 1] .= G1 * ps.theta
        out[start:stop, 2] .= G2 * ps.theta
    end
    return out
end

# -----------------------------------------------------------------------------
# Polynomial basis for the mobility correction.
#
# Scalar functions are centered monomials of standardized coordinates
#     h_ab(z) = u^a v^b - E_p[u^a v^b],   u = (x-μx)/σx,  v = (y-μy)/σy,
# and matrix directions are T1 = e1e1ᵀ, T2 = e2e2ᵀ, T3 = e1e2ᵀ + e2e1ᵀ, T4 = J.
# A basis field is H_k = h_{a_k b_k} T_{ℓ_k}.
# -----------------------------------------------------------------------------

const JMAT = [0.0 -1.0; 1.0 0.0]
const TMATS = ([1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0], [0.0 1.0; 1.0 0.0], JMAT)
const TNAMES = ("T1", "T2", "T3", "J")

struct Standardization
    mu::Vector{Float64}
    sd::Vector{Float64}
end

struct BasisDir
    a::Int
    b::Int
    dir::Int            # 1,2,3 symmetric; 4 antisymmetric (J)
end

label(d::BasisDir) = string(TNAMES[d.dir], "·h", d.a, d.b)

"""All (a,b) with 1 ≤ a+b ≤ P, ordered by degree and then by decreasing a."""
monomial_exponents(P::Int) = [(deg - b, b) for deg in 1:P for b in 0:deg]

"""Full direction list: symmetric directions up to degree Ps, circulation up to degree Pr."""
function basis_directions(Ps::Int, Pr::Int)
    dirs = BasisDir[]
    for (a, b) in monomial_exponents(Ps), ℓ in 1:3
        push!(dirs, BasisDir(a, b, ℓ))
    end
    for (a, b) in monomial_exponents(Pr)
        push!(dirs, BasisDir(a, b, 4))
    end
    return dirs
end

"""Monomial means E[u^a v^b] up to total degree P (dictionary keyed by (a,b))."""
function monomial_means(Xs::AbstractMatrix{Float64}, st::Standardization, P::Int)
    u = (Xs[:, 1] .- st.mu[1]) ./ st.sd[1]
    v = (Xs[:, 2] .- st.mu[2]) ./ st.sd[2]
    return Dict((a, b) => mean(u .^ a .* v .^ b) for (a, b) in monomial_exponents(P))
end

"""h_ab and its physical gradient on the rows of X."""
function h_and_grad(X::AbstractMatrix{Float64}, st::Standardization, means::Dict, a::Int, b::Int)
    u = (X[:, 1] .- st.mu[1]) ./ st.sd[1]
    v = (X[:, 2] .- st.mu[2]) ./ st.sd[2]
    h = u .^ a .* v .^ b .- means[(a, b)]
    hx = a == 0 ? zeros(length(u)) : (a .* u .^ (a - 1) .* v .^ b) ./ st.sd[1]
    hy = b == 0 ? zeros(length(u)) : (b .* u .^ a .* v .^ (b - 1)) ./ st.sd[2]
    return h, hx, hy
end

# -----------------------------------------------------------------------------
# Initial-time observables φ_n with known gradients and Hessians.
# Coordinates are centered; quadratic tests use standardized coordinates.
# -----------------------------------------------------------------------------

struct PhiSpec
    name::String
    kind::Symbol          # :x, :y, :uu, :uv, :vv
end

const PHI_COORD = [PhiSpec("x", :x), PhiSpec("y", :y)]
const PHI_QUAD = [PhiSpec("u^2", :uu), PhiSpec("uv", :uv), PhiSpec("v^2", :vv)]
const PHI_CUBIC = [PhiSpec("u^3", :uuu), PhiSpec("u^2v", :uuv), PhiSpec("uv^2", :uvv), PhiSpec("v^3", :vvv)]

"""Return (value, grad_x, grad_y, H11, H12, H22) of φ on rows of X."""
function phi_eval(spec::PhiSpec, X, st::Standardization)
    n = size(X, 1)
    u = (X[:, 1] .- st.mu[1]) ./ st.sd[1]
    v = (X[:, 2] .- st.mu[2]) ./ st.sd[2]
    z = zeros(n)
    sx, sy = st.sd
    if spec.kind == :x
        return X[:, 1] .- st.mu[1], ones(n), z, z, z, z
    elseif spec.kind == :y
        return X[:, 2] .- st.mu[2], z, ones(n), z, z, z
    elseif spec.kind == :uu
        return u .^ 2, 2 .* u ./ sx, z, fill(2 / sx^2, n), z, z
    elseif spec.kind == :uv
        return u .* v, v ./ sx, u ./ sy, z, fill(1 / (sx * sy), n), z
    elseif spec.kind == :vv
        return v .^ 2, z, 2 .* v ./ sy, z, z, fill(2 / sy^2, n)
    elseif spec.kind == :uuu
        return u .^ 3, 3 .* u .^ 2 ./ sx, z, 6 .* u ./ sx^2, z, z
    elseif spec.kind == :uuv
        return u .^ 2 .* v, 2 .* u .* v ./ sx, u .^ 2 ./ sy, 2 .* v ./ sx^2, 2 .* u ./ (sx * sy), z
    elseif spec.kind == :uvv
        return u .* v .^ 2, v .^ 2 ./ sx, 2 .* u .* v ./ sy, z, 2 .* v ./ (sx * sy), 2 .* u ./ sy^2
    elseif spec.kind == :vvv
        return v .^ 3, z, 3 .* v .^ 2 ./ sy, z, z, 6 .* v ./ sy^2
    end
    error("unknown φ kind $(spec.kind)")
end

# -----------------------------------------------------------------------------
# Future-time observables ψ_m: raw monomials x^p y^q (as in the manuscript).
# -----------------------------------------------------------------------------

struct PsiSpec
    name::String
    px::Int
    py::Int
end

function psi_library(maxdeg::Int)
    out = PsiSpec[]
    for deg in 1:maxdeg, py in 0:deg
        px = deg - py
        nm = (px == 0 ? "" : px == 1 ? "x" : "x^$px") * (py == 0 ? "" : py == 1 ? "y" : "y^$py")
        push!(out, PsiSpec(nm, px, py))
    end
    return out
end

psi_values(spec::PsiSpec, X) = X[:, 1] .^ spec.px .* X[:, 2] .^ spec.py

# -----------------------------------------------------------------------------
# Response matrix R(z): for every initial test φ_n the columns are
#   q_{k,n} = L†_{H_k} φ_n   for all basis directions k,
#   e_{ij,n} = L†_{E_ij} φ_n for the four unit matrices (so that the constant
#              contribution L†_Φ φ_n = Σ Φ_ij e_{ij,n} can be formed for any Φ),
#   φ_n itself (for the lagged correlations C_mn).
# -----------------------------------------------------------------------------

struct ResponseLayout
    dirs::Vector{BasisDir}
    phis::Vector{PhiSpec}
    ncols_per_phi::Int
end

ResponseLayout(dirs, phis) = ResponseLayout(dirs, phis, length(dirs) + 4 + 1)
ncols(L::ResponseLayout) = L.ncols_per_phi * length(L.phis)
col_q(L::ResponseLayout, k::Int, n::Int) = (n - 1) * L.ncols_per_phi + k
col_e(L::ResponseLayout, i::Int, j::Int, n::Int) = (n - 1) * L.ncols_per_phi + length(L.dirs) + (i - 1) * 2 + j
col_phi(L::ResponseLayout, n::Int) = n * L.ncols_per_phi

function response_matrix(L::ResponseLayout, X, S, st::Standardization, means::Dict)
    n = size(X, 1)
    R = Matrix{Float64}(undef, n, ncols(L))
    s1 = @view S[:, 1]
    s2 = @view S[:, 2]
    # adjoint drift fields a_k = T_kᵀ (∇h + h s) and sym(T_k) weights
    acache = Vector{NTuple{3, Vector{Float64}}}(undef, length(L.dirs))
    for (k, d) in enumerate(L.dirs)
        h, hx, hy = h_and_grad(X, st, means, d.a, d.b)
        w1 = hx .+ h .* s1
        w2 = hy .+ h .* s2
        T = TMATS[d.dir]
        a1 = T[1, 1] .* w1 .+ T[2, 1] .* w2       # (Tᵀ w)_1
        a2 = T[1, 2] .* w1 .+ T[2, 2] .* w2       # (Tᵀ w)_2
        acache[k] = (a1, a2, h)
    end
    for (n_idx, φ) in enumerate(L.phis)
        val, gx, gy, H11, H12, H22 = phi_eval(φ, X, st)
        for (k, d) in enumerate(L.dirs)
            a1, a2, h = acache[k]
            T = TMATS[d.dir]
            symT = (T .+ T') ./ 2
            hesscontr = symT[1, 1] .* H11 .+ 2 .* symT[1, 2] .* H12 .+ symT[2, 2] .* H22
            R[:, col_q(L, k, n_idx)] .= a1 .* gx .+ a2 .* gy .+ h .* hesscontr
        end
        for i in 1:2, j in 1:2
            # E_ij constant: L† φ = (E_ijᵀ s)⋅∇φ + sym(E_ij):∇²φ ; (E_ijᵀ s)_j = s_i
            g = j == 1 ? gx : gy
            s = i == 1 ? s1 : s2
            Hij = (i == j) ? (i == 1 ? H11 : H22) : H12
            R[:, col_e(L, i, j, n_idx)] .= s .* g .+ Hij
        end
        R[:, col_phi(L, n_idx)] .= val
    end
    return R
end

# -----------------------------------------------------------------------------
# Per-trajectory lagged sums. Everything downstream is a ratio of these sums,
# so leave-one-trajectory-out (jackknife) replicates are exact and cheap.
# -----------------------------------------------------------------------------

struct LagSums
    lags_C::Vector{Int}              # support lags for correlations (saved steps)
    lags_B::Vector{Int}              # lags for design rows
    C::Array{Float64, 4}             # [lagC, ψ, φ, traj]   Σ ψ(t+ℓ) φ(t)
    NC::Matrix{Float64}              # [lagC, traj]
    BR::Array{Float64, 4}            # [lagB, ψ, Rcol, traj] Σ ψ(t+ℓ) R(t)
    NB::Matrix{Float64}              # [lagB, traj]
    RR::Array{Float64, 3}            # [Rcol, Rcol, traj] zero-lag Σ R Rᵀ
    Rsum::Matrix{Float64}            # [Rcol, traj]
    Psum::Matrix{Float64}            # [ψ, traj]
    XS::Array{Float64, 3}            # [2, 2, traj] Σ (x-μ) sᵀ (Stein check)
    N0::Vector{Float64}              # [traj]
end

"""
Accumulate lagged sums. `psis` and `phis_for_C` define the correlation library;
`R` columns are generated by `layout`. ψ values are centered by `psi_center`.
"""
function accumulate_lag_sums(states, start_idx::Int, score_model, st::Standardization, means::Dict,
        layout::ResponseLayout, psis::Vector{PsiSpec}, psi_center::Vector{Float64},
        lags_C::Vector{Int}, lags_B::Vector{Int}; extra_fn=nothing, nextra::Int=0, verbose=true)
    nt, _, ntraj = size(states)
    nψ = length(psis)
    nφ = length(layout.phis)
    nR = ncols(layout) + nextra
    C = zeros(length(lags_C), nψ, nφ, ntraj)
    NC = zeros(length(lags_C), ntraj)
    BR = zeros(length(lags_B), nψ, nR, ntraj)
    NB = zeros(length(lags_B), ntraj)
    RR = zeros(nR, nR, ntraj)
    Rsum = zeros(nR, ntraj)
    Psum = zeros(nψ, ntraj)
    XS = zeros(2, 2, ntraj)
    N0 = zeros(ntraj)
    phicols = [col_phi(layout, n) for n in 1:nφ]
    for k in 1:ntraj
        X = Matrix{Float64}(states[start_idx:nt, :, k])
        n = size(X, 1)
        S = eval_score(score_model, X)
        R = response_matrix(layout, X, S, st, means)
        if nextra > 0
            R = hcat(R, extra_fn(X, S))
        end
        Ψ = Matrix{Float64}(undef, n, nψ)
        for (m, p) in enumerate(psis)
            Ψ[:, m] .= psi_values(p, X) .- psi_center[m]
        end
        Φv = R[:, phicols]
        for (li, ℓ) in enumerate(lags_C)
            C[li, :, :, k] .= transpose(@view Ψ[(1 + ℓ):n, :]) * @view(Φv[1:(n - ℓ), :])
            NC[li, k] = n - ℓ
        end
        for (li, ℓ) in enumerate(lags_B)
            BR[li, :, :, k] .= transpose(@view Ψ[(1 + ℓ):n, :]) * @view(R[1:(n - ℓ), :])
            NB[li, k] = n - ℓ
        end
        RR[:, :, k] .= transpose(R) * R
        Rsum[:, k] .= vec(sum(R; dims=1))
        Psum[:, k] .= vec(sum(Ψ; dims=1))
        XS[:, :, k] .= transpose(X .- transpose(st.mu)) * S
        N0[k] = n
        verbose && @printf("  lag sums: trajectory %2d / %d\n", k, ntraj)
    end
    return LagSums(lags_C, lags_B, C, NC, BR, NB, RR, Rsum, Psum, XS, N0)
end

"""Replicate weights: `nothing` for the full sample, or the index of the trajectory left out."""
function reduce_traj(A::AbstractArray, N::AbstractArray, leave)
    d = ndims(A)
    if leave === nothing
        return dropdims(sum(A; dims=d); dims=d) ./ dropdims(sum(N; dims=ndims(N)); dims=ndims(N))
    end
    keep = setdiff(1:size(A, d), leave)
    As = dropdims(sum(selectdim(A, d, keep); dims=d); dims=d)
    Ns = dropdims(sum(selectdim(N, ndims(N), keep); dims=ndims(N)); dims=ndims(N))
    return As ./ Ns
end

# Means: C[lag, ψ, φ], BR[lag, ψ, col], RR[col, col], etc.
meanC(LS::LagSums, leave=nothing) = reduce_traj(LS.C, reshape(LS.NC, size(LS.NC, 1), 1, 1, size(LS.NC, 2)), leave)
meanBR(LS::LagSums, leave=nothing) = reduce_traj(LS.BR, reshape(LS.NB, size(LS.NB, 1), 1, 1, size(LS.NB, 2)), leave)
meanRR(LS::LagSums, leave=nothing) = reduce_traj(LS.RR, reshape(LS.N0, 1, 1, :), leave)
meanR(LS::LagSums, leave=nothing) = reduce_traj(LS.Rsum, reshape(LS.N0, 1, :), leave)
meanXS(LS::LagSums, leave=nothing) = reduce_traj(LS.XS, reshape(LS.N0, 1, 1, :), leave)

# -----------------------------------------------------------------------------
# Local-polynomial derivative of an equally spaced correlation curve
# (degree p, Gaussian kernel truncated at |v| ≤ 4, bandwidth h): a fixed linear
# functional, so it commutes with the jackknife.
# -----------------------------------------------------------------------------

function localpoly_derivative_weights(support_lags::Vector{Int}, dtsave::Float64, target_lag::Int;
        degree::Int=3, bandwidth_steps::Float64=3.0, cutoff::Float64=4.0)
    h = bandwidth_steps * dtsave
    τ = support_lags .* dtsave
    τs = target_lag * dtsave
    v = (τ .- τs) ./ h
    sel = findall(abs.(v) .<= cutoff)
    length(sel) >= degree + 2 || error("not enough support lags around lag $target_lag")
    K = exp.(-v[sel] .^ 2 ./ 2)
    Xd = hcat([v[sel] .^ q ./ factorial(q) for q in 0:degree]...)
    A = Xd' * Diagonal(K) * Xd
    coeffmap = A \ (Xd' * Diagonal(K))
    w = zeros(length(support_lags))
    w[sel] .= coeffmap[2, :] ./ h
    return w
end

"""Derivative curves Ċ[lagB, ψ, φ] from C[lagC, ψ, φ]."""
function cdot_at(Cmean::Array{Float64, 3}, lags_C::Vector{Int}, targets::Vector{Int}, dtsave::Float64; kw...)
    out = zeros(length(targets), size(Cmean, 2), size(Cmean, 3))
    for (i, ℓ) in enumerate(targets)
        w = localpoly_derivative_weights(lags_C, dtsave, ℓ; kw...)
        for m in axes(Cmean, 2), n in axes(Cmean, 3)
            out[i, m, n] = dot(w, @view Cmean[:, m, n])
        end
    end
    return out
end

# -----------------------------------------------------------------------------
# Jackknife helpers
# -----------------------------------------------------------------------------

"""Jackknife standard error of a vector/matrix-valued statistic."""
function jackknife_se(full, reps::Vector)
    n = length(reps)
    rbar = sum(reps) ./ n
    return sqrt.((n - 1) / n .* sum(r -> (r .- rbar) .^ 2, reps))
end

"""Jackknife spectral-norm error ‖Â₋ᵢ − Â‖₂ aggregated as in the jackknife SE."""
function jackknife_opnorm(full::AbstractMatrix, reps::Vector)
    n = length(reps)
    rbar = sum(reps) ./ n
    return sqrt((n - 1) / n * sum(r -> opnorm(r .- rbar)^2, reps))
end

# -----------------------------------------------------------------------------
# Reference mobility (diagnostics only, never used in the fit)
# -----------------------------------------------------------------------------

"""D_ref = B Bᵀ/2 entries at the rows of X."""
function dref_entries(X, meta)
    n = size(X, 1)
    d11 = Vector{Float64}(undef, n); d12 = similar(d11); d22 = similar(d11)
    @inbounds for i in 1:n
        x, y = X[i, 1], X[i, 2]
        b11 = meta.B0[1, 1] + x * meta.B1[1, 1] + y * meta.B2[1, 1]
        b12 = meta.B0[1, 2] + x * meta.B1[1, 2] + y * meta.B2[1, 2]
        b21 = meta.B0[2, 1] + x * meta.B1[2, 1] + y * meta.B2[2, 1]
        b22 = meta.B0[2, 2] + x * meta.B1[2, 2] + y * meta.B2[2, 2]
        d11[i] = 0.5 * (b11^2 + b12^2)
        d12[i] = 0.5 * (b11 * b21 + b12 * b22)
        d22[i] = 0.5 * (b21^2 + b22^2)
    end
    return d11, d12, d22
end

"""Analytic row divergence of D_ref."""
function dref_divergence(X, meta)
    B0, B1, B2 = meta.B0, meta.B1, meta.B2
    n = size(X, 1)
    out = Matrix{Float64}(undef, n, 2)
    @inbounds for i in 1:n
        x, y = X[i, 1], X[i, 2]
        B = B0 .+ x .* B1 .+ y .* B2
        # ∂x D = (B1 Bᵀ + B B1ᵀ)/2, ∂y D = (B2 Bᵀ + B B2ᵀ)/2
        Dx = 0.5 .* (B1 * B' .+ B * B1')
        Dy = 0.5 .* (B2 * B' .+ B * B2')
        out[i, 1] = Dx[1, 1] + Dy[1, 2]
        out[i, 2] = Dx[2, 1] + Dy[2, 2]
    end
    return out
end

"""
Diagnostic circulation r_ref solving J∇(p r) = p v with v = f − D s − ∇⋅D, by
ridge-regularized least squares on a grid (same construction as fit_dm.jl).
Returns (xgrid, ygrid, rgrid).
"""
function estimate_r_field(score_model, meta, xr::Tuple, yr::Tuple; nx=160, ny=160, ridge=1e-6)
    xg = collect(range(xr[1], xr[2], length=nx))
    yg = collect(range(yr[1], yr[2], length=ny))
    P = Matrix{Float64}(undef, nx * ny, 2)
    c = 1
    for j in 1:ny, i in 1:nx
        P[c, 1] = xg[i]; P[c, 2] = yg[j]; c += 1
    end
    S = eval_score(score_model, P)
    d11, d12, d22 = dref_entries(P, meta)
    divD = dref_divergence(P, meta)
    g1 = Vector{Float64}(undef, nx * ny); g2 = similar(g1)
    for c in 1:(nx * ny)
        x, y = P[c, 1], P[c, 2]
        f1 = -x^3 - x * y^2 - x - meta.omega * y
        f2 = -y^3 - x^2 * y - y + meta.omega * x
        g1[c] = f1 - (d11[c] * S[c, 1] + d12[c] * S[c, 2]) - divD[c, 1]
        g2[c] = f2 - (d12[c] * S[c, 1] + d22[c] * S[c, 2]) - divD[c, 2]
    end
    # f − D s − ∇⋅D = J(∇r + r s):  row 1 = −(∂y r + r s2), row 2 = ∂x r + r s1
    # (fit_dm.jl writes the same system with the opposite sign convention for r;
    #  here r is defined by R = r J.)
    dx = xg[2] - xg[1]; dy = yg[2] - yg[1]
    lin(i, j) = i + (j - 1) * nx
    rows = Int[]; cols = Int[]; vals = Float64[]; b = zeros(2 * nx * ny)
    stencil(i, n, h) = i == 1 ? ([1, 2, 3], [-3 / (2h), 4 / (2h), -1 / (2h)]) :
                       i == n ? ([n, n - 1, n - 2], [3 / (2h), -4 / (2h), 1 / (2h)]) :
                       ([i + 1, i - 1], [1 / (2h), -1 / (2h)])
    row = 1
    for j in 1:ny, i in 1:nx
        k = lin(i, j)
        idx, co = stencil(j, ny, dy)
        for (jj, cc) in zip(idx, co)
            push!(rows, row); push!(cols, lin(i, jj)); push!(vals, -cc)
        end
        push!(rows, row); push!(cols, k); push!(vals, -S[k, 2])
        b[row] = g1[k]; row += 1
        idx, co = stencil(i, nx, dx)
        for (ii, cc) in zip(idx, co)
            push!(rows, row); push!(cols, lin(ii, j)); push!(vals, cc)
        end
        push!(rows, row); push!(cols, k); push!(vals, S[k, 1])
        b[row] = g2[k]; row += 1
    end
    A = sparse_from(rows, cols, vals, 2 * nx * ny, nx * ny)
    H = A' * A + ridge * I
    r = H \ (A' * b)
    return xg, yg, reshape(r, nx, ny)
end

# small sparse helper (avoids a SparseArrays import at module level)
using SparseArrays
sparse_from(r, c, v, m, n) = sparse(r, c, v, m, n)

function bilinear(grid::Matrix{Float64}, xg, yg, x::Float64, y::Float64)
    xc = clamp(x, xg[1], xg[end]); yc = clamp(y, yg[1], yg[end])
    i = clamp(searchsortedfirst(xg, xc), 2, length(xg)); j = clamp(searchsortedfirst(yg, yc), 2, length(yg))
    tx = (xc - xg[i - 1]) / (xg[i] - xg[i - 1]); ty = (yc - yg[j - 1]) / (yg[j] - yg[j - 1])
    return (1 - tx) * (1 - ty) * grid[i - 1, j - 1] + tx * (1 - ty) * grid[i, j - 1] +
           (1 - tx) * ty * grid[i - 1, j] + tx * ty * grid[i, j]
end

include(joinpath(@__DIR__, "..", "..", "..", "scores", "EnergyScore.jl"))
"""Local energy network of `scores/` (implicit score matching), evaluated as a callable on 2 × n states."""
load_energy_score(path) = EnergyScore.load_stationary(path)
include("calibration.jl")
include("forward.jl")
include("grid.jl")

end # module
