"""
    SpinFixedBasis

Mobility calibration for the periodic soft-spin stochastic Landau–Lifshitz chain.
Onsite tensor fields, coordinate tests, eleven future-observable families and
translation averages define the lagged equations. Local polynomial derivatives
and weighted least squares determine coefficients with trajectory jackknife errors.

States are `states[time, site, component, trajectory]` (Float32).
"""
module SpinFixedBasis

using HDF5
using LinearAlgebra
using Printf
using Random
using Statistics

const NC = 3

# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

function load_spin(path)
    times = Float64.(h5read(path, "/trajectories/time"))
    states = h5read(path, "/trajectories/states")          # time × site × comp × traj
    meta = Dict{String, Any}()
    h5open(path, "r") do f
        for k in keys(f["metadata"])
            meta[k] = read(f["metadata/$k"])
        end
    end
    return times, states, meta
end

burnin_start_index(nsaved::Int, frac::Float64) = clamp(1 + floor(Int, frac * (nsaved - 1)), 1, nsaved)
periodic(i, N) = mod1(i, N)

# -----------------------------------------------------------------------------
# Structural stationary score by implicit score matching
# Features per site (vector fields f_j,i) and their onsite divergences ∇_{m_i}⋅f_j,i.
#   :struct   = [m, ρ m, u, a]                (the Gibbs form; 4 coefficients)
#   :extended = [m, ρ m, ρ² m, u, a, ρ a]     (adds two terms absent from the Gibbs form)
# -----------------------------------------------------------------------------

score_feature_names(kind::Symbol) = kind == :struct ? ["m", "rho m", "u", "a"] :
    ["m", "rho m", "rho^2 m", "u", "a", "rho a"]

"""Fill F[j, c, i] (feature j, component c, site i) and divergence δ[j] summed over sites, for one state."""
@inline function score_features!(F, X, t, N, kind::Symbol)
    divs = zeros(size(F, 1))
    @inbounds for i in 1:N
        im = periodic(i - 1, N); ip = periodic(i + 1, N)
        m1, m2, m3 = Float64(X[t, i, 1]), Float64(X[t, i, 2]), Float64(X[t, i, 3])
        ρ = m1^2 + m2^2 + m3^2
        u1 = X[t, im, 1] + X[t, ip, 1] - 2m1
        u2 = X[t, im, 2] + X[t, ip, 2] - 2m2
        u3 = X[t, im, 3] + X[t, ip, 3] - 2m3
        if kind == :struct
            F[1, 1, i] = m1; F[1, 2, i] = m2; F[1, 3, i] = m3; divs[1] += 3
            F[2, 1, i] = ρ * m1; F[2, 2, i] = ρ * m2; F[2, 3, i] = ρ * m3; divs[2] += 5ρ
            F[3, 1, i] = u1; F[3, 2, i] = u2; F[3, 3, i] = u3; divs[3] += -6
            F[4, 1, i] = 0; F[4, 2, i] = 0; F[4, 3, i] = m3; divs[4] += 1
        else
            F[1, 1, i] = m1; F[1, 2, i] = m2; F[1, 3, i] = m3; divs[1] += 3
            F[2, 1, i] = ρ * m1; F[2, 2, i] = ρ * m2; F[2, 3, i] = ρ * m3; divs[2] += 5ρ
            F[3, 1, i] = ρ^2 * m1; F[3, 2, i] = ρ^2 * m2; F[3, 3, i] = ρ^2 * m3; divs[3] += 7ρ^2
            F[4, 1, i] = u1; F[4, 2, i] = u2; F[4, 3, i] = u3; divs[4] += -6
            F[5, 1, i] = 0; F[5, 2, i] = 0; F[5, 3, i] = m3; divs[5] += 1
            F[6, 1, i] = 0; F[6, 2, i] = 0; F[6, 3, i] = ρ * m3; divs[6] += ρ + 2m3^2
        end
    end
    return divs
end

"""Per-trajectory ISM normal-equation sums (A[:, :, k], b[:, k], n[k])."""
function ism_sums(states, start::Int, kind::Symbol)
    nt, N, _, ntraj = size(states)
    nf = length(score_feature_names(kind))
    A = zeros(nf, nf, ntraj); b = zeros(nf, ntraj); n = zeros(ntraj)
    Threads.@threads for k in 1:ntraj
        X = @view states[:, :, :, k]
        F = zeros(nf, NC, N)
        Ak = zeros(nf, nf); bk = zeros(nf)
        for t in start:nt
            d = score_features!(F, X, t, N, kind)
            Fm = reshape(F, nf, :)
            mul!(Ak, Fm, transpose(Fm), 1.0, 1.0)
            bk .+= d
        end
        A[:, :, k] .= Ak; b[:, k] .= bk; n[k] = (nt - start + 1)
    end
    return A, b, n
end

"""β = −A⁻¹ b from summed (or leave-one-out) sums."""
ism_solve(A, b) = -(A \ b)

"""Score s_i(m) = Σ_j β_j f_j,i for one state (writes S[i, c])."""
function score_state!(S, F, X, t, N, β, kind)
    score_features!(F, X, t, N, kind)
    @inbounds for i in 1:N, c in 1:NC
        acc = 0.0
        for j in eachindex(β)
            acc += β[j] * F[j, c, i]
        end
        S[i, c] = acc
    end
    return S
end

# -----------------------------------------------------------------------------
# Future observables: coordinate family m and the eleven families of the notes.
# Families: 1 m, 2–4 b_k(ρ) m, 5 u, 6 T u, 7 P u, 8 C u, 9 a, 10 T a, 11 P a, 12 C a.
# -----------------------------------------------------------------------------

const FAMILY_NAMES = ["m", "b0 m", "b1 m", "b2 m", "u", "T u", "P u", "C u", "a", "T a", "P a", "C a"]
const NFAM = 12

"""Gram–Schmidt coefficients rb[k, :] of b_k(ρ) = Σ_q rb[k,q] ρ^(q−1), orthonormal under the stationary law of ρ."""
function radial_basis(states, start; stride=7)
    nt, N, _, ntraj = size(states)
    ρs = Float64[]
    for k in 1:ntraj, t in start:stride:nt, i in 1:N
        push!(ρs, Float64(states[t, i, 1, k])^2 + Float64(states[t, i, 2, k])^2 + Float64(states[t, i, 3, k])^2)
    end
    mon = hcat(ones(length(ρs)), ρs, ρs .^ 2)
    coeffs = zeros(3, 3); orth = Vector{Vector{Float64}}()
    for k in 1:3
        v = copy(mon[:, k]); c = zeros(3); c[k] = 1
        for j in 1:length(orth)
            p = mean(v .* orth[j]); v .-= p .* orth[j]; c .-= p .* coeffs[j, :]
        end
        nrm = sqrt(mean(abs2, v)); coeffs[k, :] .= c ./ nrm; push!(orth, v ./ nrm)
    end
    return coeffs
end

cross3(a1, a2, a3, b1, b2, b3) = (a2 * b3 - a3 * b2, a3 * b1 - a1 * b3, a1 * b2 - a2 * b1)

"""
Fill Ψ[t, col] for one trajectory window; columns ordered (family, component, site):
col = ((A−1)·3 + (c−1))·N + i.
"""
function future_features!(Ψ, X, t0, t1, N, rb)
    @inbounds for (row, t) in enumerate(t0:t1), i in 1:N
        im = periodic(i - 1, N); ip = periodic(i + 1, N)
        x = (Float64(X[t, i, 1]), Float64(X[t, i, 2]), Float64(X[t, i, 3]))
        lap = ntuple(c -> Float64(X[t, ip, c]) + Float64(X[t, im, c]) - 2x[c], 3)
        r2 = x[1]^2 + x[2]^2 + x[3]^2
        rbv = ntuple(k -> rb[k, 1] + rb[k, 2] * r2 + rb[k, 3] * r2^2, 3)
        udot = x[1] * lap[1] + x[2] * lap[2] + x[3] * lap[3]
        Tu = ntuple(c -> r2 * lap[c] - x[c] * udot, 3)
        Pu = ntuple(c -> x[c] * udot, 3)
        Cu = cross3(x..., lap...)
        an = (0.0, 0.0, x[3]); adot = x[3]^2
        Ta = ntuple(c -> r2 * an[c] - x[c] * adot, 3)
        Pa = ntuple(c -> x[c] * adot, 3)
        Ca = cross3(x..., an...)
        fams = (x, ntuple(c -> rbv[1] * x[c], 3), ntuple(c -> rbv[2] * x[c], 3), ntuple(c -> rbv[3] * x[c], 3),
                lap, Tu, Pu, Cu, an, Ta, Pa, Ca)
        for A in 1:NFAM, c in 1:NC
            Ψ[row, ((A - 1) * NC + (c - 1)) * N + i] = fams[A][c]
        end
    end
    return Ψ
end

# -----------------------------------------------------------------------------
# Initial-time responses for coordinate tests, per site (groups g, components d):
#   g=1 m (for correlations), g=2 s, g=3 T s − 2m, g=4 P s + 4m, g=5 −C s = −m × s.
# Column: ((g−1)·3 + (d−1))·N + i.
# -----------------------------------------------------------------------------

const NGROUP = 5
const GROUP_NAMES = ["m", "s", "T s - 2m", "P s + 4m", "-m x s"]

function response_features!(R, X, t0, t1, N, β, kind)
    nf = length(β)
    F = zeros(nf, NC, N); S = zeros(N, NC)
    @inbounds for (row, t) in enumerate(t0:t1)
        score_state!(S, F, X, t, N, β, kind)
        for i in 1:N
            m = (Float64(X[t, i, 1]), Float64(X[t, i, 2]), Float64(X[t, i, 3]))
            s = (S[i, 1], S[i, 2], S[i, 3])
            ρ = m[1]^2 + m[2]^2 + m[3]^2
            ms = m[1] * s[1] + m[2] * s[2] + m[3] * s[3]
            Ts = ntuple(c -> ρ * s[c] - m[c] * ms - 2m[c], 3)
            Ps = ntuple(c -> m[c] * ms + 4m[c], 3)
            Cs = cross3(m..., s...)
            grp = (m, s, Ts, Ps, ntuple(c -> -Cs[c], 3))
            for g in 1:NGROUP, d in 1:NC
                R[row, ((g - 1) * NC + (d - 1)) * N + i] = grp[g][d]
            end
        end
    end
    return R
end

"""
Translation-averaged lagged sums for one trajectory:
  L[ℓ, A, c, g, d, r] = Σ_t Σ_i Ψ_{A,c,i}(t+ℓ) R_{g,d,i+r}(t),
same-time same-site response products G[g,d,g',d'] = Σ_t Σ_i R_{g,d,i} R_{g',d',i},
mean tensors and Stein sums.
"""
function trajectory_sums(X, start::Int, lags::Vector{Int}, rb, β, kind; chunk=50_000)
    nt, N, _, _ = size(X)
    T = nt - start + 1
    Ψ = Matrix{Float64}(undef, T, NFAM * NC * N)
    R = Matrix{Float64}(undef, T, NGROUP * NC * N)
    # features in chunks over time (threaded)
    ranges = [(a, min(a + chunk - 1, nt)) for a in start:chunk:nt]
    Threads.@threads for q in eachindex(ranges)
        a, b = ranges[q]
        rows = (a - start + 1):(b - start + 1)
        future_features!(view(Ψ, rows, :), X, a, b, N, rb)
        response_features!(view(R, rows, :), X, a, b, N, β, kind)
    end
    L = zeros(length(lags), NFAM, NC, NGROUP, NC, N)
    full = Matrix{Float64}(undef, size(Ψ, 2), size(R, 2))
    for (li, ℓ) in enumerate(lags)
        mul!(full, transpose(@view Ψ[(1 + ℓ):T, :]), @view R[1:(T - ℓ), :])
        @inbounds for A in 1:NFAM, c in 1:NC, g in 1:NGROUP, d in 1:NC, r in 0:(N - 1)
            acc = 0.0
            for i in 1:N
                acc += full[((A - 1) * NC + (c - 1)) * N + i, ((g - 1) * NC + (d - 1)) * N + periodic(i + r, N)]
            end
            L[li, A, c, g, d, r + 1] = acc
        end
    end
    counts = [Float64(T - ℓ) for ℓ in lags]
    # same-site response Gram (over sites and times)
    G = zeros(NGROUP * NC, NGROUP * NC)
    RR = transpose(R) * R
    for i in 1:N, a in 1:(NGROUP * NC), b in 1:(NGROUP * NC)
        G[a, b] += RR[(a - 1) * N + i, (b - 1) * N + i]
    end
    psisum = vec(sum(Ψ; dims=1))
    rsum = vec(sum(R; dims=1))
    # mean tensors E[m mᵀ] and E[ρ] per site-time; Stein Σ m sᵀ
    MM = zeros(3, 3); ρsum = 0.0; Stein = zeros(3, 3)
    for c in 1:3, d in 1:3, i in 1:N
        MM[c, d] += dot(view(R, :, (c - 1) * N + i), view(R, :, (d - 1) * N + i))
        Stein[c, d] += dot(view(R, :, (c - 1) * N + i), view(R, :, ((NC + d) - 1) * N + i))
    end
    ρsum = tr(MM)
    return (L=L, counts=counts, G=G, n=Float64(T), psisum=psisum, rsum=rsum, MM=MM, ρsum=ρsum, Stein=Stein)
end

"""
Translation-averaged lagged sums of the initial-time responses taken as future observables, for one trajectory:
  RR[ℓ, g, d, g', e, r] = Σ_t Σ_i R_{g,d,i}(t+ℓ) R_{g',e,i+r}(t),
with the groups of `response_features!` (g = 1 is the coordinate m, g = 2..5 the responses of I, T, P, C).
"""
function response_lagged_sums(X, start::Int, lags::Vector{Int}, β, kind; chunk=50_000)
    nt, N, _, _ = size(X)
    T = nt - start + 1
    R = Matrix{Float64}(undef, T, NGROUP * NC * N)
    ranges = [(a, min(a + chunk - 1, nt)) for a in start:chunk:nt]
    Threads.@threads for q in eachindex(ranges)
        a, b = ranges[q]
        response_features!(view(R, (a - start + 1):(b - start + 1), :), X, a, b, N, β, kind)
    end
    RR = zeros(length(lags), NGROUP, NC, NGROUP, NC, N)
    full = Matrix{Float64}(undef, size(R, 2), size(R, 2))
    for (li, ℓ) in enumerate(lags)
        mul!(full, transpose(@view R[(1 + ℓ):T, :]), @view R[1:(T - ℓ), :])
        @inbounds for g in 1:NGROUP, d in 1:NC, g2 in 1:NGROUP, e in 1:NC, r in 0:(N - 1)
            acc = 0.0
            for i in 1:N
                acc += full[((g - 1) * NC + (d - 1)) * N + i, ((g2 - 1) * NC + (e - 1)) * N + periodic(i + r, N)]
            end
            RR[li, g, d, g2, e, r + 1] = acc
        end
    end
    return (RR=RR, counts=[Float64(T - ℓ) for ℓ in lags], n=Float64(T), rsum=vec(sum(R; dims=1)))
end

include("spin_forward.jl")
include("generic.jl")

end # module
