# Generic libraries for the soft-spin chain: a library of local log-density terms for the stationary score and a
# library of onsite tensor fields for the mobility, both built only from the symmetries visible in the data
# (translation invariance along the chain and rotation about the z axis).

# -----------------------------------------------------------------------------
# Score library: log p = Σ_j β_j Σ_i φ_j, with onsite terms ϱ^a m_z^b (1 ≤ 2a+b ≤ 6) and nearest-neighbor pair
# terms built from u = m⊥·m'⊥, w = m_z m'_z, χ = (m × m')_z, and the lengths ϱ, ϱ'.
# -----------------------------------------------------------------------------

const PAIR_TERMS = (:u, :w, :chi, :u2, :w2, :uw, :rr)

function score_library()
    terms = Any[]
    for d in 1:6, a in 0:(d ÷ 2)
        b = d - 2a
        push!(terms, (:onsite, a, b))
    end
    for p in PAIR_TERMS
        push!(terms, (:pair, p))
    end
    return terms
end

function score_term_name(t)
    if t[1] == :onsite
        a, b = t[2], t[3]
        s = String[]
        a > 0 && push!(s, a == 1 ? "rho" : "rho^$a")
        b > 0 && push!(s, b == 1 ? "mz" : "mz^$b")
        return join(s, " ")
    end
    return Dict(:u => "u", :w => "w", :chi => "chi", :u2 => "u^2", :w2 => "w^2", :uw => "u w", :rr => "rho rho'")[t[2]]
end

@inline ipow(x, n) = n < 0 ? 0.0 : (n == 0 ? 1.0 : x^n)

"""Gradient features F[j, c, i] = ∂_{m_{i,c}} Σ_k φ_j and total Laplacians lap[j] for frame t of X (time × site × comp)."""
function score_features!(F, lap, X, t, N, terms)
    fill!(F, 0.0); fill!(lap, 0.0)
    @inbounds for i in 1:N
        m1, m2, m3 = Float64(X[t, i, 1]), Float64(X[t, i, 2]), Float64(X[t, i, 3])
        ρ = m1^2 + m2^2 + m3^2; z = m3
        ip = mod1(i + 1, N)
        n1, n2, n3 = Float64(X[t, ip, 1]), Float64(X[t, ip, 2]), Float64(X[t, ip, 3])
        ρn = n1^2 + n2^2 + n3^2
        for (j, tm) in enumerate(terms)
            if tm[1] == :onsite
                a, b = tm[2], tm[3]
                fr = a * ipow(ρ, a - 1) * ipow(z, b)
                fz = b * ipow(ρ, a) * ipow(z, b - 1)
                frr = a * (a - 1) * ipow(ρ, a - 2) * ipow(z, b)
                frz = a * b * ipow(ρ, a - 1) * ipow(z, b - 1)
                fzz = b * (b - 1) * ipow(ρ, a) * ipow(z, b - 2)
                F[j, 1, i] += 2fr * m1; F[j, 2, i] += 2fr * m2; F[j, 3, i] += 2fr * m3 + fz
                lap[j] += 6fr + 4ρ * frr + 4z * frz + fzz
            else
                p = tm[2]
                u = m1 * n1 + m2 * n2; w = m3 * n3
                if p == :u
                    gm = (n1, n2, 0.0); gn = (m1, m2, 0.0); L = 0.0
                elseif p == :w
                    gm = (0.0, 0.0, n3); gn = (0.0, 0.0, m3); L = 0.0
                elseif p == :chi
                    gm = (n2, -n1, 0.0); gn = (-m2, m1, 0.0); L = 0.0
                elseif p == :u2
                    gm = (2u * n1, 2u * n2, 0.0); gn = (2u * m1, 2u * m2, 0.0); L = 2(n1^2 + n2^2 + m1^2 + m2^2)
                elseif p == :w2
                    gm = (0.0, 0.0, 2w * n3); gn = (0.0, 0.0, 2w * m3); L = 2(n3^2 + m3^2)
                elseif p == :uw
                    gm = (w * n1, w * n2, u * n3); gn = (w * m1, w * m2, u * m3); L = 0.0
                else   # :rr
                    gm = (2ρn * m1, 2ρn * m2, 2ρn * m3); gn = (2ρ * n1, 2ρ * n2, 2ρ * n3); L = 6ρn + 6ρ
                end
                F[j, 1, i] += gm[1]; F[j, 2, i] += gm[2]; F[j, 3, i] += gm[3]
                F[j, 1, ip] += gn[1]; F[j, 2, ip] += gn[2]; F[j, 3, ip] += gn[3]
                lap[j] += L
            end
        end
    end
    return F
end

"""Per-trajectory implicit-score-matching sums A[:, :, k] = Σ_t Σ_{i,c} F F^T and b[:, k] = Σ_t lap, over frames start:stride:nt."""
function generic_ism_sums(states, start::Int, terms; stride=1)
    nt, N, _, ntraj = size(states)
    nf = length(terms)
    A = zeros(nf, nf, ntraj); b = zeros(nf, ntraj); n = zeros(ntraj)
    Threads.@threads for k in 1:ntraj
        X = @view states[:, :, :, k]
        F = zeros(nf, 3, N); lap = zeros(nf)
        Ak = zeros(nf, nf); bk = zeros(nf); cnt = 0
        for t in start:stride:nt
            score_features!(F, lap, X, t, N, terms)
            Fm = reshape(F, nf, :)
            mul!(Ak, Fm, transpose(Fm), 1.0, 1.0)
            bk .+= lap; cnt += 1
        end
        A[:, :, k] .= Ak; b[:, k] .= bk; n[k] = cnt
    end
    return A, b, n
end

"""Score S[i, c] of frame t with coefficients β on the library terms (zeros are skipped)."""
function generic_score!(S, F, lap, X, t, N, terms, β)
    score_features!(F, lap, X, t, N, terms)
    fill!(S, 0.0)
    @inbounds for j in eachindex(β)
        β[j] == 0 && continue
        for i in 1:N, c in 1:3
            S[i, c] += β[j] * F[j, c, i]
        end
    end
    return S
end

# -----------------------------------------------------------------------------
# Mobility library: onsite fields F = p(ϱ, m_z) G(m), with the generators G ∈ {I, e e^T, [e]×} (degree 0),
# {sym(m e^T), [m]×, [m×e]×} (degree 1), {m m^T} (degree 2), e = e_z, and the scalars p ∈ {1, m_z, ϱ, m_z²}, of
# total degree at most two in m. [v]× denotes the matrix of u ↦ v × u.
# -----------------------------------------------------------------------------

const MOB_GENERATORS = [(:I, 0), (:Z, 0), (:Ae, 0), (:S, 1), (:C, 1), (:W, 1), (:P, 2)]
const MOB_SCALARS = [(:one, 0), (:z, 1), (:rho, 2), (:z2, 2)]

function mobility_library()
    lib = Tuple{Symbol, Symbol}[]
    for (g, dg) in MOB_GENERATORS, (p, dp) in MOB_SCALARS
        dg + dp <= 2 && push!(lib, (p, g))
    end
    return lib
end

function mobility_field_name(f)
    p, g = f
    ps = Dict(:one => "", :z => "m_z ", :rho => "rho ", :z2 => "m_z^2 ")[p]
    gs = Dict(:I => "I", :Z => "e e^T", :Ae => "[e]x", :S => "sym(m e^T)", :C => "[m]x", :W => "[m x e]x", :P => "m m^T")[g]
    return ps * gs
end

# 3×3 matrices are row-major 9-tuples and vectors 3-tuples, so that the inner loops do not allocate.
@inline crossmat(v) = (0.0, -v[3], v[2], v[3], 0.0, -v[1], -v[2], v[1], 0.0)
@inline matvec(G, v) = (G[1] * v[1] + G[2] * v[2] + G[3] * v[3], G[4] * v[1] + G[5] * v[2] + G[6] * v[3],
                        G[7] * v[1] + G[8] * v[2] + G[9] * v[3])
@inline mattvec(G, v) = (G[1] * v[1] + G[4] * v[2] + G[7] * v[3], G[2] * v[1] + G[5] * v[2] + G[8] * v[3],
                         G[3] * v[1] + G[6] * v[2] + G[9] * v[3])
const ZERO3 = (0.0, 0.0, 0.0)

"""Generator G(m), its column divergence (∇·G^T)_j = Σ_i ∂_i G_ij, and its row divergence (∇·G)_i = Σ_j ∂_j G_ij."""
@inline function generator(g::Symbol, m)
    if g === :I
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), ZERO3, ZERO3
    elseif g === :Z
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), ZERO3, ZERO3
    elseif g === :Ae
        return crossmat((0.0, 0.0, 1.0)), ZERO3, ZERO3
    elseif g === :S          # (m e^T + e m^T)/2
        return (0.0, 0.0, m[1] / 2, 0.0, 0.0, m[2] / 2, m[1] / 2, m[2] / 2, m[3]), (0.0, 0.0, 2.0), (0.0, 0.0, 2.0)
    elseif g === :C
        return crossmat(m), ZERO3, ZERO3
    elseif g === :W          # [m × e_z]×
        return crossmat((m[2], -m[1], 0.0)), (0.0, 0.0, -2.0), (0.0, 0.0, 2.0)
    else                     # :P = m m^T
        return (m[1] * m[1], m[1] * m[2], m[1] * m[3], m[2] * m[1], m[2] * m[2], m[2] * m[3],
                m[3] * m[1], m[3] * m[2], m[3] * m[3]), (4m[1], 4m[2], 4m[3]), (4m[1], 4m[2], 4m[3])
    end
end

@inline function scalar(p::Symbol, m)
    p === :one && return 1.0, ZERO3
    p === :z && return m[3], (0.0, 0.0, 1.0)
    p === :rho && return m[1]^2 + m[2]^2 + m[3]^2, (2m[1], 2m[2], 2m[3])
    return m[3]^2, (0.0, 0.0, 2m[3])
end

"""Field F = p G at the state m, with its column and row divergences."""
@inline function mobility_field(f, m)
    G, cg, rg = generator(f[2], m)
    s, ds = scalar(f[1], m)
    a = mattvec(G, ds); b = matvec(G, ds)
    return map(x -> s * x, G), (a[1] + s * cg[1], a[2] + s * cg[2], a[3] + s * cg[3]),
           (b[1] + s * rg[1], b[2] + s * rg[2], b[3] + s * rg[3])
end

"""Finite-difference check of the analytic divergences of every field."""
function check_mobility_divergences(lib; h=1e-6, trials=20, rng=MersenneTwister(1))
    worst = 0.0
    for f in lib, _ in 1:trials
        m = Tuple(randn(rng, 3))
        _, cdiv, rdiv = mobility_field(f, m)
        cfd = zeros(3); rfd = zeros(3)
        for k in 1:3
            mp = ntuple(a -> m[a] + (a == k ? h : 0.0), 3); mm = ntuple(a -> m[a] - (a == k ? h : 0.0), 3)
            dF = (collect(mobility_field(f, mp)[1]) .- collect(mobility_field(f, mm)[1])) ./ (2h)
            D = permutedims(reshape(dF, 3, 3))       # D[a, b] = ∂_k F_ab
            cfd .+= D[k, :]; rfd .+= D[:, k]
        end
        worst = max(worst, maximum(abs.(collect(cdiv) .- cfd)), maximum(abs.(collect(rdiv) .- rfd)))
    end
    return worst
end

# -----------------------------------------------------------------------------
# Responses of the coordinate tests, q_k = F_k^T s + ∇·F_k^T, and the lagged sums of the calibration
# -----------------------------------------------------------------------------

"""R[row, col(g, d, i)]: group 1 is the coordinate m, group 1+k the response of field k; col = ((g−1)·3 + d−1)·N + i."""
function generic_response_features!(R, X, t0, t1, N, terms, β, lib)
    nf = length(terms); K = length(lib)
    F = zeros(nf, 3, N); lap = zeros(nf); S = zeros(N, 3)
    @inbounds for (row, t) in enumerate(t0:t1)
        generic_score!(S, F, lap, X, t, N, terms, β)
        for i in 1:N
            m = (Float64(X[t, i, 1]), Float64(X[t, i, 2]), Float64(X[t, i, 3])); s = (S[i, 1], S[i, 2], S[i, 3])
            for d in 1:3
                R[row, (d - 1) * N + i] = m[d]
            end
            for (k, f) in enumerate(lib)
                Fk, cdiv, _ = mobility_field(f, m)
                q = mattvec(Fk, s)
                for d in 1:3
                    R[row, (k * 3 + (d - 1)) * N + i] = q[d] + cdiv[d]
                end
            end
        end
    end
    return R
end

"""
Lagged sums for one trajectory:
  La[ℓ, c, g, r]  = Σ_t Σ_i m_{i,c}(t+ℓ) R_{g,c,i+r}(t),   r ∈ (0, +1, −1)   (target rows)
  Lb[ℓ, j, g]     = Σ_t Σ_i Σ_d R_{j,d,i}(t+ℓ) R_{g,d,i}(t)                 (response rows, same site and component)
"""
function generic_lagged_sums(X, start::Int, lags::Vector{Int}, terms, β, lib; chunk=20_000)
    nt, N, _, _ = size(X)
    T = nt - start + 1; Gn = 1 + length(lib)
    R = Matrix{Float64}(undef, T, Gn * 3 * N)
    ranges = [(a, min(a + chunk - 1, nt)) for a in start:chunk:nt]
    Threads.@threads for q in eachindex(ranges)
        a, b = ranges[q]
        generic_response_features!(view(R, (a - start + 1):(b - start + 1), :), X, a, b, N, terms, β, lib)
    end
    col(g, d, i) = ((g - 1) * 3 + (d - 1)) * N + i
    offs = (0, 1, N - 1)
    La = zeros(length(lags), 3, Gn, 3); Lb = zeros(length(lags), Gn, Gn)
    P = Matrix{Float64}(undef, 3N, size(R, 2))
    # reorder the columns so that the Gn groups of each (component, site) are contiguous, for BLAS products
    perm = [col(g, d, i) for g in 1:Gn, d in 1:3, i in 1:N] |> vec      # block (d, i) occupies Gn consecutive columns
    R2 = R[:, perm]
    Q = zeros(Gn, Gn)
    for (li, ℓ) in enumerate(lags)
        mul!(P, transpose(@view R[(1 + ℓ):T, 1:3N]), @view R[1:(T - ℓ), :])
        @inbounds for c in 1:3, g in 1:Gn, (ri, r) in enumerate(offs), i in 1:N
            La[li, c, g, ri] += P[(c - 1) * N + i, col(g, c, mod1(i + r, N))]
        end
        for blk in 1:(3N)
            cols = ((blk - 1) * Gn + 1):(blk * Gn)
            mul!(Q, transpose(@view R2[(1 + ℓ):T, cols]), @view R2[1:(T - ℓ), cols])
            @views Lb[li, :, :] .+= Q
        end
    end
    return (La=La, Lb=Lb, counts=[Float64(T - ℓ) for ℓ in lags], n=Float64(T), rsum=vec(sum(R; dims=1)))
end

# -----------------------------------------------------------------------------
# Forward simulation with the generic score and an onsite mobility from the library
# -----------------------------------------------------------------------------

struct GenericModel <: SpinModel
    terms::Vector{Any}; β::Vector{Float64}       # score library and coefficients
    lib::Vector{Tuple{Symbol, Symbol}}; c::Vector{Float64}   # mobility library and coefficients
    codes::Vector{NTuple{3, Int}}                 # typed encoding of the nonzero score terms
    βn::Vector{Float64}
    libn::Vector{Tuple{Symbol, Symbol}}; cn::Vector{Float64}  # nonzero mobility fields
end
const PAIR_CODE = Dict(:u => 1, :w => 2, :chi => 3, :u2 => 4, :w2 => 5, :uw => 6, :rr => 7)
function GenericModel(terms, β, lib, c)
    nz = findall(!iszero, β); nc = findall(!iszero, c)
    codes = [terms[j][1] == :onsite ? (0, terms[j][2], terms[j][3]) : (PAIR_CODE[terms[j][2]], 0, 0) for j in nz]
    return GenericModel(Any[terms...], Float64.(β), lib, Float64.(c), codes, Float64.(β[nz]), lib[nc], Float64.(c[nc]))
end

"""Score of the state X (site × component) accumulated directly from the typed nonzero terms."""
function fast_score!(S, X, N, codes, β)
    fill!(S, 0.0)
    @inbounds for i in 1:N
        m1, m2, m3 = X[i, 1], X[i, 2], X[i, 3]; ρ = m1^2 + m2^2 + m3^2; z = m3
        ip = i == N ? 1 : i + 1
        n1, n2, n3 = X[ip, 1], X[ip, 2], X[ip, 3]; ρn = n1^2 + n2^2 + n3^2
        u = m1 * n1 + m2 * n2; w = m3 * n3
        for (j, cd) in enumerate(codes)
            bj = β[j]; k = cd[1]
            if k == 0
                a, b = cd[2], cd[3]
                fr = a * ipow(ρ, a - 1) * ipow(z, b); fz = b * ipow(ρ, a) * ipow(z, b - 1)
                S[i, 1] += bj * 2fr * m1; S[i, 2] += bj * 2fr * m2; S[i, 3] += bj * (2fr * m3 + fz)
            else
                if k == 1
                    g1, g2, g3, h1, h2, h3 = n1, n2, 0.0, m1, m2, 0.0
                elseif k == 2
                    g1, g2, g3, h1, h2, h3 = 0.0, 0.0, n3, 0.0, 0.0, m3
                elseif k == 3
                    g1, g2, g3, h1, h2, h3 = n2, -n1, 0.0, -m2, m1, 0.0
                elseif k == 4
                    g1, g2, g3, h1, h2, h3 = 2u * n1, 2u * n2, 0.0, 2u * m1, 2u * m2, 0.0
                elseif k == 5
                    g1, g2, g3, h1, h2, h3 = 0.0, 0.0, 2w * n3, 0.0, 0.0, 2w * m3
                elseif k == 6
                    g1, g2, g3, h1, h2, h3 = w * n1, w * n2, u * n3, w * m1, w * m2, u * m3
                else
                    g1, g2, g3, h1, h2, h3 = 2ρn * m1, 2ρn * m2, 2ρn * m3, 2ρ * n1, 2ρ * n2, 2ρ * n3
                end
                S[i, 1] += bj * g1; S[i, 2] += bj * g2; S[i, 3] += bj * g3
                S[ip, 1] += bj * h1; S[ip, 2] += bj * h2; S[ip, 3] += bj * h3
            end
        end
    end
    return S
end

"""Onsite mobility block B, its row divergence, and the Cholesky factor of sym(B) (negative pivots clipped)."""
@inline function onsite_block(M::GenericModel, m)
    B = ntuple(_ -> 0.0, 9); rd = ZERO3
    for k in eachindex(M.libn)
        ck = M.cn[k]
        Fk, _, rdiv = mobility_field(M.libn[k], m)
        B = map((x, y) -> x + ck * y, B, Fk); rd = map((x, y) -> x + ck * y, rd, rdiv)
    end
    a11 = B[1]; a22 = B[5]; a33 = B[9]
    a21 = (B[4] + B[2]) / 2; a31 = (B[7] + B[3]) / 2; a32 = (B[8] + B[6]) / 2
    l11 = sqrt(max(a11, 0.0)); l21 = l11 > 0 ? a21 / l11 : 0.0; l31 = l11 > 0 ? a31 / l11 : 0.0
    l22 = sqrt(max(a22 - l21^2, 0.0)); l32 = l22 > 0 ? (a32 - l31 * l21) / l22 : 0.0
    l33 = sqrt(max(a33 - l31^2 - l32^2, 0.0))
    return B, rd, (l11, l21, l22, l31, l32, l33)
end

function step!(Xn, X, M::GenericModel, dt, rng, N, F, lap, S)
    sq = sqrt(2dt)
    fast_score!(S, X, N, M.codes, M.βn)
    @inbounds for i in 1:N
        m = (X[i, 1], X[i, 2], X[i, 3])
        B, rd, L = onsite_block(M, m)
        d = matvec(B, (S[i, 1], S[i, 2], S[i, 3]))
        ξ1, ξ2, ξ3 = randn(rng), randn(rng), randn(rng)
        η1 = L[1] * ξ1; η2 = L[2] * ξ1 + L[3] * ξ2; η3 = L[4] * ξ1 + L[5] * ξ2 + L[6] * ξ3
        Xn[i, 1] = X[i, 1] + (d[1] + rd[1]) * dt + sq * η1
        Xn[i, 2] = X[i, 2] + (d[2] + rd[2]) * dt + sq * η2
        Xn[i, 3] = X[i, 3] + (d[3] + rd[3]) * dt + sq * η3
    end
end

function simulate(M::GenericModel, init::Array{Float64, 3}; dt=2.5e-4, save_every=146, nsave=10000, burn=200_000, seed=1)
    N = size(init, 1); ntraj = size(init, 3); nf = length(M.terms)
    out = Array{Float32}(undef, nsave, N, 3, ntraj)
    Threads.@threads for k in 1:ntraj
        rng = MersenneTwister(seed + k)
        X = init[:, :, k]; Xn = similar(X)
        F = zeros(nf, 3, N); lap = zeros(nf); S = zeros(N, 3)
        for _ in 1:burn
            step!(Xn, X, M, dt, rng, N, F, lap, S); X, Xn = Xn, X
        end
        for s in 1:nsave
            for _ in 1:save_every
                step!(Xn, X, M, dt, rng, N, F, lap, S); X, Xn = Xn, X
            end
            out[s, :, :, k] .= X
        end
    end
    return out
end
