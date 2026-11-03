# Two-degree basis search (symmetric degree P_D, circulation degree P_R) with two
# initial-time libraries and two future-time libraries, included into FixedBasis2D.
#
# Future-time libraries:
#   :T   the nine target monomials of degree 1-3;
#   :TQ  the target monomials and the response functions q_jn of the largest basis.
# For the responses, the rows summed over the initial-time library,
#   S_jk(t) = Σ_n <q_jn(x_t) q_kn(x_0)>,
# are used (Appendix "Response functions as future-time observables"), so that the
# response block of the design tends to the Gram matrix G_φ as t → 0⁺.

using Base.Threads

"""Directions of the (P_D, P_R) candidate inside the largest direction list."""
candidate_ks(dirs::Vector{BasisDir}, PD::Int, PR::Int) =
    findall(d -> (d.dir != 4 && d.a + d.b <= PD) || (d.dir == 4 && d.a + d.b <= PR), dirs)

ncandidate(PD::Int, PR::Int) = 3 * PD * (PD + 3) ÷ 2 + PR * (PR + 3) ÷ 2

"""Columns L†_{M_ref} φ_n for every initial-time observable (diagnostic only)."""
function ref_phi_responses(F::RefField, X, S, phis::Vector{PhiSpec}, st::Standardization)
    a = ref_coordinate_responses(F, X, S)            # drift response vector of M_ref
    d11, d12, d22 = dref_entries(X, F.meta)
    out = Matrix{Float64}(undef, size(X, 1), length(phis))
    for (n, φ) in enumerate(phis)
        _, gx, gy, H11, H12, H22 = phi_eval(φ, X, st)
        out[:, n] .= a[:, 1] .* gx .+ a[:, 2] .* gy .+ d11 .* H11 .+ 2 .* d12 .* H12 .+ d22 .* H22
    end
    return out
end

"""
Lagged sums of the grid study. Column blocks per initial observable n (local index):
1..K responses q_kn, K+1..K+4 unit-matrix responses e_ij,n, K+5 the observable φ_n,
K+6 the reference response L†_{M_ref} φ_n.
"""
struct GridSums
    lags_C::Vector{Int}
    lags_B::Vector{Int}
    K::Int
    nφ::Int
    C::Array{Float64, 4}      # [lagC, ψ, n, traj]       Σ ψ_m(t+ℓ) φ_n(t)
    BR::Array{Float64, 5}     # [lagB, ψ, col, n, traj]  Σ ψ_m(t+ℓ) R_col,n(t)
    CQ::Array{Float64, 4}     # [lagC, j, n, traj]       Σ q_jn(t+ℓ) φ_n(t)
    BQ::Array{Float64, 5}     # [lagB, j, col, n, traj]  Σ q_jn(t+ℓ) R_col,n(t)
    RR::Array{Float64, 4}     # [K, K, n, traj]          Σ q_kn q_ln (zero lag)
    Rsum::Array{Float64, 3}   # [K, n, traj]
    XS::Array{Float64, 3}     # [2, 2, traj]
    NC::Matrix{Float64}       # [lagC, traj]
    NB::Matrix{Float64}       # [lagB, traj]
    N0::Vector{Float64}       # [traj]
end

blockcols(K::Int) = K + 6
lc_q(k) = k
lc_e(K, i, j) = K + (i - 1) * 2 + j
lc_phi(K) = K + 5
lc_ref(K) = K + 6

function grid_response_blocks(X, S, st, means, dirs, phis, F)
    L = ResponseLayout(dirs, phis)
    R = response_matrix(L, X, S, st, means)
    Rref = ref_phi_responses(F, X, S, phis, st)
    K = length(dirs); nb = blockcols(K)
    blocks = Array{Float64}(undef, size(X, 1), nb, length(phis))
    for n in eachindex(phis)
        blocks[:, 1:(K + 5), n] .= @view R[:, ((n - 1) * (K + 5) + 1):(n * (K + 5))]
        blocks[:, nb, n] .= @view Rref[:, n]
    end
    return blocks
end

function accumulate_grid_sums(states, start::Int, score, st, means, dirs, phis, psis, psi_center, F,
        lags_C::Vector{Int}, lags_B::Vector{Int}; verbose=true)
    nt, _, ntraj = size(states)
    K = length(dirs); nφ = length(phis); nψ = length(psis); nb = blockcols(K)
    C = zeros(length(lags_C), nψ, nφ, ntraj)
    BR = zeros(length(lags_B), nψ, nb, nφ, ntraj)
    CQ = zeros(length(lags_C), K, nφ, ntraj)
    BQ = zeros(length(lags_B), K, nb, nφ, ntraj)
    RR = zeros(K, K, nφ, ntraj)
    Rsum = zeros(K, nφ, ntraj)
    XS = zeros(2, 2, ntraj)
    NC = zeros(length(lags_C), ntraj); NB = zeros(length(lags_B), ntraj); N0 = zeros(ntraj)
    done = Threads.Atomic{Int}(0)
    Threads.@threads for k in 1:ntraj
        X = Matrix{Float64}(states[start:nt, :, k])
        n = size(X, 1)
        S = eval_score(score, X)
        blocks = grid_response_blocks(X, S, st, means, dirs, phis, F)
        Ψ = Matrix{Float64}(undef, n, nψ)
        for (m, p) in enumerate(psis)
            Ψ[:, m] .= psi_values(p, X) .- psi_center[m]
        end
        for nn in 1:nφ
            Bn = @view blocks[:, :, nn]
            Qn = Bn[:, 1:K]
            φn = Bn[:, lc_phi(K)]
            for (li, ℓ) in enumerate(lags_C)
                C[li, :, nn, k] .= transpose(@view Ψ[(1 + ℓ):n, :]) * @view(φn[1:(n - ℓ)])
                CQ[li, :, nn, k] .= transpose(@view Qn[(1 + ℓ):n, :]) * @view(φn[1:(n - ℓ)])
            end
            for (li, ℓ) in enumerate(lags_B)
                BR[li, :, :, nn, k] .= transpose(@view Ψ[(1 + ℓ):n, :]) * @view(Bn[1:(n - ℓ), :])
                BQ[li, :, :, nn, k] .= transpose(@view Qn[(1 + ℓ):n, :]) * @view(Bn[1:(n - ℓ), :])
            end
            RR[:, :, nn, k] .= transpose(Qn) * Qn
            Rsum[:, nn, k] .= vec(sum(Qn; dims=1))
        end
        for (li, ℓ) in enumerate(lags_C); NC[li, k] = n - ℓ; end
        for (li, ℓ) in enumerate(lags_B); NB[li, k] = n - ℓ; end
        XS[:, :, k] .= transpose(X .- transpose(st.mu)) * S
        N0[k] = n
        Threads.atomic_add!(done, 1)
        verbose && @printf("  grid sums: %2d / %d trajectories\n", done[], ntraj)
    end
    return GridSums(lags_C, lags_B, K, nφ, C, BR, CQ, BQ, RR, Rsum, XS, NC, NB, N0)
end

# -----------------------------------------------------------------------------
# Means over a subset of trajectories (full sample, jackknife, cross-validation)
# -----------------------------------------------------------------------------

function trajmean(A::AbstractArray, N::AbstractMatrix, idx, lagdim::Int)
    d = ndims(A)
    As = dropdims(sum(selectdim(A, d, idx); dims=d); dims=d)
    Ns = vec(sum(N[:, idx]; dims=2))
    shape = ntuple(i -> i == lagdim ? length(Ns) : 1, d - 1)
    return As ./ reshape(Ns, shape)
end
trajmean0(A::AbstractArray, N0::AbstractVector, idx) =
    dropdims(sum(selectdim(A, ndims(A), idx); dims=ndims(A)); dims=ndims(A)) ./ sum(N0[idx])

"""
Four-point Lagrange quadrature of ∫ B dt over the saved interval [ℓ-1, ℓ], as (lag, weight) pairs
in units of the saved step. The first interval uses the one-sided rule on lags 0..3.
"""
interval_quadrature(ℓ::Int) = ℓ == 1 ? [(0, 9 / 24), (1, 19 / 24), (2, -5 / 24), (3, 1 / 24)] :
                                       [(ℓ - 2, -1 / 24), (ℓ - 1, 13 / 24), (ℓ, 13 / 24), (ℓ + 1, -1 / 24)]

"""Lags at which B is needed for the integrated identity on the intervals ending at `targets`."""
integrated_lags(targets) = sort(unique(vcat([first.(interval_quadrature(ℓ)) for ℓ in targets]...)))

"""
Primitive estimates from the trajectories `idx`: means, Φ and correlation derivatives.
With `form = :integrated` the identity is used on the intervals [ℓ-1, ℓ] ending at the lags
`targets`: `Cdot` and `CQdot` hold the increments C(ℓ) - C(ℓ-1), and `BRm` and `BQm` hold the
quadrature of ∫ B dt over the interval. The lags of `G` must then include `integrated_lags(targets)`.
"""
function grid_primitives(G::GridSums, idx, dt::Float64; bw::Float64=3.0, form::Symbol=:derivative,
        targets::Vector{Int}=G.lags_B)
    Cm = trajmean(G.C, G.NC, idx, 1)
    BRm = trajmean(G.BR, G.NB, idx, 1)
    CQm = trajmean(G.CQ, G.NC, idx, 1)
    BQm = trajmean(G.BQ, G.NB, idx, 1)
    Φ = phi_from_slope(Cm, G.lags_C, dt; bandwidth_steps=bw)
    if form == :integrated
        iC(ℓ) = findfirst(==(ℓ), G.lags_C); iB(ℓ) = findfirst(==(ℓ), G.lags_B)
        incr(A) = cat([selectdim(A, 1, iC(ℓ):iC(ℓ)) .- selectdim(A, 1, iC(ℓ - 1):iC(ℓ - 1)) for ℓ in targets]...; dims=1)
        quad(A) = cat([dt .* sum(w .* selectdim(A, 1, iB(q):iB(q)) for (q, w) in interval_quadrature(ℓ))
                       for ℓ in targets]...; dims=1)
        return (BRm=quad(BRm), BQm=quad(BQm), Φ=Φ, Cdot=incr(Cm), CQdot=incr(CQm))
    end
    Cdot = cdot_at(Cm, G.lags_C, targets, dt; bandwidth_steps=bw)
    CQdot = cdot_at(CQm, G.lags_C, targets, dt; bandwidth_steps=bw)
    return (BRm=BRm, BQm=BQm, Φ=Φ, Cdot=Cdot, CQdot=CQdot)
end

"""
Design of a library over all directions of the largest basis. `ns` are the initial
observables, `ms` the target monomials, `resp` whether the response rows are included,
`lagidx` the lags. Returns (B, y, yref, rowkind) with rowkind 1 = target row, 2 = response row.
"""
function grid_design(P, K::Int, ns, ms, resp::Bool, lagidx)
    rows_T = length(lagidx) * length(ms) * length(ns)
    rows_Q = resp ? length(lagidx) * K : 0
    B = zeros(rows_T + rows_Q, K); y = zeros(rows_T + rows_Q); yref = zeros(rows_T + rows_Q)
    kind = zeros(Int, rows_T + rows_Q); lagof = zeros(Int, rows_T + rows_Q)
    Φ = P.Φ
    r = 1
    for li in lagidx, m in ms, n in ns
        for k in 1:K
            B[r, k] = P.BRm[li, m, lc_q(k), n]
        end
        base = sum(Φ[i, j] * P.BRm[li, m, lc_e(K, i, j), n] for i in 1:2, j in 1:2)
        y[r] = P.Cdot[li, m, n] - base
        yref[r] = P.BRm[li, m, lc_ref(K), n] - base
        kind[r] = 1; lagof[r] = li; r += 1
    end
    if resp
        for li in lagidx, j in 1:K
            for n in ns
                for k in 1:K
                    B[r, k] += P.BQm[li, j, lc_q(k), n]
                end
                base = sum(Φ[i, jj] * P.BQm[li, j, lc_e(K, i, jj), n] for i in 1:2, jj in 1:2)
                y[r] += P.CQdot[li, j, n] - base
                yref[r] += P.BQm[li, j, lc_ref(K), n] - base
            end
            kind[r] = 2; lagof[r] = li; r += 1
        end
    end
    return B, y, yref, kind, lagof
end

"""Relative jackknife diagnostic ‖(B̂₍ₖ₎ − B̄) B̂⁺‖ of the weighted, normalized design."""
function eta_rel(B::AbstractMatrix, BJ::Vector)
    size(B, 1) < size(B, 2) && return Inf
    n = length(BJ)
    F = qr(B)
    Rinv = inv(UpperTriangular(F.R))
    Bbar = sum(BJ) ./ n
    return sqrt((n - 1) / n * sum(b -> opnorm((b .- Bbar) * Rinv)^2, BJ))
end

"""Relative jackknife diagnostic of a Gram matrix, Eq. (app_jackknife_eta)."""
function etaG_rel(G::AbstractMatrix, GJ::Vector)
    n = length(GJ)
    Gih = inv(sqrt(Symmetric(G)))
    Gbar = sum(GJ) ./ n
    return sqrt((n - 1) / n * sum(g -> opnorm(Gih * (g .- Gbar) * Gih)^2, GJ))
end

"""Stationary score named by the `[score]` table of a config: the polynomial implicit-score-matching
fit (`kind = "poly"`), the local energy network of `scores/` (`kind = "energy"`, an HDF5 file) or a
denoising network stored under `key` (default `:model`)."""
function load_score(sc::AbstractDict, rp)
    kind = get(sc, "kind", "poly")
    kind == "poly" && return BSON.load(rp(sc["path"]))[:scores][Int(sc["poly_degree"])]
    kind == "energy" && return load_energy_score(rp(sc["path"]))
    return BSON.load(rp(sc["path"]))[Symbol(get(sc, "key", "model"))]
end
