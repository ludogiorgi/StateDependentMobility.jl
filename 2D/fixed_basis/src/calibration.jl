# Weighted fixed-basis calibration, included into FixedBasis2D.

using JuMP
using Clarabel

"""Reference-mobility responses L†_{M_ref} φ for coordinate φ (diagnostic extra columns)."""
struct RefField
    meta
    xg::Vector{Float64}
    yg::Vector{Float64}
    r::Matrix{Float64}
    rx::Matrix{Float64}
    ry::Matrix{Float64}
end

function RefField(meta, xg, yg, r)
    nx, ny = size(r)
    rx = similar(r); ry = similar(r)
    dx = xg[2] - xg[1]; dy = yg[2] - yg[1]
    for j in 1:ny, i in 1:nx
        rx[i, j] = i == 1 ? (r[2, j] - r[1, j]) / dx : i == nx ? (r[nx, j] - r[nx - 1, j]) / dx : (r[i + 1, j] - r[i - 1, j]) / (2dx)
        ry[i, j] = j == 1 ? (r[i, 2] - r[i, 1]) / dy : j == ny ? (r[i, ny] - r[i, ny - 1]) / dy : (r[i, j + 1] - r[i, j - 1]) / (2dy)
    end
    return RefField(meta, xg, yg, r, rx, ry)
end

ref_r(F::RefField, X) = [bilinear(F.r, F.xg, F.yg, X[i, 1], X[i, 2]) for i in axes(X, 1)]

"""Columns [L†_{M_ref} x, L†_{M_ref} y] with M_ref = D_ref + r_ref J."""
function ref_coordinate_responses(F::RefField, X, S)
    d11, d12, d22 = dref_entries(X, F.meta)
    divD = dref_divergence(X, F.meta)
    n = size(X, 1)
    out = Matrix{Float64}(undef, n, 2)
    @inbounds for i in 1:n
        x, y = X[i, 1], X[i, 2]
        r = bilinear(F.r, F.xg, F.yg, x, y)
        rx = bilinear(F.rx, F.xg, F.yg, x, y)
        ry = bilinear(F.ry, F.xg, F.yg, x, y)
        s1, s2 = S[i, 1], S[i, 2]
        out[i, 1] = d11[i] * s1 + d12[i] * s2 + divD[i, 1] + r * s2 + ry
        out[i, 2] = d12[i] * s1 + d22[i] * s2 + divD[i, 2] - r * s1 - rx
    end
    return out
end

# -----------------------------------------------------------------------------
# Step 1: mean mobility from the one-sided slope of the coordinate correlation
# -----------------------------------------------------------------------------

"""Φ = −Ċ_{x,x}(0⁺) from the correlation sums (ψ indices 1:2 must be x, y; φ indices 1:2 coordinates)."""
function phi_from_slope(Cmean::Array{Float64, 3}, lags_C, dtsave; kw...)
    w = localpoly_derivative_weights(lags_C, dtsave, 0; kw...)
    Φ = zeros(2, 2)
    for i in 1:2, j in 1:2
        Φ[i, j] = -dot(w, @view Cmean[:, i, j])
    end
    return Φ
end

# -----------------------------------------------------------------------------
# Steps 3–4: Gram matrix and lagged design
# -----------------------------------------------------------------------------

"""Coefficient Gram G[k,l] = Σ_n E[q_kn q_ln] for direction subset `ks` and φ subset `ns`."""
function gram(RRm::Matrix{Float64}, L::ResponseLayout, ks, ns)
    G = zeros(length(ks), length(ks))
    for n in ns
        cols = [col_q(L, k, n) for k in ks]
        G .+= RRm[cols, cols]
    end
    return G
end

"""Mean responses E[q_kn] (population value 0): Stein-type diagnostic of the score."""
mean_responses(Rm::Vector{Float64}, L::ResponseLayout, ks, ns) = [Rm[col_q(L, k, n)] for k in ks, n in ns]

struct DesignSpec
    ks::Vector{Int}            # basis directions (indices into layout.dirs)
    ns::Vector{Int}            # initial tests (indices into layout.phis)
    ms::Vector{Int}            # future observables (indices into ψ library)
    lagidx::Vector{Int}        # indices into LS.lags_B
end

"""Assemble (B, y, row labels) from mean sums, the correlation derivatives and Φ."""
function design(BRm::Array{Float64, 3}, Cdot::Array{Float64, 3}, Φ::Matrix{Float64},
        L::ResponseLayout, spec::DesignSpec)
    nrows = length(spec.lagidx) * length(spec.ms) * length(spec.ns)
    B = zeros(nrows, length(spec.ks)); y = zeros(nrows)
    rows = Tuple{Int, Int, Int}[]
    r = 1
    for li in spec.lagidx, m in spec.ms, n in spec.ns
        for (c, k) in enumerate(spec.ks)
            B[r, c] = BRm[li, m, col_q(L, k, n)]
        end
        base = 0.0
        for i in 1:2, j in 1:2
            base += Φ[i, j] * BRm[li, m, col_e(L, i, j, n)]
        end
        y[r] = Cdot[li, m, n] - base
        push!(rows, (li, m, n)); r += 1
    end
    return B, y, rows
end

"""Rows L†_{M_ref − Φ} φ_n averaged against ψ_m: the target implied by the reference mobility."""
function design_reference(BRm, Φ, L::ResponseLayout, spec::DesignSpec, refcol0::Int)
    out = Float64[]
    for li in spec.lagidx, m in spec.ms, n in spec.ns
        base = 0.0
        for i in 1:2, j in 1:2
            base += Φ[i, j] * BRm[li, m, col_e(L, i, j, n)]
        end
        push!(out, BRm[li, m, refcol0 + n] - base)
    end
    return out
end

# -----------------------------------------------------------------------------
# Step 5: weighted least squares with positivity of the diffusion on a support set
# -----------------------------------------------------------------------------

"""Symmetric-part entries (d11, d12, d22) of Σ_k c_k H_k at points X for direction subset."""
function correction_sym_entries(X, st, means, dirs::Vector{BasisDir}, c)
    n = size(X, 1)
    d11 = zeros(n); d12 = zeros(n); d22 = zeros(n)
    for (k, d) in enumerate(dirs)
        d.dir == 4 && continue
        h, _, _ = h_and_grad(X, st, means, d.a, d.b)
        T = TMATS[d.dir]
        d11 .+= c[k] .* h .* T[1, 1]; d12 .+= c[k] .* h .* T[1, 2]; d22 .+= c[k] .* h .* T[2, 2]
    end
    return d11, d12, d22
end

"""Full mobility entries, circulation, and row divergence of M_c = Φ + Σ c_k H_k at points X."""
function mobility_fields(X, st, means, dirs::Vector{BasisDir}, c, Φ)
    n = size(X, 1)
    DΦ = (Φ .+ Φ') ./ 2; rΦ = (Φ[2, 1] - Φ[1, 2]) / 2
    d11 = fill(DΦ[1, 1], n); d12 = fill(DΦ[1, 2], n); d22 = fill(DΦ[2, 2], n); r = fill(rΦ, n)
    div1 = zeros(n); div2 = zeros(n)
    for (k, d) in enumerate(dirs)
        h, hx, hy = h_and_grad(X, st, means, d.a, d.b)
        T = TMATS[d.dir]
        if d.dir == 4
            r .+= c[k] .* h
        else
            d11 .+= c[k] .* h .* T[1, 1]; d12 .+= c[k] .* h .* T[1, 2]; d22 .+= c[k] .* h .* T[2, 2]
        end
        # (∇⋅(hT))_i = Σ_j T_ij ∂_j h
        div1 .+= c[k] .* (T[1, 1] .* hx .+ T[1, 2] .* hy)
        div2 .+= c[k] .* (T[2, 1] .* hx .+ T[2, 2] .* hy)
    end
    return (d11=d11, d12=d12, d22=d22, r=r, div1=div1, div2=div2)
end

min_eig_2x2(d11, d12, d22) = (d11 + d22) / 2 - sqrt(((d11 - d22) / 2)^2 + d12^2)

"""
Weighted least squares ‖W^{1/2}(Bc − y)‖² with optional diffusion positivity
D_Φ + Σ c_k sym(H_k)(z) ⪰ floor·I at the support points Zpsd (second-order cones).
"""
function solve_wls(B, y, w, dirs::Vector{BasisDir}, Φ; Zpsd=nothing, st=nothing, means=nothing,
        floor=0.0, ridge=0.0)
    Bw = B .* sqrt.(w); yw = y .* sqrt.(w)
    c0 = (Bw' * Bw + ridge * I) \ (Bw' * yw)
    Zpsd === nothing && return c0, false
    DΦ = (Φ .+ Φ') ./ 2
    e11, e12, e22 = correction_sym_entries(Zpsd, st, means, dirs, c0)
    mins = min_eig_2x2.(DΦ[1, 1] .+ e11, DΦ[1, 2] .+ e12, DΦ[2, 2] .+ e22)
    minimum(mins) >= floor && return c0, false
    # constrained problem
    K = length(dirs)
    Hs = [h_and_grad(Zpsd, st, means, d.a, d.b)[1] for d in dirs]
    model = Model(Clarabel.Optimizer); set_silent(model)
    @variable(model, c[1:K])
    @variable(model, t)
    @constraint(model, [t; Bw * c .- yw] in SecondOrderCone())
    for p in axes(Zpsd, 1)
        a11 = DΦ[1, 1] - floor; a12 = DΦ[1, 2]; a22 = DΦ[2, 2] - floor
        ex11 = AffExpr(a11); ex12 = AffExpr(a12); ex22 = AffExpr(a22)
        for (k, d) in enumerate(dirs)
            d.dir == 4 && continue
            T = TMATS[d.dir]; hv = Hs[k][p]
            T[1, 1] != 0 && add_to_expression!(ex11, hv * T[1, 1], c[k])
            T[1, 2] != 0 && add_to_expression!(ex12, hv * T[1, 2], c[k])
            T[2, 2] != 0 && add_to_expression!(ex22, hv * T[2, 2], c[k])
        end
        @constraint(model, [ex11 + ex22; ex11 - ex22; 2 * ex12] in SecondOrderCone())
    end
    @objective(model, Min, t)
    optimize!(model)
    return value.(c), true
end

"""Grid points on the observed support (occupied cells of an nx×ny grid, dilated by one cell)."""
function support_points(X, xr, yr; nx=160, ny=160)
    xg = collect(range(xr[1], xr[2], length=nx)); yg = collect(range(yr[1], yr[2], length=ny))
    mask = falses(nx, ny)
    for i in axes(X, 1)
        ix = clamp(round(Int, (X[i, 1] - xr[1]) / (xr[2] - xr[1]) * (nx - 1)) + 1, 1, nx)
        iy = clamp(round(Int, (X[i, 2] - yr[1]) / (yr[2] - yr[1]) * (ny - 1)) + 1, 1, ny)
        for jj in max(1, iy - 1):min(ny, iy + 1), ii in max(1, ix - 1):min(nx, ix + 1)
            mask[ii, jj] = true
        end
    end
    pts = [(xg[i], yg[j]) for j in 1:ny, i in 1:nx if mask[i, j]]
    return hcat(first.(pts), last.(pts)), xg, yg, mask
end
