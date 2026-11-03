# Correlation statistics for the final Sec. 3.3 figures: translation-averaged curves with standard errors
# over groups of runs, RMSE on observed-variance scales over displayed windows, and one-site densities.
const CURVE_KEYS = (:ss_x, :nn_x, :ss_z, :nn_z, :Mz, :rho, :bond, :mz2)
const WINDOWS = Dict(:ss_x => 10.0, :nn_x => 10.0, :ss_z => 300.0, :nn_z => 300.0, :Mz => 400.0, :rho => 10.0, :bond => 10.0, :mz2 => 20.0)

"""Curves of all runs and their standard errors from `ngroups` groups of runs."""
function grouped_curves(S, start::Int, L::Int; ngroups=12)
    K = size(S, 4)
    full = SpinFixedBasis.spin_curves(S, start, L)
    groups = [collect(g:ngroups:K) for g in 1:ngroups]
    gc = [SpinFixedBasis.spin_curves(S[:, :, :, idx], start, L) for idx in groups]
    se = Dict(k => vec(std(hcat([c[k] for c in gc]...); dims=2)) ./ sqrt(ngroups) for k in CURVE_KEYS)
    return (curves=full, se=se)
end

"""Model curve interpolated on the lag grid `lagt` of the data."""
function on_grid(c, tm, lagt)
    return [begin
                j = clamp(searchsortedlast(tm, t), 1, length(tm) - 1)
                w = (t - tm[j]) / (tm[j + 1] - tm[j]); (1 - w) * c[j] + w * c[j + 1]
            end for t in lagt]
end

# Neighboring spins have the same stationary variance by translation symmetry.
# Their zero-lag cross-covariance is not a variance and must not be the scale.
observed_scale(cd, k) = cd[k == :nn_x ? :ss_x : k == :nn_z ? :ss_z : k][1]
function correlation_rmse(cm, cd, lagt, scale, tmax)
    scale > 0 || throw(ArgumentError("observed variance must be positive"))
    sel = findall(t -> 0 <= t <= tmax, lagt)
    isempty(sel) && throw(ArgumentError("no lags in the evaluation window"))
    return sqrt(mean(((cm[sel] .- cd[sel]) ./ scale) .^ 2))
end
metrics(cm, cd, lagt) = Dict(k => correlation_rmse(cm[k], cd[k], lagt,
    observed_scale(cd, k), WINDOWS[k]) for k in CURVE_KEYS)

const DENS_EDGES = Dict(:r => range(0.5, 1.5, length=101), :z => range(-1.4, 1.4, length=113),
    :x => range(-1.4, 1.4, length=113), :bond => range(-1.5, 1.6, length=125), :Mz => range(-1.2, 1.2, length=97))
const D2_EDGES = (z=range(-1.3, 1.3, length=79), p=range(0.0, 1.3, length=40))

hist1(v, e) = (H = zeros(length(e) - 1); for x in v; i = searchsortedlast(e, x); 1 <= i < length(e) && (H[i] += 1); end;
               H ./ (length(v) * step(e)))
function hist2(a, b, ea, eb)
    H = zeros(length(ea) - 1, length(eb) - 1)
    for k in eachindex(a)
        i = searchsortedlast(ea, a[k]); j = searchsortedlast(eb, b[k])
        (1 <= i < length(ea) && 1 <= j < length(eb)) && (H[i, j] += 1)
    end
    return H ./ (length(a) * step(ea) * step(eb))
end
function dens_quantities(X)   # X: T × N × 3 × K
    r = sqrt.(sum(X .^ 2; dims=3))[:, :, 1, :]
    bond = dropdims(sum(X .* circshift(X, (0, -1, 0, 0)); dims=3); dims=3)
    Mz = dropdims(sum(X[:, :, 3, :]; dims=2); dims=2) ./ size(X, 2)
    return Dict(:r => vec(r), :z => vec(X[:, :, 3, :]), :x => vec(X[:, :, 1, :]), :bond => vec(bond), :Mz => vec(Mz))
end
"""One-site, two-site and collective densities, with standard errors over groups of runs."""
function densities(S, start; stride=5, ngroups=12)
    X = Float64.(S[start:stride:end, :, :, :]); K = size(X, 4)
    q = dens_quantities(X)
    out = Dict{Symbol, Any}(k => hist1(q[k], DENS_EDGES[k]) for k in keys(DENS_EDGES))
    groups = [collect(g:ngroups:K) for g in 1:ngroups]
    gh = [begin qg = dens_quantities(X[:, :, :, idx]); Dict(k => hist1(qg[k], DENS_EDGES[k]) for k in keys(DENS_EDGES)) end
          for idx in groups]
    for k in keys(DENS_EDGES)
        out[Symbol(k, :_se)] = vec(std(hcat([h[k] for h in gh]...); dims=2)) ./ sqrt(ngroups)
        out[Symbol(k, :_c)] = collect(DENS_EDGES[k][1:end-1] .+ step(DENS_EDGES[k]) / 2)
    end
    mp = vec(sqrt.(X[:, :, 1, :] .^ 2 .+ X[:, :, 2, :] .^ 2)); mz = vec(X[:, :, 3, :])
    out[:zp] = hist2(mz, mp, D2_EDGES.z, D2_EDGES.p)
    zz = vec(X[:, :, 3, :]); zn = vec(circshift(X, (0, -1, 0, 0))[:, :, 3, :])
    out[:zz] = hist2(zz, zn, D2_EDGES.z, D2_EDGES.z)
    out[:z2c] = collect(D2_EDGES.z[1:end-1] .+ step(D2_EDGES.z) / 2); out[:p2c] = collect(D2_EDGES.p[1:end-1] .+ step(D2_EDGES.p) / 2)
    return out
end
