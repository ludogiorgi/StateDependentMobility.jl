# Forward-correlation accuracy for Sec. 3.2. All models use observed variances.
const FORWARD_TMAX = 4.0
const FORWARD_GROUPS = [("targets", [(m, n) for m in 1:9 for n in 1:2]),
    ("quadratic tests", [(m, n) for m in 1:5 for n in 3:5]),
    ("quartic psi", [(m, n) for m in 10:14 for n in 1:2]),
    ("r2 ACF", [(15, 6)])]
function affine_group_rmse(cm, cd, pairs, tau, scale)
    sel = findall(t -> 0 <= t <= FORWARD_TMAX, tau)
    return [mean([begin
        j = findfirst(==((m, n)), pairs)
        j === nothing && error("missing cached correlation ($m, $n)")
        sqrt(mean(((cm[sel, j] .- cd[sel, j]) ./ scale[m, n]) .^ 2))
    end for (m, n) in channels]) for (_, channels) in FORWARD_GROUPS]
end
