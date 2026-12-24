using BSON, HDF5, Random

root = normpath(joinpath(@__DIR__, ".."))
data = BSON.load(joinpath(root, "SoftSpinLLGChain", "fixed_basis", "output", "fine", "spin_forward_data.bson"))
source = get(ENV, "CSM_2D_DATA", joinpath(root, "2D", "fixed_basis", "output", "data", "sim_alpha3.h5"))
a = h5read(source, "trajectories/states")
X = reshape(permutedims(a[30001:end, :, :], (1, 3, 2)), :, 2)
lo = vec(minimum(X; dims=1))
hi = vec(maximum(X; dims=1))
padding = 0.1 * (hi - lo)
Z = X[rand(MersenneTwister(11), 1:size(X, 1), 1024), :]
h5open("forward/refs.h5", "w") do f
    f["init"] = Z
    f["lo"] = lo - padding
    f["hi"] = hi + padding
    f["t"] = data[:lagt]
    for (k, v) in data[:data].curves
        f["spin/" * string(k)] = v
    end
end
