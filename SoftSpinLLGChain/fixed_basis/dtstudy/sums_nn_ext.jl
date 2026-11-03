#!/usr/bin/env julia
# Stationary-score lag sums at each sampling interval with a configurable lag window.
include(joinpath(@__DIR__, "..", "src", "SpinFixedBasis.jl"))
using .SpinFixedBasis, BSON, HDF5, Printf, LinearAlgebra
const SB = SpinFixedBasis
times, states, meta = SB.load_spin(ARGS[1]); SDIR = ARGS[2]; OUTD = ARGS[3]; mkpath(OUTD)
qs = parse.(Int, split(ARGS[4], ",")); NLAG = parse(Int, ARGS[5])
ntraj = size(states, 4)
score = Array{Float32}(undef, size(states))
for f in filter(endswith(".h5"), readdir(SDIR; join=true))
    h5open(f, "r") do g
        tr = read(g["traj"]); score[:, :, :, tr] .= read(g["score"])
        println("score file ", basename(f), ": trajectories ", first(tr), "..", last(tr), ", ", read(g["score_bson"]))
    end
end
lib = SB.mobility_library(); lags = collect(0:NLAG); dt0 = times[2] - times[1]

"""generic_response_features! with the score read from the array Sarr[t, i, c]."""
function response_features_nn!(R, X, Sarr, t0, t1, N, lib)
    @inbounds for (row, t) in enumerate(t0:t1)
        for i in 1:N
            m = (Float64(X[t, i, 1]), Float64(X[t, i, 2]), Float64(X[t, i, 3]))
            s = (Float64(Sarr[t, i, 1]), Float64(Sarr[t, i, 2]), Float64(Sarr[t, i, 3]))
            for d in 1:3
                R[row, (d - 1) * N + i] = m[d]
            end
            for (k, f) in enumerate(lib)
                Fk, cdiv, _ = SB.mobility_field(f, m)
                q = SB.mattvec(Fk, s)
                for d in 1:3
                    R[row, (k * 3 + (d - 1)) * N + i] = q[d] + cdiv[d]
                end
            end
        end
    end
    return R
end
"""SB.generic_lagged_sums with the precomputed score."""
function lagged_sums_nn(X, Sarr, start::Int, lags::Vector{Int}, lib; chunk=20_000)
    nt, N, _ = size(X)
    T = nt - start + 1; Gn = 1 + length(lib)
    R = Matrix{Float64}(undef, T, Gn * 3 * N)
    ranges = [(a, min(a + chunk - 1, nt)) for a in start:chunk:nt]
    Threads.@threads for q in eachindex(ranges)
        a, b = ranges[q]
        response_features_nn!(view(R, (a - start + 1):(b - start + 1), :), X, Sarr, a, b, N, lib)
    end
    col(g, d, i) = ((g - 1) * 3 + (d - 1)) * N + i
    offs = (0, 1, N - 1)
    La = zeros(length(lags), 3, Gn, 3); Lb = zeros(length(lags), Gn, Gn)
    P = Matrix{Float64}(undef, 3N, size(R, 2))
    perm = [col(g, d, i) for g in 1:Gn, d in 1:3, i in 1:N] |> vec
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

for q in qs
    X = states[1:q:end, :, :, :]; Sq = score[1:q:end, :, :, :]
    start = SB.burnin_start_index(size(X, 1), 0.1)
    sums = Vector{Any}(undef, ntraj)
    t = @elapsed for k in 1:ntraj
        sums[k] = lagged_sums_nn(view(X, :, :, :, k), view(Sq, :, :, :, k), start, lags, lib)
        k % 6 == 0 && (@printf("  q = %d: trajectory %d / %d\n", q, k, ntraj); flush(stdout))
    end
    pack(f) = cat([f(s) for s in sums]...; dims=ndims(f(sums[1])) + 1)
    path = joinpath(OUTD, "spin_sums_nn_q$(q)_L$(NLAG).bson")
    BSON.bson(path, Dict(:La => pack(s -> s.La), :Lb => pack(s -> s.Lb), :counts => pack(s -> s.counts),
        :n => [s.n for s in sums], :rsum => pack(s -> s.rsum), :lags => lags, :q => q, :dt => q * dt0,
        :lib => lib, :score_terms => "network", :beta => Float64[], :N => size(X, 2), :meta => meta))
    @printf("q = %d: sums in %.0f s -> %s\n", q, t, path); flush(stdout)
    X = nothing; Sq = nothing; GC.gc()
end
