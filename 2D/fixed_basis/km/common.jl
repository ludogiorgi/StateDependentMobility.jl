# Shared deterministic numerical utilities for the increment-regression baselines.
using LinearAlgebra, Statistics, BSON, SHA
BLAS.set_num_threads(1)
Threads.nthreads() <= 8 || error("Use at most eight Julia threads")

function run_output(root)
    tag=get(ENV,"KM_RUN_TAG","")
    occursin(r"^[A-Za-z0-9_-]*$",tag)||error("KM_RUN_TAG must be a single relative directory name")
    isempty(tag) ? root : joinpath(root,tag)
end

function ordered_sum(xs)
    z = zero(xs[1])
    for x in xs
        z .+= x
    end
    z
end

function scaled_solve(A, b)
    scale = sqrt.(diag(A))
    all(>(0), scale) || error("Empty design column")
    G = A ./ (scale * scale')
    y = b ./ scale
    c = cholesky(Symmetric(G)) \ y
    return c ./ scale
end

function fit_replicates(parts, groups)
    A = ordered_sum([p.A for p in parts]); b = ordered_sum([p.b for p in parts])
    full = scaled_solve(A, b)
    leaves = [scaled_solve(A .- ordered_sum([parts[k].A for k in g]),
                           b .- ordered_sum([parts[k].b for k in g])) for g in groups]
    return full, leaves, cond(A ./ (sqrt.(diag(A)) * sqrt.(diag(A))'))
end

function jkse(leaves)
    n = length(leaves); mu = ordered_sum(leaves) ./ n
    sqrt.((n - 1) / n .* ordered_sum([(v .- mu).^2 for v in leaves]))
end

function trajectory_map(f, n; threaded=true)
    results = Vector{Any}(undef, n)
    if threaded
        Threads.@threads for k in 1:n
            results[k] = f(k)
        end
    else
        for k in 1:n
            results[k] = f(k)
        end
    end
    results
end

function save_new(path, data)
    ispath(path) && error("Refusing to overwrite $path")
    mkpath(dirname(path)); BSON.bson(path, data)
    println("saved ", basename(path)); flush(stdout)
end

function coefficient_diagnostics(c, truth, leaves)
    (estimate=c, truth=truth, difference=c .- truth, relative_l2=norm(c-truth)/norm(truth),
     jackknife_se=jkse(leaves), jackknife=leaves)
end

source_hash(path) = bytes2hex(open(sha256, path))

function sample_indices(nt, q, lag, burnfn)
    ns = fld(nt - 1, q) + 1
    startq = burnfn(ns, 0.1)
    return collect((1 + (startq - 1) * q):q:(1 + (ns - lag - 1) * q))
end
