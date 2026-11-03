#!/usr/bin/env julia
# Export the original 160-by-160 plotting grid and observed-support mask.
# Usage: julia --project=. paper_figures/export_2d_plot_grid.jl OUTDIR [2D/fit_dm_iscore.toml]
include(joinpath(@__DIR__, "..", "2D", "fit_dm.jl"))

function export_plot_grid(outdir, config=joinpath(@__DIR__, "..", "2D", "fit_dm_iscore.toml"))
    cfg = TOML.parsefile(config)
    data, mobility = cfg["data"], cfg["mobility"]
    input = resolve_path(dirname(abspath(config)), String(data["input_hdf5"]))
    _, raw = load_state_tensor(input)
    states = Array{Float64,3}(raw)
    start = burnin_start_index(size(states, 1), Float64(data["burnin_fraction"]))
    xr, yr = state_domain(states, start, Float64(mobility["grid_pad_fraction"]))
    x = collect(range(xr...; length=Int(mobility["grid_nx"])))
    y = collect(range(yr...; length=Int(mobility["grid_ny"])))
    meta = load_affine_model_metadata(input)
    # The mask uses only the coordinates of MobilityField, not its circulation values.
    field = MobilityField(x, y, zeros(length(x), length(y)), meta)
    support = observed_support_mask(field, states, start)
    mkpath(outdir)
    h5open(joinpath(outdir, "affine2d_mobility.h5"), "w") do h
        h["x"] = x; h["y"] = y; h["support"] = Int8.(support)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    export_plot_grid(ARGS...)
end
