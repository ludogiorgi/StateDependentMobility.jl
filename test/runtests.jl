using Test
using TOML

const ROOT = normpath(joinpath(@__DIR__, ".."))
const SOURCES = filter(path -> isfile(joinpath(ROOT, path)),
    readlines(`git -C $ROOT ls-files --cached --others --exclude-standard`))

@testset "release source files" begin
    extensions = (".jl", ".toml", ".py", ".sh", ".md", ".yml", ".yaml", ".cff", ".txt")
    artifact_dirs = ("output", "outputs", "models", "checkpoints", "logs", "runs", "figures")
    for relative_path in SOURCES
        path = joinpath(ROOT, relative_path)
        @test isfile(path)
        @test basename(path) in ("LICENSE", ".gitignore") || any(endswith(path, ext) for ext in extensions)
        @test !any(part in artifact_dirs for part in splitpath(relative_path))
        @test !endswith(path, ".md") || basename(path) == "README.md"
        @test !endswith(path, ".txt") || startswith(basename(path), "requirements")
        @test filesize(path) < 2_000_000
    end
end

function has_parse_error(node)
    node isa Expr || return false
    node.head in (:error, :incomplete) && return true
    return any(has_parse_error, node.args)
end

# Resolve only literal local include paths; never evaluate source during checks.
function include_path(node, directory)
    node isa String && return node
    node isa Expr || return nothing
    node.head == :macrocall && node.args[1] == Symbol("@__DIR__") && return directory
    if node.head == :call && node.args[1] == :joinpath
        parts = [include_path(arg, directory) for arg in node.args[2:end]]
        all(part -> part isa String, parts) && return joinpath(parts...)
    end
    return nothing
end

function check_includes(node, directory)
    node isa Expr || return
    if node.head == :call && node.args[1] == :include
        path = include_path(node.args[2], directory)
        @test path !== nothing
        path === nothing || @test isfile(abspath(directory, path))
    end
    foreach(arg -> check_includes(arg, directory), node.args)
end

@testset "Julia syntax" begin
    julia_files = filter(path -> endswith(path, ".jl"), SOURCES)
    @test !isempty(julia_files)
    for relative_path in julia_files
        source = read(joinpath(ROOT, relative_path), String)
        parsed = Meta.parseall(source; filename=relative_path)
        @test parsed isa Expr && !has_parse_error(parsed)
        check_includes(parsed, dirname(joinpath(ROOT, relative_path)))
    end
end

@testset "reproduction entry points" begin
    for path in (
        "paper_figures/render_2d.sh", "paper_figures/render_spin.sh", "paper_figures/render_sampling.sh",
        "scores/train_manuscript_scores.sh", "scores/run_sampling_torch.sh", "scores/run_sampling_2d_eval.sh",
        "scores/run_spin_fine.sh", "scores/run_spin_fine_forward.sh", "scores/run_spin_manuscript.sh",
        "scores/run_spin_paths.py", "gls/run.sh", "gls/fit.py", "gls/simulate.py", "gls/figures.py",
        "scores/cond_diagnostics.py", "2D/fit_dm.jl", "2D/fit_dm_iscore.toml",
        "SoftSpinLLGChain/fixed_basis/export_spin_reference.jl",
        "SoftSpinLLGChain/fixed_basis/configs/reference.toml",
    )
        @test path in SOURCES
    end
end

@testset "Julia environment dependencies" begin
    for directory in (ROOT, joinpath(ROOT, "2D", "fixed_basis"), joinpath(ROOT, "SoftSpinLLGChain", "fixed_basis"))
        project = TOML.parsefile(joinpath(directory, "Project.toml"))
        manifest = TOML.parsefile(joinpath(directory, "Manifest.toml"))["deps"]
        for (name, uuid) in project["deps"]
            @test haskey(manifest, name)
            @test any(entry["uuid"] == uuid for entry in manifest[name])
        end
        for entries in values(manifest), entry in entries
            @test !haskey(entry, "path")
            @test all(haskey(manifest, name) for name in get(entry, "deps", String[]))
        end
    end
end

@testset "TOML syntax" begin
    toml_files = filter(path -> endswith(path, ".toml"), SOURCES)
    @test !isempty(toml_files)
    for relative_path in toml_files
        @test TOML.parsefile(joinpath(ROOT, relative_path)) isa Dict
    end
end

@testset "portable source paths" begin
    private_location = r"/(?:Users|home)/[^/\s\"']+/"
    for relative_path in SOURCES
        path = joinpath(ROOT, relative_path)
        isfile(path) || continue
        @test !occursin(private_location, read(path, String))
    end
end
