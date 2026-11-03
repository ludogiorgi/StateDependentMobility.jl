using Test, HDF5, BSON, Random

include(joinpath(@__DIR__, "..", "SoftSpinLLGChain", "fixed_basis", "export_spin_reference.jl"))

@testset "self-contained spin reference" begin
    mktempdir() do directory
        data = joinpath(directory, "states.h5")
        states = 0.3f0 .* randn(MersenneTwister(91), Float32, 80, 2, 3, 3)
        h5open(data, "w") do h
            h["trajectories/states"] = states
            for (key, value) in ("Theta" => 0.2, "eps" => 0.01, "alpha_perp" => 0.25,
                "alpha_parallel" => 0.03, "gamma" => 4.0)
                h["metadata/$key"] = value
            end
        end
        config = joinpath(@__DIR__, "..", "SoftSpinLLGChain", "fixed_basis", "configs", "reference.toml")
        bundle = SpinReference.reference_bundle(data, config)
        @test size(bundle[:weights]) == (121, 91)
        @test size(bundle[:support]) == (121, 91)
        @test any(bundle[:support])
        @test all(bundle[:weights] .>= 0)
        @test sum(bundle[:weights]) ≈ 1
        @test bundle[:support_frames] == collect(9:80)
        for (a, z) in enumerate(bundle[:mz]), (b, p) in enumerate(bundle[:mp])
            r2 = p^2 + z^2
            @test bundle[:maps]["truth"][1][a, b] ≈ 0.002 + 0.05r2 atol=1e-14
            @test bundle[:maps]["truth"][2][a, b] ≈ 0.002 + 0.006r2 atol=1e-14
            if r2 == 0
                @test isnan(bundle[:maps]["truth"][3][a, b])
                @test isnan(bundle[:maps]["phi"][3][a, b])
            else
                @test bundle[:maps]["truth"][3][a, b] ≈ -0.8 atol=1e-14
                phi = bundle[:phi_block]
                longitudinal = (phi[1, 1] * p^2 + phi[3, 3] * z^2) / r2
                transverse = (2phi[1, 1] + phi[3, 3] - longitudinal) / 2
                @test bundle[:maps]["phi"][1][a, b] ≈ transverse atol=1e-14
                @test bundle[:maps]["phi"][2][a, b] ≈ longitudinal atol=1e-14
                @test bundle[:maps]["phi"][3][a, b] ≈ phi[2, 1] * z / r2 atol=1e-14
            end
        end
        out = joinpath(directory, "reference.bson")
        SpinReference.main([out, data, config])
        saved = BSON.load(out)
        @test saved[:weights] == bundle[:weights]
        @test saved[:support] == bundle[:support]
        @test isequal(saved[:maps], bundle[:maps])
    end
end
