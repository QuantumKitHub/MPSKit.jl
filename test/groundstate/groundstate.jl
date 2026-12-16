println("
-----------------------------
|   Groundstate Algorithms  |
-----------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using TensorKit
using TensorKit: ℙ
using Random

verbosity_full = 5
verbosity_conv = 1

@testset "FiniteMPS ground state" verbose = true begin
    tol = 1.0e-8
    g = 4.0
    D = 6
    L = 10

    models = [
        "nearest-neighbour" => force_planar(transverse_field_ising(; g, L)),
        "long-range, real scalartype" => force_planar(long_range_ising(Float64; g, L)),
        "three-site" => force_planar(three_site_ising(; g, L)),
    ]

    @testset "$name" for (name, H) in models
        @testset "DMRG" begin
            ψ₀ = FiniteMPS(randn, ComplexF64, L, ℙ^2, ℙ^D)
            v₀ = variance(ψ₀, H)

            # test logging
            ψ, envs, info = find_groundstate(
                ψ₀, H, DMRG(; verbosity = verbosity_full, maxiter = 2)
            )

            ψ, envs, info = find_groundstate(
                ψ, H, DMRG(; verbosity = verbosity_conv, maxiter = 10), envs
            )
            v = variance(ψ, H)

            # test using low variance
            @test convergence_measure(info) ≈ 0 atol = 1.0e-3
            @test v < v₀
            @test v < 1.0e-2
            @test info.truncation_errors == zeros(L - 1)

            # restarting from the converged state takes exactly `miniter` sweeps
            _, _, info = find_groundstate(ψ, H, DMRG(; tol = 1.0e-2, miniter = 3, verbosity = 0), envs)
            @test info.numiter == 3
            @test_throws ArgumentError DMRG(; maxiter = 2, miniter = 3)
        end

        @testset "DMRG2" begin
            ψ₀ = FiniteMPS(randn, ComplexF64, L, ℙ^2, ℙ^D)
            v₀ = variance(ψ₀, H)
            trunc = truncrank(floor(Int, D * 1.5))
            # test logging
            ψ, envs, info = find_groundstate(
                ψ₀, H, DMRG2(; verbosity = verbosity_full, maxiter = 2, trunc)
            )

            ψ, envs, info = find_groundstate(
                ψ, H, DMRG2(; verbosity = verbosity_conv, maxiter = 10, trunc), envs
            )
            v = variance(ψ, H)

            # test using low variance
            @test convergence_measure(info) ≈ 0 atol = 1.0e-3
            @test v < v₀
            @test v < 1.0e-2

            @test length(info.truncation_errors) == L - 1
            @test maximum(info.truncation_errors) > 0

            # restarting from the converged state takes exactly `miniter` sweeps
            _, _, info = find_groundstate(
                ψ, H, DMRG2(; tol = 1.0e-2, miniter = 3, verbosity = 0, trunc), envs
            )
            @test info.numiter == 3
            @test_throws ArgumentError DMRG2(; maxiter = 2, miniter = 3, trunc)
        end

        @testset "CBEDMRG" begin
            # start from a small bond so the bond expansion is exercised
            ψ₀ = FiniteMPS(randn, ComplexF64, L, ℙ^2, ℙ^(D ÷ 2))
            v₀ = variance(ψ₀, H)
            expand = OptimalExpand(; trunc = truncrank(D ÷ 2))
            trunc = truncrank(D)

            # test logging
            ψ, envs, info = find_groundstate(
                ψ₀, H, DMRG(; verbosity = verbosity_full, maxiter = 2, alg_expand = expand, trunc)
            )

            ψ, envs, info = find_groundstate(
                ψ, H, DMRG(; verbosity = verbosity_conv, maxiter = 10, alg_expand = expand, trunc), envs
            )
            v = variance(ψ, H)

            # test using low variance
            @test convergence_measure(info) ≈ 0 atol = 1.0e-3
            @test v < v₀
            @test v < 1.0e-2
            # the bond should have grown to the truncation target
            @test dim(left_virtualspace(ψ, L ÷ 2)) == D
        end

        @testset "CBEDMRG (SketchedExpand)" begin
            # randomized bond expansion at single-site cost. The sketch is redrawn every sweep, so an
            # aggressive expansion (a large fraction of the bond) keeps the single-site Galerkin error
            # noisy; a gentle per-sweep increment lets it converge like the deterministic expanders.
            Random.seed!(1234)
            ψ₀ = FiniteMPS(randn, ComplexF64, L, ℙ^2, ℙ^(D ÷ 2))
            v₀ = variance(ψ₀, H)
            expand = SketchedExpand(; trunc = truncrank(2), oversampling = 4)
            trunc = truncrank(D)

            # test logging
            ψ, envs, info = find_groundstate(
                ψ₀, H, DMRG(; verbosity = verbosity_full, maxiter = 2, alg_expand = expand, trunc)
            )

            ψ, envs, info = find_groundstate(
                ψ, H, DMRG(; verbosity = verbosity_conv, maxiter = 15, alg_expand = expand, trunc), envs
            )
            v = variance(ψ, H)

            # test using low variance
            @test convergence_measure(info) ≈ 0 atol = 1.0e-3
            @test v < v₀
            @test v < 1.0e-2
            # the bond should have grown to the truncation target
            @test dim(left_virtualspace(ψ, L ÷ 2)) == D
        end

        @testset "DMRG3S" begin
            # start from a small bond so the post-expansion is exercised, mirroring CBEDMRG above
            Random.seed!(1234)
            ψ₀ = FiniteMPS(randn, ComplexF64, L, ℙ^2, ℙ^(D ÷ 2))
            v₀ = variance(ψ₀, H)
            alg_gauge = DMRG3S(0.1, ExponentialDecay(0.7))  # TODO: match final constructor API
            trunc = truncrank(D)

            # test logging
            ψ, envs, info = find_groundstate(
                ψ₀, H, DMRG(; verbosity = verbosity_full, maxiter = 2, alg_gauge, trunc)
            )

            ψ, envs, info = find_groundstate(
                ψ, H, DMRG(; verbosity = verbosity_conv, maxiter = 10, alg_gauge, trunc), envs
            )
            v = variance(ψ, H)

            # test using low variance
            @test convergence_measure(info) ≈ 0 atol = 1.0e-3
            @test v < v₀
            @test v < 1.0e-2
            # the bond should have grown to the truncation target
            @test dim(left_virtualspace(ψ, L ÷ 2)) == D
        end

        @testset "GradientGrassmann" begin
            ψ₀ = FiniteMPS(randn, ComplexF64, L, ℙ^2, ℙ^D)
            v₀ = variance(ψ₀, H)

            # test logging
            ψ, envs, info = find_groundstate(
                ψ₀, H, GradientGrassmann(; verbosity = verbosity_full, maxiter = 2)
            )

            ψ, envs, info = find_groundstate(
                ψ, H, GradientGrassmann(; tol, verbosity = verbosity_conv, maxiter = 50), envs
            )
            v = variance(ψ, H)

            # test using low variance
            @test convergence_measure(info) ≈ 0 atol = 1.0e-3
            @test v < v₀ && v < 1.0e-2
        end
    end

    fast_tests || @testset "DMRG3S escapes local minimum (Hubig et al. 2015, Sec. VII A)" begin
        L_heis = 20
        H_heis = heisenberg_XXX(ComplexF64, U1Irrep; spin = 1 // 2, L = L_heis)

        Random.seed!(1234)
        ψ_bad = bad_initial_state(H_heis, L_heis)

        ψ_stuck, envs_stuck, info_stuck = find_groundstate(
            ψ_bad, H_heis, DMRG(; verbosity = verbosity_conv, maxiter = 30)
        )
        E_stuck = real(expectation_value(ψ_stuck, H_heis, envs_stuck))

        alg_gauge = DMRG3S(0.1, ExponentialDecay(0.8))
        ψ_escape, envs_escape, info_escape = find_groundstate(
            ψ_bad, H_heis, DMRG(;
                verbosity = verbosity_conv, maxiter = 30,
                alg_gauge, trunc = truncrank(20),
            )
        )
        E_escape = real(expectation_value(ψ_escape, H_heis, envs_escape))

        # paper reports E(α=0) = -6.35479, E(α≠0) = -8.6824724 for this L_heis = 20, S = 1/2 AFM setup
        @test E_escape < E_stuck - 1.0
        @test isapprox(E_escape, -8.6824724; atol = 1.0e-4)
    end
end

@testset "GradientGrassmann preconditioner is positive definite" begin
    # nearly rank-deficient bonds, as for the long-range model above, make the regularized
    # inverse of `ρ = C * C'` ill-conditioned beyond `1 / eps` once the gradient is small
    Grassmann = MPSKit.GrassmannMPS.Grassmann
    Random.seed!(123)
    V, P = ℙ^6, ℙ^2
    S = DiagonalTensorMap([1.0, 0.06, 2.0e-10, 1.5e-10, 5.0e-11, 1.0e-11], V)
    @testset "$T" for T in (Float64, ComplexF64)
        isdescent = map(1:50) do _
            AL = randisometry(T, V ⊗ P, V)
            C = randisometry(T, V, V) * S * randisometry(T, V, V)
            Δ = MPSKit.GrassmannMPS.rmul(Grassmann.project(randn(T, V ⊗ P, V), AL), C')
            Δ = MPSKit.GrassmannMPS.scale!(Δ, 1.0e-9 / norm(Δ.Z))
            PΔ = MPSKit.GrassmannMPS.rmul_rho_inv_regularized(Δ, C; rtol = norm(Δ.Z))
            return real(Grassmann.inner(AL, Δ, PΔ)) > 0
        end
        @test all(isdescent)
    end
end

@testset "InfiniteMPS ground state" verbose = true begin
    tol = 1.0e-8
    g = 4.0
    D = 6

    H_ref = force_planar(transverse_field_ising(; g))
    ψ = InfiniteMPS(ℙ^2, ℙ^D)
    v₀ = variance(ψ, H_ref)

    H_ref_realT = force_planar(transverse_field_ising(Float64; g))
    @test variance(ψ, H_ref_realT) ≈ v₀ atol = 1.0e-10


    @testset "VUMPS (unit cell $unit_cell_size, $schedname)" for unit_cell_size in [1, 3],
            (schedname, scheduler) in SCHEDULERS

        ψ₀ = repeat(InfiniteMPS(ℙ^2, ℙ^D), unit_cell_size)
        H = repeat(H_ref, unit_cell_size)

        ψ′, envs, info = with_scheduler(scheduler) do
            # test logging
            ψ₁, = find_groundstate(
                ψ₀, H, VUMPS(; tol, verbosity = verbosity_full, maxiter = 2)
            )
            return find_groundstate(ψ₁, H, VUMPS(; tol, verbosity = verbosity_conv))
        end
        v = variance(ψ′, H, envs)

        # test using low variance
        @test convergence_measure(info) ≈ 0 atol = 1.0e-3
        @test v < v₀
        @test v < 1.0e-2

        # restarting from the converged state takes exactly `miniter` iterations
        _, _, info = with_scheduler(scheduler) do
            return find_groundstate(ψ′, H, VUMPS(; tol = 1.0e-2, miniter = 3, verbosity = 0), envs)
        end
        @test info.numiter == 3
        @test_throws ArgumentError VUMPS(; maxiter = 2, miniter = 3)
    end

    @testset "VUMPS (long-range, real scalartype)" begin
        H = force_planar(long_range_ising_infinite(Float64; g, L = 3))
        ψ₀ = InfiniteMPS(fill(ℙ^2, 3), fill(ℙ^D, 3))
        v₀ = variance(ψ₀, H)

        ψ′, envs, info = find_groundstate(ψ₀, H, VUMPS(; tol, verbosity = verbosity_conv, maxiter = 20))
        v = variance(ψ′, H, envs)

        # test using low variance
        @test convergence_measure(info) ≈ 0 atol = 1.0e-3
        @test v < v₀
        @test v < 1.0e-2
    end

    @testset "IDMRG" for unit_cell_size in [1, 3]
        ψ = unit_cell_size == 1 ? InfiniteMPS(ℙ^2, ℙ^D) : repeat(ψ, unit_cell_size)
        H = repeat(H_ref, unit_cell_size)

        # test logging
        ψ, envs, info = find_groundstate(
            ψ, H, IDMRG(; tol, verbosity = verbosity_full, maxiter = 2)
        )

        ψ, envs, info = find_groundstate(ψ, H, IDMRG(; tol, verbosity = verbosity_conv))
        v = variance(ψ, H, envs)

        # test using low variance
        @test convergence_measure(info) ≈ 0 atol = 1.0e-3
        @test !haskey(info, :truncation_errors) # single-site IDMRG never truncates
        @test v < v₀
        @test v < 1.0e-2

        # restarting from the converged state takes exactly `miniter` sweeps
        _, _, info = find_groundstate(ψ, H, IDMRG(; tol = 1.0e-2, miniter = 3, verbosity = 0))
        @test info.numiter == 3
        @test_throws ArgumentError IDMRG(; maxiter = 2, miniter = 3)
    end

    @testset "IDMRG (long-range, real scalartype)" begin
        H = force_planar(long_range_ising_infinite(Float64; g, L = 3))
        ψ₀ = InfiniteMPS(fill(ℙ^2, 3), fill(ℙ^D, 3))
        v₀ = variance(ψ₀, H)

        ψ, envs, info = find_groundstate(ψ₀, H, IDMRG(; tol, verbosity = verbosity_conv, maxiter = 20))
        v = variance(ψ, H, envs)

        # test using low variance
        @test convergence_measure(info) ≈ 0 atol = 1.0e-3
        @test v < v₀
        @test v < 1.0e-2
    end

    @testset "IDMRG2" begin
        ψ = repeat(InfiniteMPS(ℙ^2, ℙ^D), 2)
        H = repeat(H_ref, 2)

        trunc = trunctol(; atol = 1.0e-8)

        # test logging
        ψ, envs, info = find_groundstate(
            ψ, H, IDMRG2(; tol, verbosity = verbosity_full, maxiter = 2, trunc)
        )

        ψ, envs, info = find_groundstate(
            ψ, H, IDMRG2(; tol, verbosity = verbosity_conv, trunc)
        )
        v = variance(ψ, H, envs)

        # test using low variance
        @test convergence_measure(info) ≈ 0 atol = 1.0e-3
        @test v < v₀
        @test v < 1.0e-2

        @test length(info.truncation_errors) == length(ψ)
        @test maximum(info.truncation_errors) > 0

        # restarting from the converged state takes exactly `miniter` sweeps
        _, _, info = find_groundstate(ψ, H, IDMRG2(; tol = 1.0e-2, miniter = 3, verbosity = 0, trunc))
        @test info.numiter == 3
        @test_throws ArgumentError IDMRG2(; maxiter = 2, miniter = 3, trunc)
    end

    # Regression: IDMRG2 used to error on a non-abelian (SU2) unit cell due to a space mismatch.
    @testset "IDMRG2 space mismatch (SU2)" begin
        N = 6
        H = repeat(bilinear_biquadratic_model(ComplexF64, SU2Irrep; θ = atan(1 / 3)), N)
        ψ₀ = InfiniteMPS(
            fill(SU2Space(1 => 1), N),
            fill(SU2Space(1 // 2 => 2, 3 // 2 => 1), N)
        )
        alg = IDMRG2(; verbosity = 0, tol = 1.0e-5, trunc = truncrank(32))

        ψ, envs, δ = find_groundstate(ψ₀, H, alg) # used to error
        @test ψ isa InfiniteMPS
    end

    # the gradient is computed concurrently over the unit cell, so the scheduler decides its
    # allocator here too
    @testset "GradientGrassmann (unit cell $unit_cell_size, $schedname)" for unit_cell_size in
            [1, 3], (schedname, scheduler) in SCHEDULERS

        ψ₀ = repeat(InfiniteMPS(ℙ^2, ℙ^D), unit_cell_size)
        H = repeat(H_ref, unit_cell_size)

        ψ′, envs, info = with_scheduler(scheduler) do
            # test logging
            ψ₁, = find_groundstate(
                ψ₀, H, GradientGrassmann(; tol, verbosity = verbosity_full, maxiter = 2)
            )
            return find_groundstate(
                ψ₁, H, GradientGrassmann(; tol, verbosity = verbosity_conv)
            )
        end
        v = variance(ψ′, H, envs)

        # test using low variance
        @test convergence_measure(info) ≈ 0 atol = 1.0e-3
        @test v < v₀
        @test v < 1.0e-2
    end

    @testset "Combination" for unit_cell_size in [1, 3]
        ψ = unit_cell_size == 1 ? InfiniteMPS(ℙ^2, ℙ^D) : repeat(ψ, unit_cell_size)
        H = repeat(H_ref, unit_cell_size)

        alg = VUMPS(; tol = 100 * tol, verbosity = verbosity_conv, maxiter = 10) &
            GradientGrassmann(; tol, verbosity = verbosity_conv, maxiter = 50)
        ψ, envs, info = find_groundstate(ψ, H, alg)

        v = variance(ψ, H, envs)

        # test using low variance
        @test convergence_measure(info) ≈ 0 atol = 1.0e-3
        @test v < v₀
        @test v < 1.0e-2
    end
end

@testset "LazySum FiniteMPS ground state" verbose = true begin
    tol = 1.0e-8
    D = 15
    atol = 1.0e-2
    L = 10

    # test using XXZ model, Δ > 1 is gapped
    spin = 1
    local_operators = [S_x_S_x(; spin), S_y_S_y(; spin), 1.7 * S_z_S_z(; spin)]
    Pspace = space(local_operators[1], 1)
    lattice = fill(Pspace, L)

    mpo_hamiltonians = map(local_operators) do O
        return FiniteMPOHamiltonian(lattice, (i, i + 1) => O for i in 1:(L - 1))
    end

    H_lazy = LazySum(mpo_hamiltonians)
    H = sum(H_lazy)

    ψ₀ = FiniteMPS(randn, ComplexF64, 10, ℂ^3, ℂ^D)
    ψ₀, = find_groundstate(ψ₀, H; tol, verbosity = 1)

    @testset "DMRG" begin
        # test logging passes
        ψ, envs, info = find_groundstate(
            ψ₀, H_lazy, DMRG(; tol, verbosity = verbosity_full, maxiter = 1)
        )

        # compare states
        alg = DMRG(; tol, verbosity = verbosity_conv)
        ψ, envs, info = find_groundstate(ψ, H_lazy, alg)

        @test abs(dot(ψ₀, ψ)) ≈ 1 atol = atol
    end

    @testset "DMRG2" begin
        # test logging passes
        trunc = truncrank(floor(Int, D * 1.5))
        ψ, envs, info = find_groundstate(
            ψ₀, H_lazy, DMRG2(; tol, verbosity = verbosity_full, maxiter = 1, trunc)
        )

        # compare states
        alg = DMRG2(; tol, verbosity = verbosity_conv, trunc)
        ψ, = find_groundstate(ψ₀, H, alg)
        ψ_lazy, envs, info = find_groundstate(ψ₀, H_lazy, alg)

        @test abs(dot(ψ₀, ψ_lazy)) ≈ 1 atol = atol
    end

    @testset "GradientGrassmann" begin
        # test logging passes
        ψ, envs, info = find_groundstate(
            ψ₀, H_lazy, GradientGrassmann(; tol, verbosity = verbosity_full, maxiter = 2)
        )

        # compare states
        alg = GradientGrassmann(; tol, verbosity = verbosity_conv)
        ψ, = find_groundstate(ψ₀, H, alg)
        ψ_lazy, envs, info = find_groundstate(ψ₀, H_lazy, alg)

        @test abs(dot(ψ₀, ψ_lazy)) ≈ 1 atol = atol
    end
end

@testset "LazySum InfiniteMPS ground state" verbose = true begin
    tol = 1.0e-8
    D = 16
    atol = 1.0e-2

    spin = 1
    local_operators = [S_x_S_x(; spin), S_y_S_y(; spin), 0.7 * S_z_S_z(; spin)]
    Pspace = space(local_operators[1], 1)
    lattice = PeriodicVector([Pspace])
    mpo_hamiltonians = map(local_operators) do O
        return InfiniteMPOHamiltonian(lattice, (1, 2) => O)
    end

    H_lazy = LazySum(mpo_hamiltonians)
    H = sum(H_lazy)

    ψ₀ = InfiniteMPS(ℂ^3, ℂ^D)
    ψ₀, = find_groundstate(ψ₀, H; tol, verbosity = 1)

    @testset "VUMPS" begin
        # test logging passes
        ψ, envs, info = find_groundstate(
            ψ₀, H_lazy, VUMPS(; tol, verbosity = verbosity_full, maxiter = 2)
        )

        # compare states
        alg = VUMPS(; tol, verbosity = verbosity_conv)
        ψ, envs, info = find_groundstate(ψ, H_lazy, alg)

        @test abs(dot(ψ₀, ψ)) ≈ 1 atol = atol
    end

    @testset "IDMRG" begin
        # test logging passes
        ψ, envs, info = find_groundstate(
            ψ₀, H_lazy, IDMRG(; tol, verbosity = verbosity_full, maxiter = 2)
        )

        # compare states
        alg = IDMRG(; tol, verbosity = verbosity_conv, maxiter = 300)
        ψ, envs, info = find_groundstate(ψ, H_lazy, alg)

        @test abs(dot(ψ₀, ψ)) ≈ 1 atol = atol
    end

    @testset "IDMRG2" begin
        ψ₀′ = repeat(ψ₀, 2)
        H_lazy′ = repeat(H_lazy, 2)
        H′ = repeat(H, 2)

        trunc = truncrank(floor(Int, D * 1.5))
        # test logging passes
        ψ, envs, info = find_groundstate(
            ψ₀′, H_lazy′, IDMRG2(; tol, verbosity = verbosity_full, maxiter = 2, trunc)
        )

        # compare states
        alg = IDMRG2(; tol, verbosity = verbosity_conv, trunc)
        ψ, envs, info = find_groundstate(ψ, H_lazy′, alg)

        @test abs(dot(ψ₀′, ψ)) ≈ 1 atol = atol
    end

    @testset "GradientGrassmann" begin
        # test logging passes
        ψ, envs, info = find_groundstate(
            ψ₀, H_lazy, GradientGrassmann(; tol, verbosity = verbosity_full, maxiter = 2)
        )

        # compare states
        alg = GradientGrassmann(; tol, verbosity = verbosity_conv)
        ψ, envs, info = find_groundstate(ψ₀, H_lazy, alg)

        @test abs(dot(ψ₀, ψ)) ≈ 1 atol = atol
    end
end

@testset "leading_boundary" verbose = true begin
    tol = 1.0e-4
    verbosity = verbosity_conv
    D = 10
    D1 = 13
    algs = [
        VUMPS(; tol, verbosity), VOMPS(; tol, verbosity),
        GradientGrassmann(; tol, verbosity), IDMRG(; tol, verbosity),
        IDMRG2(; tol, verbosity, trunc = truncrank(D1)),
    ]
    mpo = force_planar(classical_ising())

    ψ₀ = InfiniteMPS([ℙ^2], [ℙ^D])
    @testset "Infinite $i" for (i, alg) in enumerate(algs)
        mpo_i = alg isa IDMRG2 ? repeat(mpo, 2) : mpo
        if alg isa IDMRG2
            ψ2 = repeat(ψ₀, 2)
            ψ, envs = leading_boundary(ψ2, mpo_i, alg)
            @test dim(space(ψ.AL[1, 1], 1)) == dim(space(ψ₀.AL[1, 1], 1)) + (D1 - D)
            @test expectation_value(ψ, mpo_i, envs) ≈ 2.5337^2 atol = 1.0e-3
        else
            ψ, envs = leading_boundary(ψ₀, mpo, alg)
            ψ, envs = changebonds(ψ, mpo, OptimalExpand(; trunc = truncrank(D1 - D)), envs)
            ψ, envs = leading_boundary(ψ, mpo, alg)
            @test dim(space(ψ.AL[1, 1], 1)) == dim(space(ψ₀.AL[1, 1], 1)) + (D1 - D)
            @test expectation_value(ψ, mpo, envs) ≈ 2.5337 atol = 1.0e-3
        end

        # restarting from the converged state takes exactly `miniter` iterations; the loose `tol`
        # leaves room for IDMRG, whose change per sweep jumps up after a restart at this critical point
        alg isa GradientGrassmann && continue
        _, _, info = leading_boundary(
            ψ, mpo_i, MPSKit.setproperties(alg; tol = 1.0e-1, miniter = 3, verbosity = 0)
        )
        @test info.numiter == 3
        @test_throws ArgumentError MPSKit.setproperties(alg; maxiter = 2, miniter = 3)
    end

    fast_tests || @testset "IDMRG2 growing bond dimension" begin
        Random.seed!(1234)
        V = Vect[Z2Irrep](0 => 1, 1 => 1)
        O = randn(ComplexF64, V ⊗ V, V ⊗ V)
        mpo = InfiniteMPO([O, O])
        P = physicalspace(O)
        ψ₀ = InfiniteMPS([P, P], [V, V])
        ψ, envs = leading_boundary(ψ₀, mpo, IDMRG2(; verbosity = 0, maxiter = 1, trunc = truncrank(8)))
        @test ψ isa InfiniteMPS
    end
end

@testset "Sliced groundstate and boundary algorithms" verbose = true begin
    tol = 1.0e-7
    D = 6

    @test_throws ArgumentError DMRG(; slices = 0)
    @test_throws ArgumentError DMRG2(; trunc = truncrank(D), slices = 0)
    @test_throws ArgumentError VUMPS(; slices = 0)
    @test_throws ArgumentError IDMRG(; slices = 0)
    @test_throws ArgumentError IDMRG2(; trunc = truncrank(D), slices = 0)

    @testset "FiniteMPS DMRG / DMRG2 ($name)" for (name, H, V) in [
            ("three-site", three_site_ising(; g = 2.0, L = 6), ℂ^D),
            ("FiniteMPO", FiniteMPO(three_site_ising(; g = 2.0, L = 6)), ℂ^D),
            ("SU2", long_range_heisenberg(; L = 6), Rep[SU₂](0 => 2, 1 // 2 => 2, 1 => 1)),
        ]
        Random.seed!(1234)
        P = physicalspace(H, 1)
        ψ₀ = FiniteMPS(randn, ComplexF64, 6, P, V)
        trunc = truncrank(8)

        ψ1, envs1, _ = find_groundstate(ψ₀, H, DMRG(; tol, maxiter = 10, verbosity = 0))
        ψs, envss, _ = find_groundstate(ψ₀, H, DMRG(; tol, maxiter = 10, verbosity = 0, slices = 3))
        @test expectation_value(ψs, H, envss) ≈ expectation_value(ψ1, H, envs1) atol = 1.0e-6

        ψ2_1, envs2_1, _ = find_groundstate(ψ₀, H, DMRG2(; tol, maxiter = 10, verbosity = 0, trunc))
        ψ2_s, envs2_s, _ = find_groundstate(
            ψ₀, H, DMRG2(; tol, maxiter = 10, verbosity = 0, trunc, slices = 3)
        )
        @test expectation_value(ψ2_s, H, envs2_s) ≈ expectation_value(ψ2_1, H, envs2_1) atol = 1.0e-6
    end

    @testset "InfiniteMPS VUMPS / IDMRG / IDMRG2" begin
        H = force_planar(long_range_ising_infinite(Float64; g = 4.0, L = 3))
        Random.seed!(1234)
        ψ₀ = InfiniteMPS(fill(ℙ^2, 3), fill(ℙ^D, 3))
        trunc = trunctol(; atol = 1.0e-8)

        ψ_ref, envs_ref, _ = find_groundstate(ψ₀, H, VUMPS(; tol, maxiter = 15, verbosity = 0))
        E_ref = expectation_value(ψ_ref, H, envs_ref)

        for (schedname, scheduler) in SCHEDULERS
            ψ_v, envs_v, _ = with_scheduler(scheduler) do
                return find_groundstate(ψ₀, H, VUMPS(; tol, maxiter = 15, verbosity = 0, slices = 3))
            end
            @test expectation_value(ψ_v, H, envs_v) ≈ E_ref atol = 1.0e-5
        end

        ψ_i1, envs_i1, _ = find_groundstate(ψ₀, H, IDMRG(; tol, maxiter = 15, verbosity = 0, slices = 3))
        @test expectation_value(ψ_i1, H, envs_i1) ≈ E_ref atol = 1.0e-5

        ψ_i2_s, envs_i2_s, _ = find_groundstate(
            ψ₀, H, IDMRG2(; tol, maxiter = 30, verbosity = 0, trunc, slices = 3)
        )
        @test expectation_value(ψ_i2_s, H, envs_i2_s) ≈ E_ref atol = 1.0e-5
    end

    @testset "InfiniteMPO leading_boundary VUMPS / IDMRG2" begin
        mpo = force_planar(classical_ising())
        Random.seed!(1234)
        ψ₀ = InfiniteMPS([ℙ^2], [ℙ^D])
        ψ_ref, envs_ref, _ = leading_boundary(ψ₀, mpo, VUMPS(; tol = 1.0e-6, maxiter = 15, verbosity = 0))
        ψ_s, envs_s, _ = leading_boundary(
            ψ₀, mpo, VUMPS(; tol = 1.0e-6, maxiter = 15, verbosity = 0, slices = 3)
        )
        @test expectation_value(ψ_s, mpo, envs_s) ≈ expectation_value(ψ_ref, mpo, envs_ref) atol = 1.0e-5

        mpo2 = repeat(mpo, 2)
        ψ2 = repeat(ψ₀, 2)
        ψ2_ref, envs2_ref, _ = leading_boundary(
            ψ2, mpo2, IDMRG2(; tol = 1.0e-6, maxiter = 15, verbosity = 0, trunc = truncrank(8))
        )
        ψ2_s, envs2_s, _ = leading_boundary(
            ψ2, mpo2, IDMRG2(; tol = 1.0e-6, maxiter = 15, verbosity = 0, trunc = truncrank(8), slices = 3)
        )
        @test expectation_value(ψ2_s, mpo2, envs2_s) ≈
            expectation_value(ψ2_ref, mpo2, envs2_ref) atol = 1.0e-4
    end
end
