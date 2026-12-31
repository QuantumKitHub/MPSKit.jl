println("
--------------------------------------
|   InfiniteMPOHamiltonian tests     |
--------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using TensorKit
using TensorKit: ℙ
using Random

pspaces = PSPACES_TRIPLE
vspaces = VSPACES_TRIPLE
if fast_tests
    pspaces = pspaces[1:1]
    vspaces = vspaces[1:1]
end

@testset "InfiniteMPOHamiltonian $(sectortype(pspace))" for (pspace, Dspace) in zip(pspaces, vspaces)
    # generate a 1-2-3 body interaction
    operators = ntuple(3) do i
        O = rand(ComplexF64, pspace^i, pspace^i)
        return O += O'
    end

    H1 = InfiniteMPOHamiltonian(operators[1])
    H2 = InfiniteMPOHamiltonian(operators[2])
    H3 = repeat(InfiniteMPOHamiltonian(operators[3]), 2)

    # make a teststate to measure expectation values for
    ψ1 = InfiniteMPS([pspace], [Dspace])
    ψ2 = InfiniteMPS([pspace, pspace], [Dspace, Dspace])

    e1 = expectation_value(ψ1, H1)
    e2 = expectation_value(ψ1, H2)

    H1 = 2 * H1 - [1]
    @test e1 * 2 - 1 ≈ expectation_value(ψ1, H1) atol = 1.0e-10

    H1 = H1 + H2

    @test e1 * 2 + e2 - 1 ≈ expectation_value(ψ1, H1) atol = 1.0e-10

    H1 = repeat(H1, 2)

    e1 = expectation_value(ψ2, H1)
    e3 = expectation_value(ψ2, H3)

    @test e1 + e3 ≈ expectation_value(ψ2, H1 + H3) atol = 1.0e-10

    H4 = H1 + H3
    @test real(expectation_value(ψ2, H4)) >= 0

    O1_real = project_hermitian!(randn(Float64, pspace, pspace))
    O2_real = project_hermitian!(randn(Float64, pspace ⊗ pspace, pspace ⊗ pspace))
    Hreal_long_range = InfiniteMPOHamiltonian(O1_real) + InfiniteMPOHamiltonian(O2_real)
    Hcomplex_local = InfiniteMPOHamiltonian(operators[1])

    @test scalartype(Hreal_long_range) == Float64
    @test scalartype(Hcomplex_local) == ComplexF64
    for H in (
            Hreal_long_range + Hcomplex_local, Hcomplex_local + Hreal_long_range,
            Hreal_long_range - Hcomplex_local, Hcomplex_local - Hreal_long_range,
        )
        @test scalartype(H) == ComplexF64
    end
    @test expectation_value(ψ1, Hreal_long_range + Hcomplex_local) ≈
        expectation_value(ψ1, Hreal_long_range) + expectation_value(ψ1, Hcomplex_local) atol = 1.0e-10
end

@testset "InfiniteMPOHamiltonian canonical forms $(sectortype(pspace))" for (pspace, Dspace) in zip(pspaces, vspaces)
    O₂ = rand(ComplexF64, pspace^2, pspace^2)
    O₂ += O₂'
    O₃ = rand(ComplexF64, pspace^3, pspace^3)
    O₃ += O₃'
    lattice = PeriodicVector(fill(pspace, 2))
    H = InfiniteMPOHamiltonian(lattice, (i, i + 1) => O₂ for i in 1:2) +
        InfiniteMPOHamiltonian(lattice, (i, i + 1, i + 2) => O₃ for i in 1:2)

    ψ = InfiniteMPS(rand, ComplexF64, fill(pspace, 2), fill(Dspace, 2))
    E = expectation_value(ψ, H)

    # the upper-left block `[1 C; 0 A]` has orthonormal columns
    HL, = MPSKit.left_canonicalize!(copy(H))
    @test expectation_value(ψ, HL) ≈ E
    for W in parent(HL)
        V = MPSKit.SparseBlockTensorMap(W)[1:(end - 1), 1, 1, 1:(end - 1)]
        @plansor G[r; r′] := conj(V[l p; p′ r]) * V[l p; p′ r′]
        G = TensorMap(G) / dim(physicalspace(W))
        @test G ≈ id(domain(G))
    end

    # the lower-right block `[A B; 0 1]` has orthonormal rows
    HR, = MPSKit.right_canonicalize!(copy(H))
    @test expectation_value(ψ, HR) ≈ E
    for W in parent(HR)
        V = MPSKit.SparseBlockTensorMap(W)[2:end, 1, 1, 2:end]
        @plansor G[l; l′] := V[l p; p′ r] * conj(V[l′ p; p′ r])
        G = TensorMap(G) / dim(physicalspace(W))
        @test G ≈ id(codomain(G))
    end
end

@testset "Float32 InfiniteMPOHamiltonian canonicalization default tol floor" begin
    @test MPSKit._clamp_tolgauge(MPSKit.Defaults.tolgauge, ComplexF64; factor = 300) === MPSKit.Defaults.tolgauge
    @test MPSKit._clamp_tolgauge(MPSKit.Defaults.tolgauge, ComplexF32; factor = 300) ≈ 300 * eps(Float32)
    @test MPSKit._clamp_tolgauge(1.0e-8, ComplexF32; factor = 300) === 1.0e-8

    X32 = TensorMap(ComplexF32[0 1; 1 0], ℂ^2 ← ℂ^2)
    Z32 = TensorMap(ComplexF32[1 0; 0 -1], ℂ^2 ← ℂ^2)
    terms = Any[(1,) => Z32]
    for d in 1:15
        push!(terms, (1, 1 + d) => (1.0f0 / d^2) * (Z32 ⊗ Z32))
        push!(terms, (1, 1 + d) => (0.5f0 / d^2) * (X32 ⊗ X32))
    end
    H32 = InfiniteMPOHamiltonian(fill(ℂ^2, 1), terms...)
    Random.seed!(0)
    ψ32 = InfiniteMPS(rand, ComplexF32, [ℂ^2], [ℂ^4])
    E32 = expectation_value(ψ32, H32)

    HL32, = @test_logs MPSKit.left_canonicalize!(copy(H32); verbosity = 1)
    @test expectation_value(ψ32, HL32) ≈ E32 atol = 1.0e-4
    HR32, = @test_logs MPSKit.right_canonicalize!(copy(H32); verbosity = 1)
    @test expectation_value(ψ32, HR32) ≈ E32 atol = 1.0e-4
end
