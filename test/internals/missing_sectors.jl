using Test, MPSKit, TensorKit, LinearAlgebra

@testset "Bond contractions with missing sectors" begin
    X = U1Space(0 => 1)
    Y = U1Space(1 => 1)
    W = X ⊕ Y
    A = ones(ComplexF64, W ← X)
    B = ones(ComplexF64, X ⊗ X ← W)
    @testset "front" begin
        for β in (0.0, 1.0, 3.0)
            C = ones(ComplexF64, W ⊗ X ← W)
            MPSKit.mul_front!(C, A, B, 2.0, β)
            @test only(block(C, U1Irrep(0))) ≈ 2 + β
            @test only(block(C, U1Irrep(1))) ≈ β
        end
    end
    @testset "tail" begin
        # D and E have blocks in charges 2 and 0 respectively. The output only has charge 1.
        Z = U1Space(2 => 1)
        V = X ⊕ Z
        U = Y ⊕ Z
        for β in (0.0, 1.0, 3.0)
            D = ones(ComplexF64, U ← V ⊗ X)
            E = ones(ComplexF64, V ← W)
            F = ones(ComplexF64, U ← W ⊗ X)
            MPSKit.mul_tail!(F, D, E, 2.0, β)
            @test only(block(F, U1Irrep(1))) ≈ β
        end
    end
    @testset "MPS tail" begin
        @test MPSKit.mul_tail(B, A) ≈ B * A
    end
end

@testset "Prepared AC with missing fused sectors" begin
    P = U1Space(-1 => 1, 0 => 1, 1 => 1)
    X = U1Space(0 => 1)
    ψ = FiniteMPS(ones, ComplexF64, 2, P, X)
    H = FiniteMPO(ones(ComplexF64, P^2 ← P^2))
    envs = environments(ψ, H, ψ)
    # The fused left leg has charges ±1, but the MPS bond only carries charge 0.
    x = ψ.AC[1]
    direct = MPSKit.AC_hamiltonian(1, ψ, H, ψ, envs; prepare = false)
    prepared = MPSKit.AC_hamiltonian(1, ψ, H, ψ, envs; prepare = true)
    @test direct(x) ≈ x
    @test prepared(x) ≈ direct(x)

    @testset "One-site DMRG" begin
        state, _, info = find_groundstate(ψ, H, DMRG(maxiter = 1, verbosity = 0))
        @test info.numiter == 1
        @test norm(state) ≈ 1
        @test expectation_value(state, H) ≈ 1
    end
end
