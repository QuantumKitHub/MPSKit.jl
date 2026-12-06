println("
----------------------------------------
|  Environments in DiskStorage          |
----------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: DiskStorage, MemoryStorage, compact_environments!, inbuffer, recalculate!
using TensorKit
using TensorKit: ℙ
using BlockTensorKit
using BlockTensorKit: nonzero_values
using Random

_blocks(t::TensorMap) = (t,)
_blocks(t::AbstractBlockTensorMap) = collect(nonzero_values(t))
mapped(envs, ts) = all(t -> all(b -> inbuffer(b, envs.storage.buffer), _blocks(t)), ts)

if MPSKit.REFCOUNTED_MMAP
    @testset "finite environments: $name" for (name, alg) in [
            "DMRG" => DMRG(; maxiter = 4, verbosity = 0, tol = 1.0e-10),
            "DMRG2" => DMRG2(; maxiter = 4, verbosity = 0, tol = 1.0e-10, trunc = truncrank(24)),
        ]
        L = 8
        H = transverse_field_ising(; g = 1.5, L)
        Random.seed!(1234)
        D = alg isa DMRG2 ? 2 : 12
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^D)

        ψ_mem, envs_mem, = find_groundstate(ψ₀, H, alg, environments(ψ₀, H, ψ₀))
        envs₀ = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        ψ_disk, envs_disk, = find_groundstate(ψ₀, H, alg, envs₀)

        @test envs_disk.storage isa DiskStorage
        @test expectation_value(ψ_disk, H, envs_disk) ≈ expectation_value(ψ_mem, H, envs_mem) atol = 1.0e-8
        # environments queried after in-place updates agree with freshly computed ones
        fresh = environments(ψ_disk, H, ψ_disk)
        for i in 1:L
            @test MPSKit.leftenv(envs_disk, i, ψ_disk) ≈ MPSKit.leftenv(fresh, i, ψ_disk)
            @test MPSKit.rightenv(envs_disk, i, ψ_disk) ≈ MPSKit.rightenv(fresh, i, ψ_disk)
        end
        compact_environments!(envs_disk; force = true)
        @test mapped(envs_disk, envs_disk.GLs)
        @test mapped(envs_disk, envs_disk.GRs)
        @test expectation_value(ψ_disk, H, envs_disk) ≈ expectation_value(ψ_mem, H, envs_mem) atol = 1.0e-8
    end

    @testset "infinite environments: sequential = $sequential" for sequential in (false, true)
        H = repeat(transverse_field_ising(; g = 3.0), 3)
        ψ₀ = InfiniteMPS(fill(ℂ^2, 3), fill(ℂ^12, 3))
        alg = VUMPS(; verbosity = 0, tol = 1.0e-9, sequential)
        ψ_mem, envs_mem, = find_groundstate(ψ₀, H, alg)
        envs₀ = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        ψ_disk, envs_disk, = find_groundstate(ψ₀, H, alg, envs₀)
        @test envs_disk.storage isa DiskStorage
        @test sum(expectation_value(ψ_disk, H, envs_disk)) ≈
            sum(expectation_value(ψ_mem, H, envs_mem)) atol = 1.0e-8
        compact_environments!(envs_disk; force = true)
        @test mapped(envs_disk, envs_disk.GLs)
        @test mapped(envs_disk, envs_disk.GRs)
        # updates are written into the mapped tensors
        recalculate!(envs_disk, ψ_disk, H, ψ_disk; tol = 1.0e-10)
        @test mapped(envs_disk, envs_disk.GLs)
        @test mapped(envs_disk, envs_disk.GRs)
    end

    @testset "infinite MPO environments" begin
        O = force_planar(classical_ising())
        ψ₀ = InfiniteMPS([ℙ^2], [ℙ^10])
        alg = VUMPS(; verbosity = 0)
        ψ_mem, envs_mem, = leading_boundary(ψ₀, O, alg)
        ψ_disk, envs_disk, = leading_boundary(
            ψ₀, O, alg, environments(ψ₀, O, ψ₀; storage = DiskStorage())
        )
        @test expectation_value(ψ_disk, O, envs_disk) ≈ expectation_value(ψ_mem, O, envs_mem) atol = 1.0e-8
    end

    @testset "time evolution" begin
        L = 6
        H = transverse_field_ising(; g = 1.5, L)
        ψ₀ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^8)
        alg = TDVP()
        ψ_mem = ψ_disk = ψ₀
        envs_mem = environments(ψ₀, H, ψ₀)
        envs_disk = environments(ψ₀, H, ψ₀; storage = DiskStorage())
        for n in 0:2
            ψ_mem, envs_mem = timestep(ψ_mem, H, 0.05 * n, 0.05, alg, envs_mem)
            ψ_disk, envs_disk = timestep(ψ_disk, H, 0.05 * n, 0.05, alg, envs_disk)
        end
        @test abs(dot(ψ_mem, ψ_disk)) ≈ 1 atol = 1.0e-8
    end

    @testset "quasiparticle environments" begin
        H = transverse_field_ising(; g = 4.0)
        ψ = InfiniteMPS(ℂ^2, ℂ^8)
        ψ, envs, = find_groundstate(ψ, H, VUMPS(; verbosity = 0, tol = 1.0e-10))
        ϕ = LeftGaugedQP(rand, ψ; momentum = 0.3)

        qp_mem = environments(ϕ, H, ϕ; lenvs = envs)
        qp_disk = environments(ϕ, H, ϕ; lenvs = envs, storage = DiskStorage())
        for i in 1:length(ϕ)
            @test qp_disk.leftBenvs[i] ≈ qp_mem.leftBenvs[i]
            @test qp_disk.rightBenvs[i] ≈ qp_mem.rightBenvs[i]
        end
        @test mapped(qp_disk, qp_disk.leftBenvs)
        @test mapped(qp_disk, qp_disk.rightBenvs)

        # the effective Hamiltonian generates the left environments on the fly
        H3 = repeat(H, 3)
        ψ3, envs3, = find_groundstate(
            InfiniteMPS(fill(ℂ^2, 3), fill(ℂ^8, 3)), H3, VUMPS(; verbosity = 0)
        )
        ϕ3 = LeftGaugedQP(rand, ψ3; momentum = 0.7)
        E = MPSKit.effective_excitation_renormalization_energy(H3, ϕ3, envs3, envs3)
        Heff = MPSKit.EffectiveExcitationHamiltonian(H3, envs3, envs3, E)
        ref = MPSKit.effective_excitation_hamiltonian(
            H3, ϕ3, environments(ϕ3, H3; lenvs = envs3), E
        )
        for scheduler in (MPSKit.SerialScheduler(), MPSKit.DynamicScheduler())
            @test norm(Heff(ϕ3; scheduler) - ref) < 1.0e-10 * norm(ref)
        end

        L = 8
        Hf = transverse_field_ising(; g = 4.0, L)
        ψf, = find_groundstate(FiniteMPS(L, ℂ^2, ℂ^8), Hf, DMRG(; verbosity = 0))
        ϕf = LeftGaugedQP(rand, ψf)
        qpf_mem = environments(ϕf, Hf)
        qpf_disk = environments(ϕf, Hf; storage = DiskStorage())
        for i in 1:L
            @test qpf_disk.leftBenvs[i] ≈ qpf_mem.leftBenvs[i]
            @test qpf_disk.rightBenvs[i] ≈ qpf_mem.rightBenvs[i]
        end
        @test mapped(qpf_disk, qpf_disk.leftBenvs)
    end
end

@testset "buffered products with a ManualAllocator" begin
    ψ = InfiniteMPS(fill(ℂ^2, 3), fill(ℂ^12, 3))
    x = rand(ComplexF64, ℂ^12 ← ℂ^12)
    T = MPSKit.TransferMatrix(ψ.AL, ψ.AL)
    Tm = MPSKit.TransferMatrix(ψ.AL, ψ.AL; allocator = MPSKit.ManualAllocator())
    @test Tm(x) ≈ T(x)
end

@testset "SketchedExpand on InfiniteMPS: unit cell $L, style $style" for L in (1, 2), style in (:two_site, :three_s)
    H = repeat(transverse_field_ising(; g = 1.5), L)
    ψ = InfiniteMPS(fill(ℂ^2, L), fill(ℂ^4, L))
    envs = environments(ψ, H, ψ)
    E = sum(expectation_value(ψ, H, envs))
    ψ′, envs′ = changebonds(ψ, H, SketchedExpand(; trunc = truncrank(2)), envs; style)
    @test dim(left_virtualspace(ψ′, 1)) > 4
    # the environments of the caller are left alone
    @test sum(expectation_value(ψ, H, envs)) ≈ E
end
