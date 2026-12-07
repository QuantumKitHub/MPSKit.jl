println("
----------------------------------------
|  Default storage of environments      |
----------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: DiskStorage, MemoryStorage, environment_storage, compact_environments!
using TensorKit

const SUPPORTED = MPSKit.REFCOUNTED_MMAP
const DEFAULT = SUPPORTED ? DiskStorage : MemoryStorage

@testset "the default storage" begin
    withenv("MPSKIT_ENV_STORAGE" => nothing) do
        @test MPSKit.Defaults.environment_storage() isa DEFAULT
        # a new object every time
        @test MPSKit.Defaults.environment_storage() !== MPSKit.Defaults.environment_storage()
    end
    # the off switch
    withenv("MPSKIT_ENV_STORAGE" => "memory") do
        @test MPSKit.Defaults.environment_storage_kind() === :memory
        @test MPSKit.Defaults.environment_storage() isa MemoryStorage
        ψ = FiniteMPS(6, ℂ^2, ℂ^4)
        @test environment_storage(environments(ψ, transverse_field_ising(; L = 6), ψ)) isa MemoryStorage
    end
    withenv("MPSKIT_ENV_STORAGE" => "disk") do
        @test MPSKit.Defaults.environment_storage_kind() === :disk
    end
    withenv("MPSKIT_ENV_STORAGE" => "bogus") do
        @test_throws ArgumentError MPSKit.Defaults.environment_storage()
    end
    @test_throws ArgumentError MPSKit.Defaults.set_environment_storage!(:bogus)
    # an explicit DiskStorage still errors where unsupported, and is honoured elsewhere
    SUPPORTED || @test_throws ArgumentError DiskStorage()
end

@testset "environments are in the default storage, each with its own" begin
    withenv("MPSKIT_ENV_STORAGE" => nothing) do
        L = 6
        H = transverse_field_ising(; L)
        ψ = FiniteMPS(L, ℂ^2, ℂ^4)
        e1 = environments(ψ, H, ψ)
        e2 = environments(ψ, H, ψ)
        @test environment_storage(e1) isa DEFAULT
        @test environment_storage(e1) !== environment_storage(e2)
        @test environment_storage(environments(ψ, ψ)) isa DEFAULT

        Hi = transverse_field_ising(; g = 4.0)
        ψi = InfiniteMPS(ℂ^2, ℂ^4)
        ei = environments(ψi, Hi, ψi)
        @test environment_storage(ei) isa DEFAULT
        @test environment_storage(environments(ψi, Hi, ψi)) !== environment_storage(ei)
        @test environment_storage(environments(ψi, Hi, ψi; storage = MemoryStorage())) isa MemoryStorage

        sum_envs = environments(ψ, MPSKit.LazySum([H, H]), ψ)
        @test all(e -> environment_storage(e) isa DEFAULT, sum_envs.envs)
        @test environment_storage(sum_envs.envs[1]) !== environment_storage(sum_envs.envs[2])

        ϕ = LeftGaugedQP(rand, ψi; momentum = 0.3)
        @test environment_storage(environments(ϕ, Hi)) isa DEFAULT
    end
end

@testset "internal environments stay in memory" begin
    withenv("MPSKIT_ENV_STORAGE" => nothing) do
        Hi = transverse_field_ising(; g = 4.0)
        ψ0 = InfiniteMPS(ℂ^2, ℂ^6)
        # all sites at once: VUMPS (default, parallel) and Grassmann with a concurrent scheduler
        ψ, envs, = find_groundstate(ψ0, Hi, VUMPS(; verbosity = 0, maxiter = 5))
        @test environment_storage(envs) isa MemoryStorage
        ψ, envs, = find_groundstate(ψ0, Hi, VUMPS(; verbosity = 0, maxiter = 5, sequential = true))
        @test environment_storage(envs) isa DEFAULT
        @test MPSKit.algorithm_storage(ψ0) isa MemoryStorage
        @test MPSKit.algorithm_storage(FiniteMPS(4, ℂ^2, ℂ^2)) isa DEFAULT
        with_scheduler(MPSKit.DynamicScheduler()) do
            @test MPSKit.grassmann_storage(ψ0) isa MemoryStorage
        end
        with_scheduler(MPSKit.SerialScheduler()) do
            @test MPSKit.grassmann_storage(ψ0) isa DEFAULT
        end

        # finite sweeps that build their own environments go to disk
        L = 6
        H = transverse_field_ising(; L)
        ψf, envsf, = find_groundstate(FiniteMPS(L, ℂ^2, ℂ^4), H, DMRG(; verbosity = 0, maxiter = 3))
        @test environment_storage(envsf) isa DEFAULT

        # expectation values, variances and excitations: no storage that could be inspected, but
        # the quasiparticle boundary environments are explicit memory environments
        ψ, envs, = find_groundstate(ψ0, Hi, VUMPS(; verbosity = 0, tol = 1.0e-10))
        E = expectation_value(ψ, Hi)
        @test E ≈ expectation_value(ψ, Hi, envs)
        @test variance(ψ, Hi) < 1.0e-6
        ϕ = LeftGaugedQP(rand, ψ; momentum = 0.5)
        @test environment_storage(envs) isa MemoryStorage
    end
end

@testset "default and memory give identical results" begin
    withenv("MPSKIT_ENV_STORAGE" => nothing) do
        L = 8
        H = transverse_field_ising(; L)
        ψ0 = FiniteMPS(L, ℂ^2, ℂ^4)
        ψ_d, envs_d, = find_groundstate(copy(ψ0), H, DMRG(; verbosity = 0, maxiter = 10, tol = 1.0e-12))
        ψ_m, envs_m, = find_groundstate(
            copy(ψ0), H, DMRG(; verbosity = 0, maxiter = 10, tol = 1.0e-12),
            environments(ψ0, H, ψ0; storage = MemoryStorage())
        )
        @test environment_storage(envs_d) isa DEFAULT
        @test environment_storage(envs_m) isa MemoryStorage
        @test expectation_value(ψ_d, H) ≈ expectation_value(ψ_m, H) atol = 1.0e-10

        Hi = transverse_field_ising(; g = 4.0)
        ψi = InfiniteMPS(ℂ^2, ℂ^6)
        alg = VUMPS(; verbosity = 0, tol = 1.0e-10, sequential = true, maxiter = 50)
        ψ_d, envs_d, = find_groundstate(ψi, Hi, alg)
        ψ_m, envs_m, = find_groundstate(ψi, Hi, alg, environments(ψi, Hi, ψi; storage = MemoryStorage()))
        @test expectation_value(ψ_d, Hi, envs_d) ≈ expectation_value(ψ_m, Hi, envs_m) atol = 1.0e-9

        # excitations, with the default environments and with memory ones
        E_d, = excitations(Hi, QuasiparticleAnsatz(; tol = 1.0e-8), 0.5, ψ_d, envs_d)
        E_m, = excitations(Hi, QuasiparticleAnsatz(; tol = 1.0e-8), 0.5, ψ_m, envs_m)
        @test E_d ≈ E_m atol = 1.0e-6
    end
end

@testset "small environments do not create scratch files, large ones do" begin
    withenv("MPSKIT_ENV_STORAGE" => nothing) do
        SUPPORTED || return
        H = transverse_field_ising(; L = 6)
        ψ = FiniteMPS(6, ℂ^2, ℂ^4)
        m0 = MPSKit.live_mappings()
        envs = environments(ψ, H, ψ)
        compact_environments!(envs)
        @test MPSKit.live_mappings() == m0
        @test length(environment_storage(envs).buffer) == 0
        # the same with the threshold removed does map
        envs = environments(ψ, H, ψ; storage = DiskStorage())
        compact_environments!(envs; force = true)
        @test length(environment_storage(envs).buffer) > 0
        @test MPSKit.live_mappings() > m0
        # above the threshold, the default maps as well
        envs = environments(ψ, H, ψ; storage = DiskStorage(; threshold = 16))
        compact_environments!(envs)
        @test length(environment_storage(envs).buffer) > 0
    end
end

@testset "mappings are released with the environments" begin
    SUPPORTED || return
    H = transverse_field_ising(; L = 6)
    ψ = FiniteMPS(6, ℂ^2, ℂ^4)
    GC.gc()
    m0 = MPSKit.live_mappings()
    function churn(n)
        for _ in 1:n
            envs = environments(ψ, H, ψ; storage = DiskStorage())
            compact_environments!(envs; force = true)
            envs = environments(ψ, H, ψ) # default: stays on the heap
        end
        return nothing
    end
    churn(5000)
    GC.gc(); GC.gc()
    @test MPSKit.live_mappings() - m0 < 100
end

@testset "an unwritable directory falls back to memory with a warning" begin
    SUPPORTED || return
    file = tempname()
    write(file, "")
    dir = joinpath(file, "scratch") # below a file: cannot be created
    H = transverse_field_ising(; L = 6)
    ψ = FiniteMPS(6, ℂ^2, ℂ^4)
    storage = DiskStorage(; dir, fallback = true, threshold = 0)
    envs = @test_logs (:warn, r"scratch file") match_mode = :any begin
        envs = environments(ψ, H, ψ; storage)
        compact_environments!(envs; force = true)
        envs
    end
    @test length(environment_storage(envs).buffer) == 0
    @test expectation_value(ψ, H, envs) ≈ expectation_value(ψ, H)
    # without the fallback it is an error
    @test_throws Exception begin
        e = environments(ψ, H, ψ; storage = DiskStorage(; dir))
        compact_environments!(e; force = true)
    end
end
