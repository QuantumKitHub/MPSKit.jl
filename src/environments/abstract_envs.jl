"""
    abstract type AbstractEnvironments end

Abstract supertype for all environment types.
"""
abstract type AbstractMPSEnvironments end

@doc """
    environments(below, operator, above, [alg]; kwargs...)
    environments(below, above)

Construct the environments for the `operator` sandwiched between the states `below` (bra) and `above` (ket).
The keyword arguments or `alg` struct can be used to control the settings needed for computing the environments.

# Storage

By default the environment tensors are stored in memory-mapped scratch files in
[`Defaults.envdir`](@ref MPSKit.Defaults.envdir), i.e. in [`DiskStorage`](@ref MPSKit.DiskStorage), where
that is supported (Julia 1.11 or later on Unix); elsewhere, and for tensors that cannot be mapped, they are
held in [`MemoryStorage`](@ref MPSKit.MemoryStorage). Use the keyword `storage` to choose, e.g.
`storage = MemoryStorage()`, or switch the default off with `MPSKit.Defaults.set_environment_storage!(:memory)`
or `MPSKIT_ENV_STORAGE=memory`, see [`Defaults.environment_storage`](@ref MPSKit.Defaults.environment_storage).
Known consequences: finite sweeps do not cache the prepared halves of the effective Hamiltonians in
`DiskStorage`, which costs about 9-10% of the time (and more allocations) in `DMRG` and `DMRG2`, and a scratch directory on a
`tmpfs` gives no memory benefit. Environments that algorithms construct for their own temporary use, such as for
`expectation_value`, `variance` and excitations, and the default environments of algorithms that use all sites at once
(`VUMPS`, `GradientGrassmann` with concurrent scheduler), are held in memory.

The two-argument form `environments(below, above)` (with two states) constructs the overlap environments, i.e. the operator-free environments between the bra `below` and the ket `above`.

!!! note
    The operator form requires an explicit `above`; there is no two-argument
    `environments(below, operator)` shorthand. Because a two-argument call is the overlap form,
    the second argument cannot be disambiguated between a ket (overlap) and an operator — this is
    genuinely undecidable for density matrices, where states and operators share a representation.
""" environments

"""
    compact_environments!(envs; kwargs...) -> Bool

Compact the storage of the environment tensors of `envs`, see [`compact!`](@ref MPSKit.compact!).
This is a no-op for environments that are kept in [`MemoryStorage`](@ref). Algorithms call this
in between sweeps, when no effective Hamiltonian is in use.
"""
compact_environments!(envs; kwargs...) = false

# Locking
# -------
Base.lock(f::Function, envs::AbstractMPSEnvironments) = lock(f, envs.lock)
Base.lock(envs::AbstractMPSEnvironments) = lock(envs.lock)
Base.unlock(envs::AbstractMPSEnvironments) = unlock(envs.lock);

# Allocating tensors
# ------------------
function allocate_GL(bra::AbstractMPS, mpo::AbstractMPO, ket::AbstractMPS, i::Int)
    T = Base.promote_type(scalartype(bra), scalartype(mpo), scalartype(ket))
    M = TensorKit.promote_storagetype(T, eltype(mpo), eltype(bra), eltype(ket))
    S = TensorKit.check_spacetype(bra, mpo, ket)
    V = left_virtualspace(bra, i) ⊗ left_virtualspace(mpo, i)' ←
        left_virtualspace(ket, i)
    if V isa BlockTensorKit.TensorMapSumSpace
        TT = blocktensormaptype(S, numout(V), numin(V), M)
    else
        TT = tensormaptype(S, numout(V), numin(V), M)
    end
    return TT(undef, V)
end

function allocate_GR(bra::AbstractMPS, mpo::AbstractMPO, ket::AbstractMPS, i::Int)
    T = Base.promote_type(scalartype(bra), scalartype(mpo), scalartype(ket))
    M = TensorKit.promote_storagetype(T, eltype(mpo), eltype(bra), eltype(ket))
    S = TensorKit.check_spacetype(bra, mpo, ket)
    V = right_virtualspace(ket, i) ⊗ right_virtualspace(mpo, i) ←
        right_virtualspace(bra, i)
    if V isa BlockTensorKit.TensorMapSumSpace
        TT = blocktensormaptype(S, numout(V), numin(V), M)
    else
        TT = tensormaptype(S, numout(V), numin(V), M)
    end
    return TT(undef, V)
end

function allocate_GBL(bra::QP, mpo::AbstractMPO, ket::QP, i::Int)
    T = Base.promote_type(scalartype(bra), scalartype(mpo), scalartype(ket))
    M = TensorKit.promote_storagetype(T, eltype(mpo), eltype(bra), eltype(ket))
    S = TensorKit.check_spacetype(bra, mpo, ket)
    V = left_virtualspace(bra.left_gs, i) ⊗ left_virtualspace(mpo, i)' ←
        auxiliaryspace(ket)' ⊗ left_virtualspace(ket.right_gs, i)
    if V isa BlockTensorKit.TensorMapSumSpace
        TT = blocktensormaptype(S, numout(V), numin(V), M)
    else
        TT = tensormaptype(S, numout(V), numin(V), M)
    end
    return TT(undef, V)
end

function allocate_GBR(bra::QP, mpo::AbstractMPO, ket::QP, i::Int)
    T = Base.promote_type(scalartype(bra), scalartype(mpo), scalartype(ket))
    M = TensorKit.promote_storagetype(T, eltype(mpo), eltype(bra), eltype(ket))
    S = TensorKit.check_spacetype(bra, mpo, ket)
    V = right_virtualspace(ket.left_gs, i) ⊗ right_virtualspace(mpo, i) ←
        auxiliaryspace(ket)' ⊗ right_virtualspace(bra.right_gs, i)
    if V isa BlockTensorKit.TensorMapSumSpace
        TT = blocktensormaptype(S, numout(V), numin(V), M)
    else
        TT = tensormaptype(S, numout(V), numin(V), M)
    end
    return TT(undef, V)
end

# Environment algorithms
# ----------------------
"""
    environment_alg(below, operator, above; kwargs...)

Determine an appropriate algorithm for computing the environments, based on the given `kwargs...`.
"""
function environment_alg(
        ::Union{InfiniteMPS, MultilineMPS}, ::Union{InfiniteMPO, MultilineMPO},
        ::Union{InfiniteMPS, MultilineMPS};
        tol = Defaults.tol, maxiter = Defaults.maxiter, krylovdim = Defaults.krylovdim,
        verbosity = Defaults.VERBOSE_NONE, eager = true
    )
    return Arnoldi(; tol, maxiter, krylovdim, verbosity, eager)
end
function environment_alg(
        below, ::InfiniteMPOHamiltonian, above;
        tol = Defaults.tol, maxiter = Defaults.maxiter, krylovdim = Defaults.krylovdim,
        verbosity = Defaults.VERBOSE_NONE, kwargs...
    )
    max_krylovdim = ceil(Int, dim(left_virtualspace(above, 1)) * dim(left_virtualspace(below, 1)))
    return GMRES(; tol, maxiter, krylovdim = min(max_krylovdim, krylovdim), verbosity)
end
function environment_alg(
        ::Union{InfiniteQP, MultilineQP}, ::Union{InfiniteMPO, MultilineMPO},
        ::Union{InfiniteQP, MultilineQP};
        tol = Defaults.tol, maxiter = Defaults.maxiter, krylovdim = Defaults.krylovdim,
        verbosity = Defaults.VERBOSE_NONE, kwargs...
    )
    return GMRES(; tol, maxiter, krylovdim, verbosity)
end

"""
    resolve_environment_solver(alg, below, operator, above)

Resolve an environment algorithm `alg` into a concrete iterative solver for the given problem.
A `KrylovKit` algorithm is returned as-is; the `DefaultAlgorithm`/`DynamicTol` configuration
wrappers are translated via [`environment_alg`](@ref).
"""
resolve_environment_solver(alg, below, operator, above) = alg
function resolve_environment_solver(alg::DefaultAlgorithm, below, operator, above)
    return environment_alg(below, operator, above; alg.kwargs...)
end
function resolve_environment_solver(alg::DynamicTol, below, operator, above)
    return resolve_environment_solver(alg.alg, below, operator, above)
end
