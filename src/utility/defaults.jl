"""
    module Defaults

Some default values and settings for MPSKit.
"""
module Defaults

import KrylovKit: GMRES, CG, Arnoldi, Lanczos
using OhMyThreads
using ..MPSKit: DynamicTol, AdaptiveKrylov
import ..MPSKit
using Preferences: Preferences, @load_preference, @set_preferences!
using TensorKit: TensorKit
using TensorOperations: DefaultBackend
using MatrixAlgebraKit: DefaultAlgorithm, Householder

const VERBOSE_NONE = 0
const VERBOSE_WARN = 1
const VERBOSE_CONV = 2
const VERBOSE_ITER = 3
const VERBOSE_ALL = 4

const eltype = ComplexF64
const maxiter = 200
const tolgauge = 1.0e-13
const tol = 1.0e-10
const verbosity = VERBOSE_ITER
const dynamic_tols = true
const tol_min = 1.0e-14
const tol_max = 1.0e-4
const eigs_tolfactor = 1.0e-3
const gauge_tolfactor = 1.0e-6
const envs_tolfactor = 1.0e-4
const krylovdim = 30

_finalize(iter, state, opp, envs) = (state, envs)

const linearsolver = GMRES(; tol, maxiter)
const eigsolver = Arnoldi(; tol, maxiter, eager = true)

# Default algorithms
# ------------------

alg_svd() = DefaultAlgorithm()
alg_orth() = Householder(; positive = true)

"""
    backend()

The default backend for tensor contractions and index manipulations.

`TensorOperations.DefaultBackend` is a placeholder rather than a CPU backend: the actual
implementation is selected from the types of the tensors involved, so this is already the right
choice for GPU-backed states.
"""
backend() = DefaultBackend()

function alg_gauge(;
        tol = tolgauge, maxiter = maxiter, verbosity = VERBOSE_WARN,
        alg_orth = alg_orth(),
        dynamic_tols = dynamic_tols, tol_min = tol_min, tol_max = tol_max,
        tol_factor = gauge_tolfactor
    )
    alg = (; tol, maxiter, verbosity, alg_orth)
    return dynamic_tols ? DynamicTol(alg, tol_min, tol_max, tol_factor) : alg
end

function alg_eigsolve(;
        ishermitian = true, tol = tol, maxiter = maxiter, verbosity = 0,
        eager = true, krylovdim = krylovdim, dynamic_tols = dynamic_tols, tol_min = tol_min,
        tol_max = tol_max, tol_factor = eigs_tolfactor, adaptive = false, adaptive_kwargs...
    )
    adaptive && return AdaptiveKrylov(; ishermitian, adaptive_kwargs...)
    alg = ishermitian ? Lanczos(; tol, maxiter, eager, krylovdim, verbosity) :
        Arnoldi(; tol, maxiter, eager, krylovdim, verbosity)
    return dynamic_tols ? DynamicTol(alg, tol_min, tol_max, tol_factor) : alg
end

function alg_linsolve(;
        isposdef = false, tol = tol, maxiter = maxiter,
        krylovdim = krylovdim, verbosity = 0, dynamic_tols = dynamic_tols,
        tol_min = tol_min, tol_max = tol_max, tol_factor = eigs_tolfactor, truncation_factor = 1.0e-1
    )
    # KrylovKit has no `linsolve` for `MINRES`, so the hermitian-indefinite case also uses GMRES
    base = isposdef ? CG(; tol, maxiter, verbosity) :
        GMRES(; tol, maxiter, krylovdim, verbosity)
    return dynamic_tols ? DynamicTol(base, tol_min, tol_max, tol_factor, truncation_factor) : base
end

function alg_environments(;
        tol = tol, maxiter = maxiter, verbosity = 0, krylovdim = krylovdim, eager = true,
        dynamic_tols = dynamic_tols, tol_min = tol_min, tol_max = tol_max,
        tol_factor = envs_tolfactor
    )
    alg = DefaultAlgorithm(; tol, maxiter, verbosity, eager, krylovdim)
    return dynamic_tols ? DynamicTol(alg, tol_min, tol_max, tol_factor) : alg
end

function alg_expsolve(;
        tol = tol, maxiter = maxiter, verbosity = 0, ishermitian = true,
        krylovdim = krylovdim
    )
    return ishermitian ? Lanczos(; tol, maxiter, krylovdim, verbosity) :
        Arnoldi(; tol, maxiter, krylovdim, verbosity)
end

"""
   const scheduler

The current settings for multi-threading, typically used to parallelize over unitcells.
This value is best controlled using [`set_scheduler!`](@ref).
"""
const scheduler = Ref{Scheduler}()

"""
    set_scheduler!([scheduler]; kwargs...)

Set the `OhMyThreads` multi-threading scheduler parameters.

The function either accepts a `scheduler` as an `OhMyThreads.Scheduler` or as a symbol where the corresponding parameters are specified as keyword arguments.
For a detailed description of all schedulers and their keyword arguments consult the [`OhMyThreads` documentation](https://juliafolds2.github.io/OhMyThreads.jl/stable/refs/api/#Schedulers).
"""
function set_scheduler!(sc = OhMyThreads.Implementation.NotGiven(); kwargs...)
    if isempty(kwargs) && sc isa OhMyThreads.Implementation.NotGiven
        # default value: Serial if single-threaded, Dynamic otherwise
        scheduler[] = Threads.nthreads() == 1 ? SerialScheduler() : DynamicScheduler()
    else
        scheduler[] = OhMyThreads.Implementation._scheduler_from_userinput(sc; kwargs...)
    end
    return scheduler[]
end

"""
    const buffering

Whether local updates serve their scratch space from a dedicated allocator.

This is a compile-time preference, best controlled using [`set_buffering!`](@ref).
"""
const buffering = @load_preference("buffering", true)::Bool

"""
    set_buffering!(b::Bool)

Enable or disable dedicated scratch space for local updates.

When enabled - the default - the tensor contractions of a local update serve their intermediates
from an allocator that bypasses Julia's memory manager, which cuts both the allocation count and the
garbage-collection time substantially. Disabling it trades that back for lower memory use, which is
worthwhile when memory rather than time is the binding constraint.

This only affects storage types for which MPSKit has such an allocator, i.e. host memory; see
[`MPSKit.default_allocator`](@ref).

!!! note
    This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml` and is
    read when MPSKit is compiled, so Julia has to be restarted for a change to take effect.
"""
function set_buffering!(b::Bool)
    @set_preferences!("buffering" => b)
    @info "Buffering set to $b; restart Julia for this to take effect."
    return b
end

# Looking up a preference is slow compared to the creation of small environments, so the ones that are
# read at runtime are cached: read on first use, and updated by their setters.
const ENVDIR_PREFERENCE = Ref{Union{Nothing, String}}(nothing)
const ENV_STORAGE_PREFERENCE = Ref{Union{Nothing, String}}(nothing)
function cached_preference(cache::Ref{Union{Nothing, String}}, key::String, default::String)
    value = cache[]
    value === nothing || return value
    value = Preferences.load_preference(@__MODULE__, key, default)::String
    cache[] = value
    return value
end

"""
    envdir() -> String

The directory in which [`MPSKit.DiskStorage`](@ref) creates its memory-mapped scratch files by
default.

This is taken from the environment variable `MPSKIT_ENV_DIR` if it is set, from the `"envdir"`
preference otherwise - see [`set_envdir!`](@ref) - and falls back on `tempdir()`.

!!! warning
    Disk-backed environments only relieve memory if this directory is on an actual disk, preferably
    a node-local one on clusters. In particular, `/tmp` is a memory-backed `tmpfs` on some systems,
    in which case the scratch files take up just as much memory as regular environments would.
"""
function envdir()
    dir = get(ENV, "MPSKIT_ENV_DIR", "")
    isempty(dir) || return dir
    dir = cached_preference(ENVDIR_PREFERENCE, "envdir", "")
    return isempty(dir) ? tempdir() : dir
end

"""
    set_envdir!(dir::AbstractString)

Set the default directory for memory-mapped environment scratch files, see [`envdir`](@ref).
An empty string restores the default, `tempdir()`.

This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml`, and
takes effect immediately. The environment variable `MPSKIT_ENV_DIR` takes precedence over it.
"""
function set_envdir!(dir::AbstractString)
    @set_preferences!("envdir" => String(dir))
    ENVDIR_PREFERENCE[] = String(dir)
    return dir
end

"""
    environment_storage_kind() -> Symbol

The kind of storage that [`environment_storage`](@ref) is requested to produce, `:disk` or
`:memory`.

This is taken from the environment variable `MPSKIT_ENV_STORAGE` if it is set, from the
`"env_storage"` preference otherwise - see [`set_environment_storage!`](@ref) - and is `:disk` if neither
is set. Note that `:disk` only has an effect where memory-mapped storage is supported.
"""
function environment_storage_kind()
    kind = get(ENV, "MPSKIT_ENV_STORAGE", "")
    isempty(kind) && (kind = cached_preference(ENV_STORAGE_PREFERENCE, "env_storage", "disk"))
    kind = lowercase(strip(kind))
    kind in ("disk", "memory") ||
        throw(ArgumentError("invalid environment storage `$kind`, expected `disk` or `memory`"))
    return Symbol(kind)
end

"""
    const environment_threshold

The number of bytes of tensors, below which the default disk storage of [`environment_storage`](@ref)
keeps the environments on the heap instead of creating a scratch file for them.
"""
const environment_threshold = 1 << 20

"""
    environment_storage() -> EnvironmentStorage

The storage in which [`environments`](@ref) are constructed unless the keyword `storage` says
otherwise: a fresh [`DiskStorage`](@ref MPSKit.DiskStorage), or [`MemoryStorage`](@ref MPSKit.MemoryStorage)
where disk storage is not supported (Julia before 1.11, or no Unix system) or switched off.

The default is disk storage, and can be switched off with the environment variable
`MPSKIT_ENV_STORAGE=memory`, or persistently with [`set_environment_storage!`](@ref)`(:memory)`.
Every call returns a new object, such that environments never share a storage. The scratch file of
an environments object is created lazily, and only for environments of more than
[`environment_threshold`](@ref) bytes; if it cannot be created, for instance because [`envdir`](@ref)
is missing or not writable, a single warning is logged and the environments stay in memory.

Environments that algorithms construct for their own temporary use (expectation values,
excitation environments, ...) are always held in memory, and are not affected by this setting.
For tensors that disk storage cannot hold, such as those on a GPU, environments are held in memory as well.

!!! note
    Disk storage lets the operating system page environments out under memory pressure, but costs some
    time, and gives no memory benefit if [`envdir`](@ref) is on a `tmpfs`. See
    [`MPSKit.DiskStorage`](@ref) for details.
"""
function environment_storage()
    return environment_storage_kind() === :disk && MPSKit.REFCOUNTED_MMAP ?
        MPSKit.DiskStorage(; threshold = environment_threshold, fallback = true) :
        MPSKit.MemoryStorage()
end

"""
    set_environment_storage!(kind::Union{Symbol, AbstractString})

Set the default storage of environments, see [`environment_storage`](@ref), to `:disk` or `:memory`.
`set_environment_storage!(:memory)` restores the behavior from before disk storage became the default.

This setting is stored in a `LocalPreferences.toml` file next to the active `Project.toml`, and
takes effect immediately. The environment variable `MPSKIT_ENV_STORAGE` takes precedence over it.
"""
function set_environment_storage!(kind::Union{Symbol, AbstractString})
    kind = lowercase(String(kind))
    kind in ("disk", "memory") ||
        throw(ArgumentError("invalid environment storage `$kind`, expected `disk` or `memory`"))
    @set_preferences!("env_storage" => kind)
    ENV_STORAGE_PREFERENCE[] = kind
    return Symbol(kind)
end

end
