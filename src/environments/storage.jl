# Storage of environment tensors
# ------------------------------
# Environments hold on to large tensors for a long time, which puts a lot of pressure on the
# garbage collector at large bond dimensions. As an alternative to the regular heap, the tensors
# can be carved out of a single memory-mapped scratch file per environments object, which the
# operating system pages in and out as needed, and which the garbage collector does not see.

# Memory-mapped storage
# ---------------------
# Whether memory-mapped storage is available. Mappings are reference counted, which requires
# wrapping foreign memory in a `Memory` that can carry a finalizer, and a direct interface to `mmap`.
# There is deliberately no fallback without reference counting, as arrays carved out of a mapping
# could then outlive it.
const REFCOUNTED_MMAP = isdefined(Core, :Memory) && Sys.isunix()

# Reference counted mapping, unmapped once the last `Memory` that wraps it is finalized. This
# cannot be achieved by having the wrappers keep an `Mmap.mmap` array alive: an object that is
# only reachable through finalizers is finalized in the same collection, which would unmap it.
# The handle itself therefore has no finalizer, and only serves as a shared counter.
mutable struct MmapHandle
    const ptr::Ptr{Cvoid}
    const len::Int
    @atomic refs::Int
end

# the number of mappings that are alive, for diagnostics and tests
const LIVE_MAPPINGS = Threads.Atomic{Int}(0)
live_mappings() = LIVE_MAPPINGS[]

struct ReleaseMmap
    handle::MmapHandle
end
function (r::ReleaseMmap)(_)
    h = r.handle
    if (@atomic h.refs -= 1) == 0
        ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), h.ptr, h.len)
        Threads.atomic_sub!(LIVE_MAPPINGS, 1)
    end
    return nothing
end

"""
    MmapStorage(undef, n::Integer; dir = Defaults.envdir())

Byte vector of length `n` that is backed by a memory-mapped scratch file in `dir`, rather than by
Julia's heap. This serves as the storage type of a `TensorOperations.BufferAllocator`, such that
the arrays it hands out live in the scratch file. `similar` creates a new mapping in the same
directory, which is how the buffer grows.

The file is removed immediately after mapping it: the mapping remains valid, and the disk space is
reclaimed once the mapping is released. Mappings are reference counted: a mapping is only released
once neither the `MmapStorage` nor any of the arrays carved out of it are alive, such that these
arrays can safely outlive the storage.

!!! note
    This requires Julia 1.11 or later on a Unix system, and throws an `ArgumentError` elsewhere.

See also [`Defaults.envdir`](@ref MPSKit.Defaults.envdir).
"""
struct MmapStorage <: DenseVector{UInt8}
    data::Vector{UInt8}
    dir::String
    handle::Union{Nothing, MmapHandle} # `nothing` for empty storage, which has no mapping
end

function MmapStorage(::UndefInitializer, n::Integer; dir::AbstractString = Defaults.envdir())
    REFCOUNTED_MMAP || throw(
        ArgumentError("memory-mapped storage requires Julia 1.11 or later on a Unix system")
    )
    n ≥ 0 || throw(ArgumentError("invalid length $n"))
    iszero(n) && return MmapStorage(UInt8[], String(dir), nothing)
    @static if REFCOUNTED_MMAP
        isdir(dir) || mkpath(dir)
        path, io = mktemp(dir; cleanup = false) # removed right below
        ptr = try
            truncate(io, n)
            p = ccall(
                :jl_mmap, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Cint, Cint, RawFD, Int64),
                C_NULL, n, Mmap.PROT_READ | Mmap.PROT_WRITE, Mmap.MAP_SHARED, _rawfd(fd(io)), 0
            )
            systemerror("memory mapping failed", reinterpret(Int, p) == -1)
            p
        finally
            close(io)
            rm(path; force = true)
        end
        handle = MmapHandle(ptr, Int(n), 0)
        Threads.atomic_add!(LIVE_MAPPINGS, 1)
        data = Base.wrap(Array, wrap_mapping(handle, Ptr{UInt8}(ptr), n), (Int(n),))
        return MmapStorage(data, String(dir), handle)
    end
end
MmapStorage(::UndefInitializer, dims::Tuple{Integer}; kwargs...) =
    MmapStorage(undef, only(dims); kwargs...)

# `fd(::IOStream)` does not return a `RawFD` on all versions of Julia
_rawfd(fd::RawFD) = fd
_rawfd(fd::Integer) = RawFD(fd)

Base.size(s::MmapStorage) = size(s.data)
Base.length(s::MmapStorage) = length(s.data)
Base.IndexStyle(::Type{MmapStorage}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(s::MmapStorage, i::Int) = s.data[i]
Base.@propagate_inbounds Base.setindex!(s::MmapStorage, v, i::Int) = (s.data[i] = v; s)
Base.pointer(s::MmapStorage) = pointer(s.data)
Base.pointer(s::MmapStorage, i::Integer) = pointer(s.data, i)
Base.unsafe_convert(::Type{Ptr{UInt8}}, s::MmapStorage) = pointer(s)
Base.elsize(::Type{MmapStorage}) = 1
Base.strides(::MmapStorage) = (1,)
Base.similar(s::MmapStorage, ::Type{UInt8}, dims::Tuple{Int}) =
    MmapStorage(undef, only(dims); dir = s.dir)

# the default would copy the data to the heap, but share the handle of the original mapping
function Base.deepcopy_internal(s::MmapStorage, dict::IdDict)
    return get!(() -> copyto!(similar(s, length(s)), s), dict, s)::MmapStorage
end

# Arrays served from a memory-mapped buffer are regular `Array`s, each one backed by its own
# `Memory{T}`, which holds a reference to the mapping. Note that arrays have to start at the
# beginning of their `Memory`, rather than at an offset into a shared one, as code that works with
# the parent memory of an array, such as TensorKit's index manipulations, does not always account
# for such an offset.
@static if REFCOUNTED_MMAP
    # wrap `n` elements of the mapping starting at `ptr` in a `Memory` that keeps the mapping alive
    function wrap_mapping(h::MmapHandle, ptr::Ptr{T}, n::Integer) where {T}
        mem = unsafe_wrap(Memory{T}, ptr, n)
        @atomic h.refs += 1
        return finalizer(ReleaseMmap(h), mem)
    end

    function TensorOperations.unsafe_buffer_wrap(
            ::Type{A}, buffer::BufferAllocator{MmapStorage}, start, structure
        ) where {A <: Array}
        T = eltype(A)
        isbitstype(T) ||
            throw(ArgumentError("memory-mapped storage requires a bits type, got $T"))
        storage = buffer.buffer
        # the storage has to stay alive until the new array holds its own reference
        GC.@preserve storage begin
            handle = storage.handle
            # fails for instance after deserialization, which does not restore mappings
            handle !== nothing && handle.ptr == Ptr{Cvoid}(pointer(storage)) ||
                throw(ArgumentError("memory-mapped storage is not backed by a live mapping"))
            ptr = Ptr{T}(pointer(storage) + start)
            return Base.wrap(Array, wrap_mapping(handle, ptr, prod(structure)), structure)
        end
    end
end

# Environment storage
# -------------------
"""
    abstract type EnvironmentStorage end

Supertype of the strategies for storing the tensors of an environments object.

See also [`MemoryStorage`](@ref) and [`DiskStorage`](@ref).
"""
abstract type EnvironmentStorage end

"""
    MemoryStorage()

Store environment tensors on the regular, garbage-collected heap.

This is not the default of [`environments`](@ref), which constructs [`DiskStorage`](@ref) where it
is supported, see [`Defaults.environment_storage`](@ref MPSKit.Defaults.environment_storage). Pass
`storage = MemoryStorage()` to keep the environments on the heap, or switch the default off with
`MPSKit.Defaults.set_environment_storage!(:memory)`. Environments that algorithms construct for their
own temporary use are always in `MemoryStorage`.

See also [`DiskStorage`](@ref).
"""
struct MemoryStorage <: EnvironmentStorage end

"""
    DiskStorage(; dir = Defaults.envdir(), sizehint = 0, threshold = 0, fallback = false)

Store environment tensors in a memory-mapped scratch file in `dir`, which keeps them out of the
garbage-collected heap, and lets the operating system page them out under memory pressure. This is
worthwhile when the environments dominate the memory footprint, and the time spent in garbage
collection becomes significant, i.e. at large bond dimensions.

This is the default storage of [`environments`](@ref) where it is supported, i.e. on Julia 1.11 or
later on a Unix system, see [`Defaults.environment_storage`](@ref MPSKit.Defaults.environment_storage); elsewhere
the default silently is [`MemoryStorage`](@ref), while an explicit `DiskStorage()` throws. The default can be
switched off with `MPSKit.Defaults.set_environment_storage!(:memory)` or the environment variable
`MPSKIT_ENV_STORAGE=memory`. Each environments object owns its own scratch file, which is only
created once its tensors are first compacted, so that small problems do not pay for one.

Disk storage is useful when the environments are used one site at a time: finite sweeps and
sequential [`VUMPS`](@ref) (`sequential = true`). It is not useful when the environments of all
sites are used at once, as in the default `VUMPS` and in `GradientGrassmann` with a concurrent
scheduler: there it only adds overhead, so those algorithms by default copy environments from
`DiskStorage` into `MemoryStorage` (see their keyword `disk_environments`).

Finite environments in `DiskStorage` do not cache the prepared halves of the effective
Hamiltonians, which would live on the heap and can be several times larger than the environments.
The halves are instead recomputed at every local update, which trades time for memory: measured
on finite `DMRG` and `DMRG2` this costs about 9-10% of the run time, and more allocations.

The scratch file is only created when the tensors are first compacted (see
[`compact!`](@ref MPSKit.compact!)), and not at all as long as all tensors of the environments together
take up at most `threshold` bytes: they then stay on the heap, such that small problems do not pay for
a file. Above the threshold, the behavior is the same as without one. With `fallback = true`, a scratch
file that cannot be created, for instance because `dir` is missing or not writable, causes a single
warning and the tensors to stay on the heap, rather than an error. The default storage of
[`environments`](@ref) uses both, see [`Defaults.environment_storage`](@ref MPSKit.Defaults.environment_storage).

All tensors are carved out of memory-mapped buffers, the first of which has `sizehint` bytes. A
buffer never grows in place: when a tensor does not fit, a new, larger buffer is mapped, and new
tensors are carved out of that one. Tensors that were allocated earlier keep their buffer alive, so
they stay valid and never move, and, once a file exists, tensors therefore do not end up on the heap. As the files are
sparse, only the part of a buffer that is written to takes up memory or disk space, so the
`sizehint` does not need to be accurate. A [`compact!`](@ref MPSKit.compact!) moves all live
tensors into a single new buffer that is just large enough to hold them, and releases the others.

!!! note
    This requires Julia 1.11 or later on a Unix system, and throws an `ArgumentError` elsewhere.

!!! warning
    `dir` should be on an actual, preferably node-local, disk. A `tmpfs` file system, which is what
    `/tmp` is on some systems, is backed by memory itself, and does therefore not relieve it.

!!! warning
    The scratch files are sparse, so disk space is only claimed when data is written. If the file
    system runs full at that point, the process is killed by a `SIGBUS`.

!!! warning
    Allocations and compactions are serialized by a lock, but tensors must not be in use while
    they are being compacted.
"""
mutable struct DiskStorage <: EnvironmentStorage
    buffer::BufferAllocator{MmapStorage}
    const dir::String
    # previous-generation buffer, kept alive for one more compaction cycle
    retired::Union{Nothing, BufferAllocator{MmapStorage}}
    # estimate of the number of bytes in use: exact after a compaction, upper bound afterwards
    live_bytes::Int
    # the buffers that were filled up and replaced by a larger one since the last compaction
    earlier::Vector{BufferAllocator{MmapStorage}}
    const lock::ReentrantLock
    const threshold::Int # below this many bytes of live tensors, no file is created
    const fallback::Bool # warn and stay on the heap if the file cannot be created
    failed::Bool # a file could not be created, and `fallback` is set
end

function DiskStorage(;
        dir::AbstractString = Defaults.envdir(), sizehint::Integer = 0,
        threshold::Integer = 0, fallback::Bool = false
    )
    buffer = try
        mmap_allocator(String(dir), sizehint)
    catch err
        (fallback && err isa Union{SystemError, Base.IOError}) || rethrow()
        warn_scratch_failure(dir, err)
        BufferAllocator{MmapStorage}()
    end
    return DiskStorage(
        buffer, String(dir), nothing, 0, BufferAllocator{MmapStorage}[], ReentrantLock(),
        threshold, fallback, false
    )
end

function warn_scratch_failure(dir, err)
    @warn "could not create a scratch file in $(repr(dir)) for the environments (`MPSKIT_ENV_DIR`), keeping them in memory" exception = err maxlog = 1
    return nothing
end

function mmap_allocator(dir::String, sizehint::Integer)
    buffer = BufferAllocator{MmapStorage}() # empty, does not create a mapping
    # replace the storage even if empty, such that it grows within `dir`
    buffer.buffer = MmapStorage(undef, iszero(sizehint) ? 0 : TensorOperations._buffersz(sizehint); dir)
    return buffer
end

Base.lock(f::Function, storage::DiskStorage) = lock(f, storage.lock)

function Base.show(io::IO, storage::DiskStorage)
    return print(
        io, "DiskStorage(", repr(storage.dir), "; ", Base.format_bytes(storage.live_bytes),
        " of ", Base.format_bytes(length(storage.buffer)), " in use)"
    )
end

"""
    isoverflowed(storage::EnvironmentStorage) -> Bool

Whether `storage` had to start a new buffer since its last compaction, such that its tensors are
spread over multiple buffers.
"""
isoverflowed(::EnvironmentStorage) = false
isoverflowed(storage::DiskStorage) = !isempty(storage.earlier)

# a copy starts out empty: copies of tensors live on the heap until the next compaction of the copy
function Base.deepcopy_internal(storage::DiskStorage, dict::IdDict)
    return get!(() -> DiskStorage(; storage.dir, storage.threshold, storage.fallback), dict, storage)::DiskStorage
end

# the same holds after serialization, which could not restore the mappings of the buffers, and
# would only write out their contents
function Serialization.serialize(s::AbstractSerializer, storage::DiskStorage)
    Serialization.serialize_cycle_header(s, storage) && return nothing
    Serialization.serialize(s, (storage.dir, storage.threshold, storage.fallback))
    return nothing
end
function Serialization.deserialize(s::AbstractSerializer, ::Type{DiskStorage})
    dir, threshold, fallback = Serialization.deserialize(s)
    storage = DiskStorage(; dir, threshold, fallback)
    Serialization.deserialize_cycle(s, storage)
    return storage
end

# Allocation
# ----------
# tensors that can be carved out of a memory-mapped buffer
const HostTensorMap{T} = TensorMap{T, <:Any, <:Any, <:Any, Vector{T}}

function check_diskstorage(::Type{TT}) where {TT}
    A = TensorKit.storagetype(TT)
    A <: Vector ||
        throw(ArgumentError("DiskStorage only supports tensors with `Vector` storage, got storage type $A"))
    isbitstype(scalartype(TT)) ||
        throw(ArgumentError("DiskStorage only supports tensors with bits scalar types, got $(scalartype(TT))"))
    return nothing
end

"""
    allocate_tensor(storage::EnvironmentStorage, TT::Type, V) -> t

Allocate an uninitialized tensor that is compatible with type `TT`, on the space `V`, in `storage`.

For [`MemoryStorage`](@ref) this is just `TT(undef, V)`. For [`DiskStorage`](@ref), the data is
carved out of the memory-mapped buffer, but the result is still a regular `TensorMap` with
`Vector` storage, or a `BlockTensorMap` thereof, such that it can be used like any other tensor.
When the buffer is full, a new, larger buffer is mapped, such that the tensor never lives on the
heap. Tensors from earlier buffers stay valid, see [`DiskStorage`](@ref).
"""
allocate_tensor(::MemoryStorage, ::Type{TT}, V) where {TT} = TT(undef, V)

function allocate_tensor(storage::DiskStorage, ::Type{TT}, V) where {TT}
    check_diskstorage(TT)
    return lock(storage) do
        # the first allocation would create the buffer: not for small problems, nor after a failure
        if length(storage.buffer) == 0 && (storage.failed || storage.threshold > 0)
            return TT(undef, V)
        end
        t = try
            reserve!(storage, scalartype(TT), TensorKit.dim(V), _nblocks(V))
            TensorOperations.tensoralloc(TT, V, Val(true), storage.buffer)
        catch err
            (storage.fallback && err isa Union{SystemError, Base.IOError}) || rethrow()
            warn_scratch_failure(storage.dir, err)
            storage.failed = true
            return TT(undef, V)
        end
        storage.live_bytes += data_bytes(t)
        return t
    end
end
# Make sure that the current buffer of `storage` has room for `n` elements of type `T`, by starting
# a new buffer if it does not. The old buffer stays alive through the tensors that were carved out
# of it. The new buffer at least doubles in size, as only the pages that are written to count.
function reserve!(storage::DiskStorage, ::Type{T}, n::Integer, nblocks::Integer = 1) where {T}
    buffer = storage.buffer
    alignment = TensorOperations._buffer_alignment(T, buffer)
    # every block of a block tensor is allocated, and padded, separately
    padding = nblocks * alignment
    needed = TensorOperations._alignup(Int(buffer.offset), alignment) + n * sizeof(T) + padding
    needed ≤ length(buffer) && return nothing
    size = max(n * sizeof(T) + padding, 2 * length(buffer), 1 << 20)
    storage.buffer = mmap_allocator(storage.dir, size)
    push!(storage.earlier, buffer)
    return nothing
end
# the number of blocks that `tensoralloc` allocates separately for a tensor on `V`
_nblocks(V) = 1
_nblocks(V::TensorMapSumSpace) = length(BlockTensorKit.eachspace(V))
# sparse block tensors start out without blocks, and therefore without data to carve out
function allocate_tensor(
        storage::DiskStorage, ::Type{TT}, V
    ) where {TT <: SparseBlockTensorMap}
    check_diskstorage(eltype(TT))
    return TT(undef_blocks, V)
end

"""
    materialize(storage::EnvironmentStorage, t::AbstractTensorMap) -> t′

Copy `t` into `storage`, i.e. allocate a tensor of the same type and space with
[`allocate_tensor`](@ref) and copy the data over.
"""
materialize(storage::EnvironmentStorage, t::AbstractTensorMap) =
    copy!(allocate_tensor(storage, typeof(t), space(t)), t)
function materialize(storage::DiskStorage, t::SparseBlockTensorMap)
    t′ = allocate_tensor(storage, typeof(t), space(t))
    for (I, b) in nonzero_pairs(t)
        t′[I] = materialize(storage, b)
    end
    return t′
end

# Compaction
# ----------
# number of bytes taken up by the data of a tensor
data_bytes(t::TensorMap) = sizeof(t.data)
data_bytes(t::AbstractBlockTensorMap) = sum(data_bytes, nonzero_values(t); init = 0)
data_bytes(t) = 0

# whether the data of `t` lies entirely within the memory of `buffer`
function inbuffer(t::TensorMap, buffer::BufferAllocator)
    nbytes = sizeof(t.data)
    iszero(nbytes) && return true # nothing to move
    lo = UInt(pointer(buffer.buffer))
    p = UInt(pointer(t.data))
    return lo ≤ p && p + nbytes ≤ lo + length(buffer)
end

# The blocks that compaction is concerned with: dense data of bits type in a `Vector`.
iscompactable(b) = false
iscompactable(b::HostTensorMap) = isbitstype(scalartype(b))

# Visit every block of the live tensors in `slots`, once per distinct data vector.
function foreach_block(f, slots)
    seen = IdDict{Any, Nothing}()
    for (container, key) in slots
        t = container[key]
        t isa Union{TensorMap, AbstractBlockTensorMap} || continue
        for b in (t isa TensorMap ? (t,) : nonzero_values(t))
            iscompactable(b) || continue
            haskey(seen, b.data) && continue
            seen[b.data] = nothing
            f(b)
        end
    end
    return nothing
end

"""
    tensor_slots(containers...)

Collect the slots of all entries of the given containers, in the format that
[`compact!`](@ref MPSKit.compact!) expects, i.e. as `(container, key)` pairs.
"""
tensor_slots(containers...) =
    [(c, k) for c in containers for k in eachindex(c)]

"""
    compact!(storage::EnvironmentStorage, slots; force = false) -> Bool

Compact the buffer of `storage`, given the live tensors in `slots`, an iterable of
`(container, key)` pairs such that `container[key]` is a live tensor. Entries that are not tensors
are ignored, and tensors that occur more than once, or that share their data, are only stored once.

For [`DiskStorage`](@ref), only `TensorMap`s with `Vector` storage and a bits scalar type are
moved, either on their own or as blocks of a block tensor. Other entries, such as adjoint tensors,
are left where they are. A compaction is triggered when the buffer was outgrown, i.e. tensors are
spread over several buffers, when live tensors are found outside of the buffer, e.g. because they
were not allocated from `storage`, or when more than half of the part of the buffer that has been
handed out is no longer in use. In that case, a new buffer is created that is just large enough to
hold all live tensors, which are then copied over and rebound: `TensorMap`s through
`container[key] = t′`, the blocks of block tensors in place. The current buffer is retired, i.e.
kept alive until the next compaction, while the one retired before is released, as are the
buffers that were filled up since the last compaction (see [`DiskStorage`](@ref)). Set `force = true`
to compact unconditionally.

Returns whether a compaction took place. For [`MemoryStorage`](@ref) this is a no-op.

!!! note
    Tensors that were obtained from `storage` but are not included in `slots` are not moved to
    the new buffer. They remain valid, but keep their old buffer, and thus its disk space, alive
    for as long as they are referenced.
"""
compact!(::MemoryStorage, slots; kwargs...) = false

function compact!(storage::DiskStorage, slots; force::Bool = false)
    return lock(storage) do
        buffer = storage.buffer
        slots = collect(slots) # traversed twice

        # the live tensors, and how much of the buffer they take up
        live = 0
        inside = 0
        occupied = 0
        outside = 0
        foreach_block(slots) do b
            nbytes = data_bytes(b)
            alignment = TensorOperations._buffer_alignment(scalartype(b), buffer)
            live += nbytes + alignment - 1 # worst-case padding
            if inbuffer(b, buffer)
                inside += nbytes
                # including padding, which does not count as dead space
                occupied += TensorOperations._alignup(nbytes, alignment)
            else
                outside += 1
            end
        end

        # small problems stay on the heap, and so do all problems after a failure to create a file
        if length(buffer) == 0 && (storage.failed || (!force && live ≤ storage.threshold))
            storage.live_bytes = live
            return false
        end

        used = min(Int(buffer.offset), length(buffer))
        needed = force || isoverflowed(storage) || outside > 0 ||
            2 * (used - occupied) > used
        if !needed
            storage.live_bytes = inside
            return false
        end

        # move all live tensors to a new buffer
        newbuffer = try
            mmap_allocator(storage.dir, live)
        catch err
            (storage.fallback && err isa Union{SystemError, Base.IOError}) || rethrow()
            warn_scratch_failure(storage.dir, err)
            storage.failed = true
            return false
        end
        # data => relocated block, also for the new data, as block tensors may occur repeatedly
        moved = IdDict{Any, Any}()
        nbytes = 0
        function relocate(b)
            b′ = get!(moved, b.data) do
                b′ = TensorOperations.tensoralloc(typeof(b), space(b), Val(true), newbuffer)
                copy!(b′, b)
                moved[b′.data] = b′
                nbytes += data_bytes(b′)
                return b′
            end
            space(b′) == space(b) && return b′
            # tensors that share their data, but not their space
            TT = tensormaptype(spacetype(b), numout(b), numin(b), typeof(b′.data))
            return TT(b′.data, space(b))
        end
        for (container, key) in slots
            t = container[key]
            if t isa TensorMap
                iscompactable(t) && (container[key] = relocate(t))
            elseif t isa AbstractBlockTensorMap
                for (I, b) in nonzero_pairs(t)
                    iscompactable(b) && (t[I] = relocate(b))
                end
            end
        end
        newbuffer.offset ≤ length(newbuffer) ||
            error("compaction did not fit the live tensors into the new buffer")

        storage.retired = buffer
        storage.buffer = newbuffer
        empty!(storage.earlier)
        storage.live_bytes = nbytes
        return true
    end
end

# Default storage
# ---------------
# Whether the tensors of `x` (a state or an operator) can be held by a `DiskStorage`
function supports_diskstorage(x)
    try
        A = TensorKit.storagetype(x)
        return A <: Vector && isbitstype(scalartype(x))
    catch
        return false
    end
end

# The storage that `environments` of `x` use unless told otherwise: `Defaults.environment_storage()`,
# which is a new object on every call, unless the tensors cannot be held in a `DiskStorage`.
default_storage(x) = supports_diskstorage(x) ? Defaults.environment_storage() : MemoryStorage()

# The default environments of an algorithm. Those that use the environments of all sites at once
# on an infinite state would have to pay for the scratch file without benefit, so they are held in memory.
algorithm_environments(ψ, args...; kwargs...) =
    environments(ψ, args...; storage = algorithm_storage(ψ), kwargs...)
algorithm_storage(ψ::AbstractFiniteMPS) = default_storage(ψ)
algorithm_storage(ψ) = MemoryStorage()

# `GradientGrassmann` uses all sites at once on infinite states with a concurrent scheduler
grassmann_storage(ψ) =
    ψ isa AbstractFiniteMPS || Defaults.scheduler[] isa SerialScheduler ?
    default_storage(ψ) : MemoryStorage()

# Use in environments
# -------------------
# `MemoryStorage` keeps the plain behaviour of rebinding the entries of the environments, while
# `DiskStorage` has to write into existing tensors, such that they stay within its buffer.

# The storage of a new environments object, given the `storage` that was requested. A buffer is
# compacted based on the tensors of a single owner, so each environments object gets its own.
owned_storage(storage::MemoryStorage) = storage
owned_storage(storage::DiskStorage) =
    DiskStorage(;
        storage.dir, sizehint = length(storage.buffer), storage.threshold, storage.fallback
    )

# The storage that was requested for existing environments, with which to build the environments
# that replace or accompany them. Of a collection of environments, which each own their storage,
# the first one outside of the heap is representative.
environment_storage(envs) = MemoryStorage()
function environment_storage(envs::Union{Tuple, AbstractVector})
    for e in envs
        storage = environment_storage(e)
        storage isa MemoryStorage || return storage
    end
    return MemoryStorage()
end

# `t`, moved into `storage`
instorage(::MemoryStorage, t) = t
instorage(storage::DiskStorage, t) = materialize(storage, t)

# an uninitialized tensor like `t`, in `storage`
similar_instorage(::MemoryStorage, t) = similar(t)
similar_instorage(storage::DiskStorage, t) = allocate_tensor(storage, typeof(t), space(t))

# Set `slots[i]` to `x`. For `DiskStorage` the data is copied into the tensor that is already
# there, such that anyone who holds on to that tensor sees it change.
setslot!(::MemoryStorage, slots, i, x) = (slots[i] = x)
function setslot!(storage::DiskStorage, slots, i, x)
    x′ = convert(eltype(slots), x)
    y = slots[i]
    y === x′ && return y
    if space(y) == space(x′)
        copy!(y, x′)
    else
        slots[i] = materialize(storage, x′)
    end
    return slots[i]
end

# whether `T(x)` can be computed directly into `y`, which has to be a different tensor than `x`
_isinplace_destination(y, T, x) = false
function _isinplace_destination(y, T::SingleTransferMatrix, x)
    y !== x && _transfer_space(T, space(x)) == space(y) || return false
    Ty = _transfer_scalartype(x, T.middle, T.above, T.below)
    return promote_type(scalartype(y), Ty) === scalartype(y)
end

# `y = T(x)`, writing into `y` without an intermediate result where `T` supports this
function transfer_into!(y, T, x)
    _isinplace_destination(y, T, x) ? _apply_inplace!(y, T, x) : copy!(y, T(x))
    return y
end

# `slots[i] = T(x)`. `MemoryStorage` rebinds the entry, such that anyone who holds on to the old
# tensor keeps it unchanged, while `DiskStorage` writes into the existing tensor.
update_slot!(storage::MemoryStorage, slots, i, T, x) = (slots[i] = T(x))
function update_slot!(storage::DiskStorage, slots, i, T, x)
    y = slots[i]
    _isinplace_destination(y, T, x) && return transfer_into!(y, T, x)
    return setslot!(storage, slots, i, T(x))
end

"""
    memory_environments(envs)

Environments equivalent to `envs`, of which all tensors live on the regular heap, i.e. in
[`MemoryStorage`](@ref). Environments that are already in memory are returned as they are, without
copying, so the result may be `envs` itself. Otherwise, the tensors are copied once into a new
object, which owns a fresh `MemoryStorage` and fresh scratch space, and `envs` is left untouched.
Collections of environments (`MultilineEnvironments`, `MultipleEnvironments`, `LazyLincoCache`)
are converted element by element.

Algorithms that use all sites at the same time use this to disregard [`DiskStorage`](@ref), see
the keyword `disk_environments` of [`VUMPS`](@ref) and [`GradientGrassmann`](@ref).
"""
memory_environments(envs) = envs

# `memory_environments` of every element, preserving identity if nothing had to be converted
function memory_environments_map(elements)
    new = map(memory_environments, elements)
    return all(splat(===), zip(new, elements)) ? nothing : new
end

# Move the environments out of `DiskStorage` for an algorithm that uses all sites at once, unless
# the user opted in to keeping them there. Announces the conversion at the initialization level.
function in_memory_environments(envs, disk_environments::Bool, algorithm::AbstractString, reason)
    disk_environments && return envs
    envs′ = memory_environments(envs)
    if envs′ !== envs
        @info "$algorithm: $reason, so the environments are moved from `DiskStorage` to `MemoryStorage`. Pass `disk_environments = true` to keep them on disk." _group = :mpskit_initialization
    end
    return envs′
end

# Scratch allocators that an environments object keeps between its recalculations, one for each
# of the two halves. They are created on first use, from the state they will serve.
mutable struct EnvironmentScratch
    halves::Any
end
EnvironmentScratch() = EnvironmentScratch(nothing)
Base.deepcopy_internal(s::EnvironmentScratch, dict::IdDict) =
    get!(() -> EnvironmentScratch(), dict, s)::EnvironmentScratch
# scratch space is not part of the data: it is not serialized, and recreated on first use
Serialization.serialize(s::AbstractSerializer, ::EnvironmentScratch) =
    Serialization.serialize_type(s, EnvironmentScratch)
Serialization.deserialize(::AbstractSerializer, ::Type{EnvironmentScratch}) = EnvironmentScratch()

function half_allocators!(s::EnvironmentScratch, state)
    if isnothing(s.halves)
        s.halves = (
            default_allocator(state, SerialScheduler()), default_allocator(state, SerialScheduler()),
        )
    end
    return s.halves
end
