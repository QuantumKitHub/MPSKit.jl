println("
---------------------------
|  Environment storage    |
---------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: MmapStorage, EnvironmentStorage, MemoryStorage, DiskStorage, allocate_tensor,
    materialize, compact!, tensor_slots, isoverflowed, inbuffer
using MPSKit: TensorOperations as TO, BufferAllocator
using TensorKit
using BlockTensorKit
using BlockTensorKit: nonzero_values

# stand-in for a storage type in device memory
struct FakeDeviceVector{T} <: DenseVector{T} end

# whether the array `a` lies within the memory of `s`
function inmapping(a::Array, s::MmapStorage)
    lo = UInt(pointer(s))
    p = UInt(pointer(a))
    return lo ≤ p && p + sizeof(a) ≤ lo + length(s)
end
blocks(t::TensorMap) = (t,)
blocks(t::AbstractBlockTensorMap) = collect(nonzero_values(t))
all_inbuffer(t, storage::DiskStorage) = all(b -> inbuffer(b, storage.buffer), blocks(t))

# a tensor whose storage has moved on twice, and which was left behind
@noinline function tensor_outliving_storage(dir, TT, space, nbytes)
    s = DiskStorage(; dir, sizehint = nbytes + 64)
    t = randn!(allocate_tensor(s, TT, space))
    handle = s.buffer.buffer.handle
    other = [randn!(allocate_tensor(s, TT, space))]
    for _ in 1:3
        compact!(s, tensor_slots(other); force = true)
    end
    @assert !inbuffer(t, s.buffer) && s.retired.buffer.handle !== handle
    return t, handle
end
# in a function of its own, such that the tensor is not kept alive by the caller
@noinline function use_tensor_outliving_storage(dir, TT, space, nbytes)
    t, handle = tensor_outliving_storage(dir, TT, space, nbytes)
    ref = copy(t)
    for _ in 1:3
        GC.gc(true)
    end
    alive = (@atomic handle.refs) ≥ 1
    valid = t == ref && permute(t, ((2, 1), (3,))) ≈ permute(ref, ((2, 1), (3,)))
    return handle, alive, valid
end

const V_U1 = U1Space(0 => 3, 1 => 2, -1 => 2)
const V_F = Vect[FermionParity ⊠ U1Irrep ⊠ SU2Irrep](
    (0, 0, 0) => 2, (1, 1, 1 // 2) => 1, (1, -1, 1 // 2) => 1, (0, 2, 0) => 1
)

if !MPSKit.REFCOUNTED_MMAP
    @testset "unsupported platform" begin
        @test_throws ArgumentError DiskStorage()
        @test allocate_tensor(MemoryStorage(), tensormaptype(ComplexSpace, 1, 1, Float64), ℂ^2 ← ℂ^2) isa TensorMap
    end
else

    @testset "MmapStorage" begin
        dir = mktempdir()
        s = MmapStorage(undef, 1000; dir)
        @test s isa DenseVector{UInt8}
        @test length(s) == 1000 && size(s) == (1000,)
        @test s.dir == dir
        @test isempty(readdir(dir)) # unlinked right away
        s[1] = 0x05
        s[end] = 0x07
        @test s[1] == 0x05 && s[1000] == 0x07
        fill!(s, 0x01)
        @test all(==(0x01), s)
        @test sum(s) == 1000
        @test pointer(s) == pointer(s.data)
        @test Base.unsafe_convert(Ptr{UInt8}, s) == pointer(s)
        @test unsafe_load(pointer(s), 2) == 0x01
        @test Base.elsize(s) == 1
        @test strides(s) == (1,)

        s2 = similar(s, 4096)
        @test s2 isa MmapStorage && length(s2) == 4096 && s2.dir == dir
        @test pointer(s2) != pointer(s)
        @test copy(s) isa MmapStorage && copy(s) == s

        s0 = MmapStorage(undef, 0; dir)
        @test isempty(s0)
        @test similar(s0, 16) isa MmapStorage

        # the default directory comes from the environment
        withenv("MPSKIT_ENV_DIR" => dir) do
            @test MPSKit.Defaults.envdir() == dir
            @test MmapStorage(undef, 16).dir == dir
            @test DiskStorage().dir == dir
        end
        @test MPSKit.Defaults.envdir() isa String
    end

    @testset "BufferAllocator{MmapStorage}" begin
        dir = mktempdir()
        buffer = BufferAllocator{MmapStorage}()
        buffer.buffer = MmapStorage(undef, 1024; dir)

        # buffer-backed temporaries are regular arrays
        @test @constinferred(TO.buffer_arraytype(Vector{Float64}, buffer)) === Vector{Float64}
        @test TO.buffer_arraytype(Matrix{ComplexF64}, buffer) === Matrix{ComplexF64}

        a = TO.tensoralloc(Vector{Float64}, 10, Val(true), buffer)
        @test a isa Vector{Float64} && length(a) == 10
        @test inmapping(a, buffer.buffer)
        b = TO.tensoralloc(Matrix{ComplexF64}, (3, 4), Val(true), buffer)
        @test b isa Matrix{ComplexF64} && size(b) == (3, 4)
        @test inmapping(b, buffer.buffer)
        a .= 1:10
        b .= 2
        @test a == 1:10 && all(==(2), b)

        # non-temporaries never come from the buffer
        c = TO.tensoralloc(Vector{Float64}, 10, Val(false), buffer)
        @test !inmapping(c, buffer.buffer)

        # overflow falls back on the heap, but is recorded
        d = TO.tensoralloc(Vector{Float64}, 1000, Val(true), buffer)
        @test d isa Vector{Float64} && length(d) == 1000
        @test !inmapping(d, buffer.buffer)
        @test buffer.max_offset > length(buffer)
        required = buffer.max_offset

        # an empty buffer grows to the recorded size, in the same directory
        old = buffer.buffer
        empty!(buffer)
        e = TO.tensoralloc(Vector{Float64}, 10, Val(true), buffer)
        @test length(buffer) ≥ required
        @test buffer.buffer !== old
        @test buffer.buffer isa MmapStorage && buffer.buffer.dir == dir
        @test inmapping(e, buffer.buffer)
    end

    @testset "allocate_tensor ($(sectortype(V)))" for V in (V_U1, V_F)
        W = SumSpace(V, oneunit(V))
        TT = tensormaptype(spacetype(V), 2, 1, ComplexF64)
        BT = blocktensormaptype(spacetype(V), 2, 1, ComplexF64)
        dir = mktempdir()
        disk = DiskStorage(; dir, sizehint = 1 << 20)
        mem = MemoryStorage()
        @test disk isa EnvironmentStorage && mem isa EnvironmentStorage

        for (T, sp) in ((TT, V ⊗ V ← V), (BT, W ⊗ W ← W))
            t_mem = allocate_tensor(mem, T, sp)
            t_disk = allocate_tensor(disk, T, sp)
            @test typeof(t_mem) == typeof(T(undef, sp))
            @test typeof(t_disk) == typeof(t_mem)
            @test space(t_disk) == sp
            @test all_inbuffer(t_disk, disk)
            @test all(b -> b.data isa Vector{ComplexF64}, blocks(t_disk))
            # TensorKit assumes that data vectors start at the beginning of their memory
            @static if isdefined(Core, :Memory)
                @test all(b -> Base.memoryrefoffset(b.data.ref) == 1, blocks(t_disk))
            end
            @test !isoverflowed(disk)

            # contractions work, and agree between storages
            x = randn!(t_disk)
            y = copy!(t_mem, x)
            @test x == y
            M = randn(ComplexF64, domain(sp)[1] ← domain(sp)[1])
            N = randn(ComplexF64, codomain(sp)[1] ← codomain(sp)[1])
            @plansor z_disk[-1 -2; -3] := N[-1; 1] * x[1 -2; 2] * M[2; -3]
            @plansor z_mem[-1 -2; -3] := N[-1; 1] * y[1 -2; 2] * M[2; -3]
            @test z_disk ≈ z_mem
            @test permute(x, ((2, 1), (3,))) ≈ permute(y, ((2, 1), (3,)))

            # also when writing into a tensor on disk
            out = allocate_tensor(disk, T, sp)
            @plansor out[-1 -2; -3] = N[-1; 1] * x[1 -2; 2] * M[2; -3]
            @test out ≈ z_mem
            @test all_inbuffer(out, disk)

            # materialize
            for storage in (mem, disk)
                x′ = materialize(storage, z_mem)
                @test typeof(x′) == typeof(z_mem)
                @test x′ == z_mem
                @test all(b -> b.data !== z_mem.data, blocks(x′))
                storage isa DiskStorage && @test all_inbuffer(x′, storage)
            end
        end
        @test disk.live_bytes > 0

        # sparse block tensors are materialized blockwise
        S = SparseBlockTensorMap(randn(ComplexF64, W ⊗ W ← W))
        for I in collect(eachindex(S))[1:2:end]
            delete!(S.data, I)
        end
        S′ = materialize(disk, S)
        @test S′ isa SparseBlockTensorMap && S′ == S
        @test all_inbuffer(S′, disk)
    end

    @testset "unsupported tensors" begin
        V = ℂ^2
        TT = TensorMap{Float64, ComplexSpace, 1, 1, FakeDeviceVector{Float64}}
        @test_throws ArgumentError allocate_tensor(DiskStorage(; dir = mktempdir()), TT, V ← V)
        TB = tensormaptype(ComplexSpace, 1, 1, BigFloat)
        @test_throws ArgumentError allocate_tensor(DiskStorage(; dir = mktempdir()), TB, V ← V)
        @test allocate_tensor(MemoryStorage(), TB, V ← V) isa TB
    end

    @testset "compact!" begin
        V = U1Space(0 => 4, 1 => 3, -1 => 3)
        TT = tensormaptype(spacetype(V), 2, 1, Float64)
        space = V ⊗ V ← V
        nbytes = dim(space) * sizeof(Float64)
        dir = mktempdir()

        # a buffer that holds about three tensors
        storage = DiskStorage(; dir, sizehint = 3 * nbytes + 64)
        gen1 = storage.buffer
        ts = [randn!(allocate_tensor(storage, TT, space)) for _ in 1:8]
        refs = copy.(ts)
        @test isoverflowed(storage)
        @test any(g -> g === gen1, storage.earlier) # the full buffer was replaced, not left for the heap
        @test count(t -> inbuffer(t, storage.buffer), ts) < length(ts)
        last = storage.buffer # the buffer that is retired by the compaction

        @testset "growth" begin
            @test compact!(storage, tensor_slots(ts))
            @test storage.buffer !== last
            @test storage.retired === last
            @test isempty(storage.earlier)
            @test length(storage.buffer) ≥ 8 * nbytes
            @test !isoverflowed(storage)
            @test all(t -> inbuffer(t, storage.buffer), ts)
            @test ts == refs
            @test storage.live_bytes == 8 * nbytes
            # nothing left to do
            @test !compact!(storage, tensor_slots(ts))
            @test storage.retired === last
        end
        gen2 = storage.buffer

        @testset "dead space" begin
            # dropping a few tensors is not worth a compaction
            alive = ts[1:6]
            @test !compact!(storage, tensor_slots(alive))
            # dropping most of them is
            alive = ts[1:4:end]
            @test compact!(storage, tensor_slots(alive))
            @test storage.buffer !== gen2
            @test storage.retired === gen2 # the previous generation is released
            @test length(storage.buffer) < length(gen2)
            @test all(t -> inbuffer(t, storage.buffer), alive)
            @test alive == refs[1:4:end]
            ts = alive
            refs = refs[1:4:end]
        end

        @testset "foreign tensors and aliasing" begin
            heap = randn(Float64, space)
            container = Any[ts..., heap, ts[1], nothing]
            @test compact!(storage, tensor_slots(container))
            @test inbuffer(container[end - 2], storage.buffer)
            @test container[end - 2] == heap
            @test container[end - 1] === container[1] # aliases stay aliases
            @test container[end] === nothing
            @test storage.live_bytes == (length(ts) + 1) * nbytes
            # `force` compacts regardless
            old = storage.buffer
            @test compact!(storage, tensor_slots(container); force = true)
            @test storage.retired === old
            @test container[1:length(ts)] == refs
        end

        @testset "block tensors" begin
            W = SumSpace(V, oneunit(V))
            BT = blocktensormaptype(spacetype(V), 2, 1, Float64)
            bstorage = DiskStorage(; dir, sizehint = 64)
            bts = [randn!(allocate_tensor(bstorage, BT, W ⊗ W ← W)) for _ in 1:3]
            sparse = materialize(bstorage, SparseBlockTensorMap(bts[1]))
            brefs = copy.(bts)
            objs = copy(bts)
            @test isoverflowed(bstorage)
            envs = Dict(:GL => bts, :sparse => [sparse], :alias => [bts[2]])
            @test compact!(bstorage, tensor_slots(envs[:GL], envs[:sparse], envs[:alias]))
            @test envs[:alias][1] === bts[2]
            @test bstorage.live_bytes == sum(MPSKit.data_bytes, bts) + MPSKit.data_bytes(sparse)
            @test all(i -> bts[i] === objs[i], eachindex(bts)) # blocks are rebound in place
            @test all(t -> all_inbuffer(t, bstorage), bts)
            @test all_inbuffer(sparse, bstorage)
            @test bts == brefs
            @test sparse == brefs[1]
        end

        @testset "MemoryStorage" begin
            @test !compact!(MemoryStorage(), tensor_slots(ts))
            @test !isoverflowed(MemoryStorage())
        end

        @testset "padding is not dead space" begin
            small = tensormaptype(ComplexSpace, 1, 1, Float32)
            s = DiskStorage(; dir, sizehint = 4096)
            xs = [randn!(allocate_tensor(s, small, ℂ^1 ← ℂ^1)) for _ in 1:20]
            @test !compact!(s, tensor_slots(xs))
        end

        @testset "shared data on different spaces" begin
            s = DiskStorage(; dir, sizehint = 4096)
            x = randn!(allocate_tensor(s, tensormaptype(ComplexSpace, 2, 0, Float64), ℂ^2 ⊗ ℂ^3 ← one(ℂ^1)))
            y = TensorMap(x.data, ℂ^6 ← one(ℂ^1))
            @test y.data === x.data
            xs = Any[x, y]
            @test compact!(s, (c for c in tensor_slots(xs)); force = true) # any iterable
            @test TensorKit.space(xs[1]) == TensorKit.space(x) && TensorKit.space(xs[2]) == TensorKit.space(y)
            @test xs[1].data === xs[2].data
            @test xs[1] == x && xs[2] == y
            @test inbuffer(xs[1], s.buffer)
        end

        @testset "deepcopy" begin
            s = DiskStorage(; dir, sizehint = 4 * nbytes)
            xs = [randn!(allocate_tensor(s, TT, space))]
            s′, xs′ = deepcopy((s, xs))
            @test s′ !== s && s′.dir == s.dir
            @test xs′ == xs && !inbuffer(xs′[1], s.buffer)
            @test compact!(s′, tensor_slots(xs′))
            @test inbuffer(xs′[1], s′.buffer) && xs′ == xs
            m = copyto!(MmapStorage(undef, 8; dir), 1:8)
            m′ = deepcopy(m)
            @test m′ == m && pointer(m′) != pointer(m) && m′.handle !== m.handle
        end

        @testset "tensors keep their mapping alive" begin
            handle, alive, valid = use_tensor_outliving_storage(dir, TT, space, nbytes)
            @test alive # the storage is gone, but the tensor is not
            @test valid
            # the mapping is released once its last tensor is
            for _ in 1:10
                GC.gc(true)
                iszero(@atomic handle.refs) && break
            end
            @test iszero(@atomic handle.refs)
        end
    end

end # if MPSKit.REFCOUNTED_MMAP
