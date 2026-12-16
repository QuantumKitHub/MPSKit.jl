"""
    struct MPODerivativeOperator{L, O <: Tuple, R, B, A}

Effective local operator obtained from taking the partial derivative of an MPS-MPO-MPS sandwich.

The `backend` and `allocator` fields are the ones used by the application of the operator. They
default to `DefaultBackend()` and `DefaultAllocator()`, i.e. this operator does not hold on to
any scratch space of its own unless it is explicitly given some. When `slices > 1`, the action
is evaluated by slicing the right virtual bond (and looping over sparse MPO channels for
`SparseBlockTensorMap` operators) to reduce peak memory usage, following the loop-slicing
contraction idea of Xie et al. (Phys. Rev. B 86, 045139 (2012)), Philippe Corboz, and
Zhang, Haegeman, and He (arXiv:2611.09881).
"""
struct MPODerivativeOperator{L, O <: Tuple, R, B <: AbstractBackend, A} <: DerivativeOperator
    leftenv::L
    operators::O
    rightenv::R
    backend::B
    allocator::A
    slices::Int

    function MPODerivativeOperator{L, O, R, B, A}(
            leftenv::L, operators::O, rightenv::R, backend::B, allocator::A, slices::Int = 1
        ) where {L, O <: Tuple, R, B <: AbstractBackend, A}
        check_slices(slices)
        return new{L, O, R, B, A}(leftenv, operators, rightenv, backend, allocator, slices)
    end
end
function MPODerivativeOperator(
        leftenv::L, operators::O, rightenv::R,
        backend::B = DefaultBackend(), allocator::A = DefaultAllocator(),
        slices::Int = 1
    ) where {L, O <: Tuple, R, B <: AbstractBackend, A}
    return MPODerivativeOperator{L, O, R, B, A}(
        leftenv, operators, rightenv, backend, allocator, slices
    )
end

Base.length(H::MPODerivativeOperator) = length(H.operators)

const MPO_C_Hamiltonian{L, R, B, A} = MPODerivativeOperator{L, Tuple{}, R, B, A}
MPO_C_Hamiltonian(
    GL, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
    slices::Int = 1
) = MPODerivativeOperator(GL, (), GR, backend, allocator, slices)

const MPO_AC_Hamiltonian{L, O, R, B, A} = MPODerivativeOperator{L, Tuple{O}, R, B, A}
MPO_AC_Hamiltonian(
    GL, O, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
    slices::Int = 1
) = MPODerivativeOperator(GL, (O,), GR, backend, allocator, slices)

const MPO_AC2_Hamiltonian{L, O₁, O₂, R, B, A} = MPODerivativeOperator{L, Tuple{O₁, O₂}, R, B, A}
MPO_AC2_Hamiltonian(
    GL, O1, O2, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
    slices::Int = 1
) = MPODerivativeOperator(GL, (O1, O2), GR, backend, allocator, slices)

# Constructors
# ------------
function C_hamiltonian(
        site::Int, below, operator, above, envs;
        slices::Int = 1, prepare::Bool = (slices == 1),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    check_slices(slices)
    H_C = MPO_C_Hamiltonian(
        leftenv(envs, site + 1, below), rightenv(envs, site, below),
        backend, allocator, slices
    )
    return prepare ? prepare_operator!!(H_C) : H_C
end
function AC_hamiltonian(
        site::Int, below, operator, above, envs;
        slices::Int = 1, prepare::Bool = (slices == 1),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    check_slices(slices)
    prepare && operator isa Union{FiniteMPO, InfiniteMPO} && has_halves(envs) &&
        return hamiltonian_from_halves(Val(1), site, below, envs, backend, allocator)
    O = isnothing(operator) ? nothing : operator[site]
    H_AC = MPO_AC_Hamiltonian(
        leftenv(envs, site, below), O, rightenv(envs, site, below),
        backend, allocator, slices
    )
    return prepare ? prepare_operator!!(H_AC) : H_AC
end
function AC2_hamiltonian(
        site::Int, below, operator, above, envs;
        slices::Int = 1, prepare::Bool = (slices == 1),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    check_slices(slices)
    prepare && operator isa Union{FiniteMPO, InfiniteMPO} && has_halves(envs) &&
        return hamiltonian_from_halves(Val(2), site, below, envs, backend, allocator)
    O1, O2 = isnothing(operator) ? (nothing, nothing) : (operator[site], operator[site + 1])
    H_AC2 = MPO_AC2_Hamiltonian(
        leftenv(envs, site, below), O1, O2, rightenv(envs, site + 1, below),
        backend, allocator, slices
    )
    return prepare ? prepare_operator!!(H_AC2) : H_AC2
end

# Properties
# ----------
function TensorKit.domain(H::MPODerivativeOperator)
    V_l = right_virtualspace(H.leftenv)
    V_r = left_virtualspace(H.rightenv)
    V_o = prod(physicalspace, H.operators; init = one(V_l))
    return V_l ⊗ V_o ⊗ V_r
end
function TensorKit.codomain(H::MPODerivativeOperator)
    V_l = left_virtualspace(H.leftenv)
    V_r = right_virtualspace(H.rightenv)
    V_o = prod(physicalspace, H.operators; init = one(V_l))
    return V_l ⊗ V_o ⊗ V_r
end

# Actions
# -------
function (h::MPO_C_Hamiltonian{<:MPSBondTensor, <:MPSBondTensor})(x::MPSBondTensor)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1; -2] ≔ h.leftenv[-1; 1] * x[1; 2] * h.rightenv[2; -2]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
function (h::MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor})(x::MPSBondTensor)
    h.slices > 1 && return _apply_sliced_C(h, x)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1; -2] ≔ h.leftenv[-1 3; 1] * x[1; 2] * h.rightenv[2 3; -2]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end

function (h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})(x::MPSTensor)
    h.slices > 1 && return _apply_sliced_AC(h, x)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3] ≔ h.leftenv[-1 5; 4] * x[4 2; 1] * h.operators[1][5 -2; 2 3] *
            h.rightenv[1 3; -3]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
function (h::MPO_AC_Hamiltonian{<:MPSTensor, <:Number, <:MPSTensor})(x::MPSTensor)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3] ≔ (
            h.leftenv[-1 5; 4] * x[4 6; 1] * τ[6 5; 7 -2] * h.rightenv[1 7; -3]
        ) * only(h.operators)
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
function (h::MPO_AC_Hamiltonian{<:MPSBondTensor, Nothing, <:MPSBondTensor})(x::MPSTensor)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3] ≔ h.leftenv[-1; 2] * x[2 -2; 1] * h.rightenv[1; -3]
    end
    return y
end
# braid handedness dependent on MPO-to-MPS conversion
function (h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})(
        x::GenericMPSTensor{<:Any, 3}
    )
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2 -3; -4] ≔ h.leftenv[-1 7; 6] * x[6 4 2; 1] *
            h.operators[1][7 -2; 4 5] * τ[5 -3; 2 3] * h.rightenv[1 3; -4]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end

function (h::MPO_AC2_Hamiltonian{<:MPSBondTensor, Nothing, Nothing, <:MPSBondTensor})(
        x::MPOTensor
    )
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3 -4] ≔ h.leftenv[-1; 1] * x[1 -2; 2 -4] * h.rightenv[2; -3]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
function (h::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor})(
        x::MPOTensor
    )
    h.slices > 1 && return _apply_sliced_AC2(h, x)
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2; -3 -4] ≔ h.leftenv[-1 7; 6] * x[6 5; 1 3] *
            h.operators[1][7 -2; 5 4] * h.operators[2][4 -4; 3 2] * h.rightenv[1 2; -3]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end
# braid handedness dependent on MPO-to-MPS conversion
function (h::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor})(
        x::AbstractTensorMap{<:Any, <:Any, 3, 3}
    )
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1 -2 -3; -4 -5 -6] ≔ h.leftenv[-1 11; 10] * x[10 8 6; 1 2 4] *
            h.rightenv[1 3; -4] * h.operators[1][11 -2; 8 9] * τ[9 -3; 6 7] *
            h.operators[2][7 -6; 4 5] * τ[5 -5; 2 3]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end

# Virtual-bond slicing for memory-reduced local contractions
# ----------------------------------------------------------
struct _SpaceChunk{S <: ElementarySpace, I <: Sector}
    subspace::S
    ranges::Dict{I, UnitRange{Int}}
end

_elem_space(V::ElementarySpace) = V
_elem_space(V::SumSpace) = only(V.spaces)

function _alloc_output(::Type{T}, V::HomSpace, tensors...) where {T}
    M = TensorKit.promote_storagetype(T, tensors...)
    TT = TensorKit.tensormaptype(spacetype(V), numout(V), numin(V), M)
    return TT(undef, V)
end

function _partition_space(V::ElementarySpace, nchunks::Int)
    S = typeof(V)
    I = sectortype(V)
    if !(V isa GradedSpace)
        d = dim(V)
        d == 0 && return _SpaceChunk{S, I}[]
        k = min(nchunks, d)
        chunks = Vector{_SpaceChunk{S, I}}(undef, k)
        base, rem = divrem(d, k)
        pos = 1
        for i in 1:k
            len = base + (i <= rem ? 1 : 0)
            subV = V isa CartesianSpace ? CartesianSpace(len) : S(len, isdual(V))
            chunks[i] = _SpaceChunk{S, I}(subV, Dict(Trivial() => pos:(pos + len - 1)))
            pos += len
        end
        return chunks
    end
    secs = collect(sectors(V))
    total_m = sum(c -> dim(V, c), secs; init = 0)
    total_m == 0 && return _SpaceChunk{S, I}[]
    k = min(nchunks, total_m)
    target = cld(total_m, k)
    chunks = _SpaceChunk{S, I}[]
    cur_dims = Dict{I, Int}()
    cur_ranges = Dict{I, UnitRange{Int}}()
    cur_m = 0
    isd = isdual(V)
    for c in secs
        mc = dim(V, c)
        pos = 1
        while pos <= mc
            if cur_m >= target
                push!(chunks, _SpaceChunk{S, I}(S(cur_dims; dual = isd), cur_ranges))
                cur_dims = Dict{I, Int}()
                cur_ranges = Dict{I, UnitRange{Int}}()
                cur_m = 0
            end
            take = min(mc - pos + 1, target - cur_m)
            cur_dims[isd ? dual(c) : c] = take
            cur_ranges[c] = pos:(pos + take - 1)
            cur_m += take
            pos += take
        end
    end
    isempty(cur_dims) || push!(chunks, _SpaceChunk{S, I}(S(cur_dims; dual = isd), cur_ranges))
    return chunks
end

function _slice_rightenv(GR::TensorMap, chunk::_SpaceChunk)
    GR_s = similar(GR, codomain(GR) ← ProductSpace(chunk.subspace))
    for (c, blk_s) in blocks(GR_s)
        copyto!(blk_s, @view block(GR, c)[:, chunk.ranges[c]])
    end
    return GR_s
end
function _slice_rightenv(GR::AbstractBlockTensorMap, chunk::_SpaceChunk)
    GR_s = similar(GR, codomain(GR) ← ProductSpace(SumSpace(chunk.subspace)))
    for I in nonzero_keys(GR)
        GR_s[I] = _slice_rightenv(GR[I], chunk)
    end
    return GR_s
end

function _write_slice!(
        y::TensorMap{T, S, N, 1}, y_s::TensorMap{T, S, N, 1}, chunk::_SpaceChunk
    ) where {T, S, N}
    for (c, blk_s) in blocks(y_s)
        copyto!((@view block(y, c)[:, chunk.ranges[c]]), blk_s)
    end
    return y
end
function _write_slice!(
        y::TensorMap{T, S, 2, 2}, y_s::TensorMap{T, S, 2, 2}, chunk::_SpaceChunk
    ) where {T, S}
    if sectortype(S) === Trivial
        r = chunk.ranges[Trivial()]
        arr_y = reshape(
            block(y, Trivial()),
            dim(codomain(y)[1]), dim(codomain(y)[2]), dim(domain(y)[1]), dim(domain(y)[2])
        )
        arr_ys = reshape(
            block(y_s, Trivial()),
            dim(codomain(y_s)[1]), dim(codomain(y_s)[2]), dim(domain(y_s)[1]), dim(domain(y_s)[2])
        )
        copyto!((@view arr_y[:, :, r, :]), arr_ys)
        return y
    end
    for (f1, f2) in fusiontrees(y_s)
        r = chunk.ranges[f2.uncoupled[1]]
        copyto!((@view y[f1, f2][:, :, r, :]), y_s[f1, f2])
    end
    return y
end

_maybe_slice(GR, chunk, single::Bool) = single ? GR : _slice_rightenv(GR, chunk)

function _apply_sliced_C(h::MPO_C_Hamiltonian, x::MPSBondTensor)
    backend, allocator = h.backend, h.allocator
    GL, GR = h.leftenv, h.rightenv
    VL = _elem_space(space(GL, 1))
    VR = _elem_space(space(GR, 3))'
    T = TensorOperations.promote_contract(scalartype(GL), scalartype(x), scalartype(GR))
    chunks = _partition_space(VR, h.slices)

    if GL isa AbstractBlockTensorMap && GR isa AbstractBlockTensorMap
        y = zerovector!(_alloc_output(T, VL ← VR, GL, x, GR))
        isempty(chunks) && return y
        single = length(chunks) == 1
        for ch in chunks
            y_s = single ? y : zerovector!(_alloc_output(T, VL ← ch.subspace, GL, x, GR))
            for k in 1:size(GL, 2)
                cp = allocator_checkpoint!(allocator)
                GL_k = GL[1, k, 1]
                GR_ks = _maybe_slice(GR[1, k, 1], ch, single)
                @plansor backend = backend allocator = allocator begin
                    y_s[-1; -2] += GL_k[-1 3; 1] * x[1; 2] * GR_ks[2 3; -2]
                end
                allocator_reset!(allocator, cp)
            end
            single || _write_slice!(y, y_s, ch)
        end
        return y
    end

    if length(chunks) <= 1
        @plansor backend = backend allocator = allocator begin
            y[-1; -2] ≔ GL[-1 3; 1] * x[1; 2] * GR[2 3; -2]
        end
        return y isa AbstractBlockTensorMap ? only(y) : y
    end
    y = _alloc_output(T, VL ← VR, GL, x, GR)
    for ch in chunks
        cp = allocator_checkpoint!(allocator)
        GR_s = _slice_rightenv(GR, ch)
        @plansor backend = backend allocator = allocator begin
            y_s[-1; -2] ≔ GL[-1 3; 1] * x[1; 2] * GR_s[2 3; -2]
        end
        _write_slice!(y, y_s isa AbstractBlockTensorMap ? only(y_s) : y_s, ch)
        allocator_reset!(allocator, cp)
    end
    return y
end

function _apply_sliced_AC(h::MPO_AC_Hamiltonian, x::MPSTensor)
    backend, allocator = h.backend, h.allocator
    GL, O, GR = h.leftenv, h.operators[1], h.rightenv
    VL = _elem_space(space(GL, 1))
    P = _elem_space(space(O, 2))
    VR = _elem_space(space(GR, 3))'
    T = TensorOperations.promote_contract(
        scalartype(GL), scalartype(x), scalartype(O), scalartype(GR)
    )
    chunks = _partition_space(VR, h.slices)

    if O isa SparseBlockTensorMap && GL isa AbstractBlockTensorMap && GR isa AbstractBlockTensorMap
        y = zerovector!(_alloc_output(T, VL ⊗ P ← VR, GL, x, O, GR))
        isempty(chunks) && return y
        single = length(chunks) == 1
        for ch in chunks
            y_s = single ? y : zerovector!(_alloc_output(T, VL ⊗ P ← ch.subspace, GL, x, O, GR))
            for I in nonzero_keys(O)
                cp = allocator_checkpoint!(allocator)
                GL_i, w_ik = GL[1, I[1], 1], O[I]
                GR_ks = _maybe_slice(GR[1, I[4], 1], ch, single)
                @plansor backend = backend allocator = allocator begin
                    y_s[-1 -2; -3] += GL_i[-1 5; 4] * x[4 2; 1] * w_ik[5 -2; 2 3] * GR_ks[1 3; -3]
                end
                allocator_reset!(allocator, cp)
            end
            single || _write_slice!(y, y_s, ch)
        end
        return y
    end

    if length(chunks) <= 1
        @plansor backend = backend allocator = allocator begin
            y[-1 -2; -3] ≔ GL[-1 5; 4] * x[4 2; 1] * O[5 -2; 2 3] * GR[1 3; -3]
        end
        return y isa AbstractBlockTensorMap ? only(y) : y
    end
    y = _alloc_output(T, VL ⊗ P ← VR, GL, x, O, GR)
    for ch in chunks
        cp = allocator_checkpoint!(allocator)
        GR_s = _slice_rightenv(GR, ch)
        @plansor backend = backend allocator = allocator begin
            y_s[-1 -2; -3] ≔ GL[-1 5; 4] * x[4 2; 1] * O[5 -2; 2 3] * GR_s[1 3; -3]
        end
        _write_slice!(y, y_s isa AbstractBlockTensorMap ? only(y_s) : y_s, ch)
        allocator_reset!(allocator, cp)
    end
    return y
end

function _apply_sliced_AC2(h::MPO_AC2_Hamiltonian, x::MPOTensor)
    backend, allocator = h.backend, h.allocator
    GL, (O1, O2), GR = h.leftenv, h.operators, h.rightenv
    VL = _elem_space(space(GL, 1))
    P1 = _elem_space(space(O1, 2))
    P2 = _elem_space(space(O2, 2))
    VR = _elem_space(space(GR, 3))'
    T = TensorOperations.promote_contract(
        scalartype(GL), scalartype(x), scalartype(O1), scalartype(O2), scalartype(GR)
    )
    chunks = _partition_space(VR, h.slices)

    if O1 isa SparseBlockTensorMap && O2 isa SparseBlockTensorMap &&
            GL isa AbstractBlockTensorMap && GR isa AbstractBlockTensorMap
        y = zerovector!(_alloc_output(T, VL ⊗ P1 ← VR ⊗ P2', GL, x, O1, O2, GR))
        isempty(chunks) && return y
        m_to_i = Dict{Int, Vector{Tuple{Int, valtype(O1.data)}}}()
        for I1 in nonzero_keys(O1)
            push!(get!(m_to_i, I1[4], Tuple{Int, valtype(O1.data)}[]), (I1[1], O1[I1]))
        end
        single = length(chunks) == 1
        for ch in chunks
            y_s = single ? y : zerovector!(_alloc_output(T, VL ⊗ P1 ← ch.subspace ⊗ P2', GL, x, O1, O2, GR))
            for I2 in nonzero_keys(O2)
                i_entries = get(m_to_i, I2[1], nothing)
                isnothing(i_entries) && continue
                GR_ks = _maybe_slice(GR[1, I2[4], 1], ch, single)
                w2 = O2[I2]
                for (i, w1) in i_entries
                    cp = allocator_checkpoint!(allocator)
                    GL_i = GL[1, i, 1]
                    @plansor backend = backend allocator = allocator begin
                        y_s[-1 -2; -3 -4] += GL_i[-1 7; 6] * x[6 5; 1 3] *
                            w1[7 -2; 5 4] * w2[4 -4; 3 2] * GR_ks[1 2; -3]
                    end
                    allocator_reset!(allocator, cp)
                end
            end
            single || _write_slice!(y, y_s, ch)
        end
        return y
    end

    if length(chunks) <= 1
        @plansor backend = backend allocator = allocator begin
            y[-1 -2; -3 -4] ≔ GL[-1 7; 6] * x[6 5; 1 3] *
                O1[7 -2; 5 4] * O2[4 -4; 3 2] * GR[1 2; -3]
        end
        return y isa AbstractBlockTensorMap ? only(y) : y
    end
    y = _alloc_output(T, VL ⊗ P1 ← VR ⊗ P2', GL, x, O1, O2, GR)
    for ch in chunks
        cp = allocator_checkpoint!(allocator)
        GR_s = _slice_rightenv(GR, ch)
        @plansor backend = backend allocator = allocator begin
            y_s[-1 -2; -3 -4] ≔ GL[-1 7; 6] * x[6 5; 1 3] *
                O1[7 -2; 5 4] * O2[4 -4; 3 2] * GR_s[1 2; -3]
        end
        _write_slice!(y, y_s isa AbstractBlockTensorMap ? only(y_s) : y_s, ch)
        allocator_reset!(allocator, cp)
    end
    return y
end

# prepared operators
# ------------------
struct PrecomputedDerivative{
        T <: Number, S <: ElementarySpace, M <: DenseVector{T},
        N₁, N₂, N₃, N₄, B <: AbstractBackend, A,
    } <: DerivativeOperator
    leftenv::TensorMap{T, S, N₁, N₂, M}
    rightenv::TensorMap{T, S, N₃, N₄, M}
    backend::B
    allocator::A
end
function PrecomputedDerivative(L::AbstractTensorMap, R::AbstractTensorMap, backend, allocator)
    return precomputed_type(typeof(L), typeof(R), typeof(backend), typeof(allocator))(L, R, backend, allocator)
end
Base.@assume_effects :foldable function precomputed_type(::Type{L}, ::Type{R}, ::Type{B}, ::Type{A}) where {L, R, B, A}
    S = TensorKit.check_spacetype(L, R)
    T = TensorOperations.promote_contract(scalartype(L), scalartype(R))
    M = TensorKit.promote_storagetype(T, L, R)
    return PrecomputedDerivative{T, S, M, numout(L), numin(L), numout(R), numin(R), B, A}
end

const PrecomputedCDerivative{T, S, M, B, A} = PrecomputedDerivative{T, S, M, 1, 2, 2, 1, B, A}
const PrecomputedACDerivative{T, S, M, B, A} = PrecomputedDerivative{T, S, M, 2, 2, 2, 1, B, A}
const PrecomputedAC2Derivative{T, S, M, B, A} = PrecomputedDerivative{T, S, M, 2, 2, 2, 2, B, A}

VectorInterface.scalartype(::Type{<:PrecomputedDerivative{T}}) where {T} = T
TensorKit.storagetype(::Type{<:PrecomputedDerivative{T, S, M}}) where {T, S, M} = M

Base.@assume_effects :foldable function prepared_operator_type(
        ::Type{<:MPO_C_Hamiltonian{L, R, B, A}}
    ) where {L, R, B, A}
    T = TensorOperations.promote_contract(scalartype(L), scalartype(R))
    S = TensorKit.check_spacetype(L, R)
    M = TensorKit.promote_storagetype(T, L, R)
    return PrecomputedCDerivative{T, S, M, B, A}
end
Base.@assume_effects :foldable function prepared_operator_type(
        ::Type{<:MPO_AC_Hamiltonian{L, O, R, B, A}}
    ) where {L, O, R, B, A}
    T = TensorOperations.promote_contract(scalartype(L), scalartype(O), scalartype(R))
    S = TensorKit.check_spacetype(L, O, R)
    M = TensorKit.promote_storagetype(T, L, O, R)
    return PrecomputedACDerivative{T, S, M, B, A}
end
Base.@assume_effects :foldable function prepared_operator_type(
        ::Type{<:MPO_AC2_Hamiltonian{L, O₁, O₂, R, B, A}}
    ) where {L, O₁, O₂, R, B, A}
    T = TensorOperations.promote_contract(scalartype(L), scalartype(O₁), scalartype(O₂), scalartype(R))
    S = TensorKit.check_spacetype(L, O₁, O₂, R)
    M = TensorKit.promote_storagetype(T, L, O₁, O₂, R)
    return PrecomputedAC2Derivative{T, S, M, B, A}
end

function prepare_operator!!(H::MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor})
    leftenv = _transpose_tail(H.leftenv isa TensorMap ? H.leftenv : TensorMap(H.leftenv))
    rightenv = H.rightenv isa TensorMap ? H.rightenv : TensorMap(H.rightenv)
    return prepared_operator_type(typeof(H))(leftenv, rightenv, H.backend, H.allocator)
end

# Only the repartitioned result of `prepare_operator!!`'s environment-operator contraction is
# kept, so the contraction itself and its dense copy are taken from the allocator and freed here.
@inline function _fuse_env(t::TensorMap, N₁::Int, N₂::Int, backend, allocator)
    return repartition(fuse_legs(t, N₁, N₂), 2, 2; copy = true, backend, allocator)
end
@inline function _fuse_env(t::AbstractBlockTensorMap, N₁::Int, N₂::Int, backend, allocator)
    TT = TensorKit.tensormaptype(spacetype(t), numout(t), numin(t), storagetype(t))
    S = spacetype(t)
    Nout, Nin = numout(t), numin(t)
    V = ProductSpace{S, Nout}(BlockTensorKit.oplus.(codomain(t).spaces)) ←
        ProductSpace{S, Nin}(BlockTensorKit.oplus.(domain(t).spaces))

    tdense = TensorOperations.tensoralloc(TT, V, Val(true), allocator)
    BlockTensorKit.issparse(t) && zerovector!(tdense)
    BlockTensorKit._copy_subblocks!(tdense, t)

    env = repartition(fuse_legs(tdense, N₁, N₂), 2, 2; copy = true, backend, allocator)
    TensorOperations.tensorfree!(tdense, allocator)

    return env
end

# The prepared left and right environments of a `PrecomputedDerivative` of an `N`-site window:
# a single-site operator is absorbed into the left one, and each operator of a two-site window
# into its own side.
function prepare_operator_left(::Val, GL, O, backend, allocator)
    cp = allocator_checkpoint!(allocator)

    TC = TensorOperations.promote_contract(scalartype(GL), scalartype(O))
    GL_O = TensorOperations.tensoralloc_contract(
        TC,
        GL, ((1, 3), (2,)), false,
        O, ((1,), (2, 3, 4)), false,
        ((1, 3, 5), (2, 4)), Val(true), allocator
    )
    @plansor backend = backend allocator = allocator begin
        GL_O[-1 -2 -3; -4 -5] = GL[-1 1; -4] * O[1 -2; -5 -3]
    end
    leftenv = _fuse_env(GL_O, 1, 2, backend, allocator)

    TensorOperations.tensorfree!(GL_O, allocator)
    allocator_reset!(allocator, cp)

    return leftenv
end

prepare_operator_right(::Val{1}, GR, O, backend, allocator) = GR isa TensorMap ? GR : TensorMap(GR)
function prepare_operator_right(::Val{2}, GR, O, backend, allocator)
    cp = allocator_checkpoint!(allocator)

    TC = TensorOperations.promote_contract(scalartype(O), scalartype(GR))
    O_GR = TensorOperations.tensoralloc_contract(
        TC,
        O, ((1, 2, 3), (4,)), false,
        GR, ((2,), (1, 3)), false,
        ((4, 3), (5, 2, 1)), Val(true), allocator
    )
    @plansor backend = backend allocator = allocator begin
        O_GR[-1 -2; -4 -5 -3] = O[-3 -5; -2 1] * GR[-1 1; -4]
    end
    rightenv = _fuse_env(O_GR, 2, 1, backend, allocator)

    TensorOperations.tensorfree!(O_GR, allocator)
    allocator_reset!(allocator, cp)

    return rightenv
end

function prepare_operator!!(H::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})
    backend, allocator = H.backend, H.allocator
    O = only(H.operators)
    L = prepare_operator_left(Val(1), H.leftenv, O, backend, allocator)
    R = prepare_operator_right(Val(1), H.rightenv, O, backend, allocator)
    return prepared_operator_type(typeof(H))(L, R, backend, allocator)
end

function prepare_operator!!(
        H::MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor}
    )
    backend, allocator = H.backend, H.allocator
    L = prepare_operator_left(Val(2), H.leftenv, H.operators[1], backend, allocator)
    R = prepare_operator_right(Val(2), H.rightenv, H.operators[2], backend, allocator)
    return prepared_operator_type(typeof(H))(L, R, backend, allocator)
end

function (H::PrecomputedCDerivative)(x::MPSBondTensor)
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv
    cp = allocator_checkpoint!(allocator)

    TC = TensorOperations.promote_contract(scalartype(x), scalartype(H))
    xR = TensorOperations.tensoralloc_contract(
        TC, x, ((1,), (2,)), false, R, ((1,), (3, 2)), false, ((1, 3), (2,)), Val(true), allocator
    )
    mul_front!(xR, x, R, One(), Zero(), backend, allocator)
    LxR = L * xR

    TensorOperations.tensorfree!(xR, allocator)
    allocator_reset!(allocator, cp)

    return LxR
end
function (H::PrecomputedACDerivative)(x::MPSTensor)
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv

    L_fused = fuse_legs(L, 2, 1)
    x_fused = fuse_legs(x, 2, 1)
    LxR_fused = PrecomputedDerivative(L_fused, R, backend, allocator)(x_fused)

    return TensorMap{scalartype(LxR_fused)}(LxR_fused.data, codomain(L) ← domain(R))
end
function (H::PrecomputedAC2Derivative)(x::MPOTensor)
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv

    L_fused = fuse_legs(L, 2, 1)
    x_fused = fuse_legs(x, 2, 2)
    R_fused = fuse_legs(R, 1, 2)
    LxR_fused = PrecomputedDerivative(L_fused, R_fused, backend, allocator)(x_fused)

    return TensorMap{scalartype(LxR_fused)}(LxR_fused.data, codomain(L) ← domain(R))
end

# TODO: these contractions are annoying and could be better if the input structure was different
# TODO: allocator things
function (H::PrecomputedACDerivative)(x::AbstractTensorMap{<:Any, <:Any, 3, 1})
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv
    # braid handedness dependent on MPO-to-MPS conversion
    @plansor backend = backend allocator = allocator begin
        xR[-1 -2; -4 -5 -3] := x[-1 -2 3; 1] * R[1 2; -4] * τ[2 3; -5 -3]
    end
    xR_fused = fuse_legs(xR, 2, 1)
    @plansor backend = backend allocator = allocator begin
        y[-1 -2 -3; -4] := L[-1 -2; 1 2] * xR_fused[1; -4 -3 2]
    end
    return y
end

# braid levels dependent on MPO-to-MPS conversion, see mpo.jl
function (H::PrecomputedAC2Derivative)(x::AbstractTensorMap{<:Any, <:Any, 3, 3})
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv

    x_braided = fuse_legs(braid(x, ((1, 2, 3, 5), (4, 6)), (1, 2, 3, 4, 5, 6)), 1, 2)

    @plansor backend = backend allocator = allocator begin
        xR[-1 -2; -4 -6 -7 -5 -3] := x_braided[-1 -2 -3 -5; 1] * R[1 -7; -4 -6]
    end
    @notensor xR_braided = braid(fuse_legs(xR, 2, 1), ((1, 4), (2, 3, 5, 6)), (1, 4, 6, 7, 5, 3))
    @plansor backend = backend allocator = allocator begin
        y_braided[-1 -2; -4 -6 -5 -3] := L[-1 -2; 1 2] * xR_braided[1 2; -4 -6 -5 -3]
    end
    return braid(y_braided, ((1, 2, 6), (3, 5, 4)), (1, 2, 4, 6, 5, 3))
end

const _ToPrepare = Union{
    MPO_C_Hamiltonian{<:MPSTensor, <:MPSTensor},
    MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor},
    MPO_AC2_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPOTensor, <:MPSTensor},
}

function prepare_operator!!(H::Multiline{<:_ToPrepare})
    return Multiline(map(prepare_operator!!, parent(H)))
end

# Prepared halves for `FiniteEnvironments`
# -----------------------------------------
halfstorage(envs::FiniteEnvironments, ::Val{1}) = envs.halves.AC
halfstorage(envs::FiniteEnvironments, ::Val{2}) = envs.halves.AC2

# The types of the halves are those of the environments of the prepared operator.
function halftypes(::Val{1}, ::Type{G}, ::Type{W}) where {G, W}
    P = prepared_operator_type(MPO_AC_Hamiltonian{G, W, G, DefaultBackend, DefaultAllocator})
    return fieldtype(P, :leftenv), fieldtype(P, :rightenv)
end
function halftypes(::Val{2}, ::Type{G}, ::Type{W}) where {G, W}
    P = prepared_operator_type(MPO_AC2_Hamiltonian{G, W, W, G, DefaultBackend, DefaultAllocator})
    return fieldtype(P, :leftenv), fieldtype(P, :rightenv)
end

function environment_halves(O::Union{FiniteMPO, InfiniteMPO}, ::Type{G}, N) where {G}
    W = eltype(O)
    (G <: MPSTensor && W <: MPOTensor && isconcretetype(W)) || return nothing
    AC = PreparedHalves{halftypes(Val(1), G, W)..., G}(N)
    AC2 = PreparedHalves{halftypes(Val(2), G, W)..., G}(N)
    return (; AC, AC2)
end

prepare_operator_left(n::Val, O::Union{FiniteMPO, InfiniteMPO}, envs, GL, site, backend, allocator) =
    prepare_operator_left(n, GL, O[site], backend, allocator)
prepare_operator_right(n::Val, O::Union{FiniteMPO, InfiniteMPO}, envs, GR, site, backend, allocator) =
    prepare_operator_right(n, GR, O[site], backend, allocator)

assemble_operator_halves(L::AbstractTensorMap, R::AbstractTensorMap, backend, allocator) =
    PrecomputedDerivative(L, R, backend, allocator)

function hamiltonian_from_halves(n::Val{N}, site, below, envs, backend, allocator) where {N}
    L = lefthalf(n, envs, site, below; backend, allocator)
    R = righthalf(n, envs, site + N - 1, below; backend, allocator)
    return assemble_operator_halves(L, R, backend, allocator)
end
