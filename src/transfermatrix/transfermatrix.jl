abstract type AbstractTransferMatrix end;

# single site transfer
struct SingleTransferMatrix{A <: AbstractTensorMap, B, C <: AbstractTensorMap, Bk, Al} <:
    AbstractTransferMatrix
    above::A
    middle::B
    below::C
    isflipped::Bool
    backend::Bk
    allocator::Al
end

#the product of transfer matrices is its own type
struct ProductTransferMatrix{T <: AbstractTransferMatrix} <: AbstractTransferMatrix
    tms::Vector{T} # I don't want to use tuples, as an infinite mps transfer matrix will then be non-inferable
end

ProductTransferMatrix(v::AbstractVector) = ProductTransferMatrix(convert(Vector, v));

# a subset of possible operations, but certainly not all of them
function Base.:*(prod::ProductTransferMatrix{T}, tm::T) where {T <: AbstractTransferMatrix}
    return ProductTransferMatrix(vcat(prod.tms, tm))
end;
function Base.:*(tm::T, prod::ProductTransferMatrix{T}) where {T <: AbstractTransferMatrix}
    return ProductTransferMatrix(vcat(prod.tms, tm))
end;
Base.:*(tm1::T, tm2::T) where {T <: SingleTransferMatrix} = ProductTransferMatrix([tm1, tm2])

# regularized transfer matrices; where we project out after every full application
struct RegTransferMatrix{T <: AbstractTransferMatrix, L, R} <: AbstractTransferMatrix
    tm::T
    lvec::L
    rvec::R
end

#flip em
function TensorKit.flip(tm::SingleTransferMatrix)
    return SingleTransferMatrix(
        tm.above, tm.middle, tm.below, !tm.isflipped, tm.backend, tm.allocator
    )
end;
TensorKit.flip(tm::ProductTransferMatrix) = ProductTransferMatrix(flip.(reverse(tm.tms)));
TensorKit.flip(tm::RegTransferMatrix) = RegTransferMatrix(flip(tm.tm), tm.rvec, tm.lvec);

# TransferMatrix acting on a vector using *
Base.:*(tm::AbstractTransferMatrix, vec) = tm(vec);
Base.:*(vec, tm::AbstractTransferMatrix) = flip(tm)(vec);

# TransferMatrix acting as a function
function (d::ProductTransferMatrix)(vec)
    length(d.tms) > 1 || return foldr((a, b) -> a(b), d.tms; init = vec)
    allocator = last(d.tms).allocator
    if !(vec isa TensorMap) || allocator isa DefaultAllocator ||
            !all(tm -> tm isa SingleTransferMatrix && tm.allocator === allocator, d.tms)
        return foldr((a, b) -> a(b), d.tms; init = vec)
    end
    return _apply_buffered(d.tms, vec, allocator)
end

# Apply a product of single-site transfer matrices, holding the intermediate (per-site) results
# in temporary scratch memory of `allocator` rather than leaving them to the garbage collector.
# The final result is a regular allocation, unless `outalloc` is given, in which case it is a
# temporary of that allocator which the caller releases. Falls back to the out-of-place
# application whenever no in-place transfer is available.
function _apply_buffered(tms::AbstractVector, vec::TensorMap, allocator, outalloc = nothing)
    # check that every step has an in-place implementation, and gather the output type
    T = scalartype(vec)
    V = space(vec)
    for k in reverse(eachindex(tms))
        tm = tms[k]
        V = _transfer_space(tm, V)
        isnothing(V) && return foldr((a, b) -> a(b), tms; init = vec)
        T = promote_type(
            T, scalartype(tm.above), scalartype(tm.below), _scalartype(tm.middle)
        )
    end
    M = TensorKit.similarstoragetype(storagetype(vec), T)
    TT(W) = tensormaptype(spacetype(W), numout(W), numin(W), M)

    # the output has to outlive the intermediates, so it is allocated before them
    out = isnothing(outalloc) ? TT(V)(undef, V) :
        TensorOperations.tensoralloc(TT(V), V, Val(true), outalloc)

    cp = allocator_checkpoint!(allocator)
    x = vec
    for k in reverse(eachindex(tms))
        tm = tms[k]
        if k == firstindex(tms)
            y = out
        else
            W = _transfer_space(tm, space(x))
            y = TensorOperations.tensoralloc(TT(W), W, Val(true), allocator)
        end
        _apply_inplace!(y, tm, x)
        # the reset below does not release anything for allocators that do not use a stack
        x === vec || TensorOperations.tensorfree!(x, allocator)
        x = y
    end
    allocator_reset!(allocator, cp)
    return out
end

# outputs of transfer matrices in the scratch space of a Krylov solve, see `apply_into_scratch`
function apply_into_scratch(tm::SingleTransferMatrix, x::TensorMap, scratch::BufferAllocator)
    isnothing(_transfer_space(tm, space(x))) && return tm(x)
    return _apply_buffered((tm,), x, scratch, scratch)
end
function apply_into_scratch(d::ProductTransferMatrix, x::TensorMap, scratch::BufferAllocator)
    all(tm -> tm isa SingleTransferMatrix, d.tms) || return d(x)
    return _apply_buffered(d.tms, x, scratch, scratch)
end
function apply_into_scratch(d::RegTransferMatrix, x::TensorMap, scratch::BufferAllocator)
    return regularize!(apply_into_scratch(d.tm, x, scratch), d.lvec, d.rvec)
end

_scalartype(::Nothing) = Bool
_scalartype(x) = scalartype(x)

# the scalar type of the transfer of `x`
function _transfer_scalartype(x, O, A, Ab)
    T = promote_type(scalartype(x), _scalartype(O), scalartype(A), scalartype(Ab))
    return TensorKit.promote_permute(T, sectortype(x))
end

function _transfer_space(tm::SingleTransferMatrix, V)
    return tm.isflipped ? _transfer_left_space(V, tm.middle, tm.above, tm.below) :
        _transfer_right_space(V, tm.middle, tm.above, tm.below)
end

function _apply_inplace!(y, tm::SingleTransferMatrix, x)
    return if tm.isflipped
        transfer_left!(
            y, x, tm.middle, tm.above, tm.below, One(), Zero();
            tm.backend, tm.allocator
        )
    else
        transfer_right!(
            y, x, tm.middle, tm.above, tm.below, One(), Zero();
            tm.backend, tm.allocator
        )
    end
end
function (d::SingleTransferMatrix)(vec)
    return if d.isflipped
        transfer_left(vec, d.middle, d.above, d.below; d.backend, d.allocator)
    else
        transfer_right(vec, d.middle, d.above, d.below; d.backend, d.allocator)
    end
end;
(d::RegTransferMatrix)(vec) = regularize!(d.tm * vec, d.lvec, d.rvec);

# constructors
TransferMatrix(a; kwargs...) = TransferMatrix(a, nothing, a; kwargs...);
TransferMatrix(a, b; kwargs...) = TransferMatrix(a, nothing, b; kwargs...);
function TransferMatrix(
        a::AbstractTensorMap, b, c::AbstractTensorMap, isflipped = false;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    return SingleTransferMatrix(a, b, c, isflipped, backend, allocator)
end
function TransferMatrix(
        a::AbstractVector, b, c::AbstractVector, isflipped = false;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    tot = ProductTransferMatrix(
        convert(Vector, TransferMatrix.(a, b, c; backend, allocator))
    )
    return isflipped ? flip(tot) : tot
end

regularize(t::AbstractTransferMatrix, lvec, rvec) = RegTransferMatrix(t, lvec, rvec);

function regularize!(v::MPSBondTensor, lvec::MPSBondTensor, rvec::MPSBondTensor)
    return @plansor v[-1; -2] -= lvec[1; 2] * v[2; 1] * rvec[-1; -2]
end

function regularize!(v::MPSTensor, lvec::MPSBondTensor, rvec::MPSBondTensor)
    return @plansor v[-1 -2; -3] -= lvec[1; 2] * v[2 -2; 1] * rvec[-1; -3]
end

function regularize!(
        v::AbstractTensorMap{T, S, 1, 2} where {T, S}, lvec::MPSBondTensor,
        rvec::MPSBondTensor
    )
    return @plansor v[-1; -2 -3] -= lvec[1; 2] * v[2; -2 1] * rvec[-1; -3]
end

function regularize!(v::MPOTensor, lvec::MPSTensor, rvec::MPSTensor)
    return @plansor v[-1 -2; -3 -4] -= v[1 2; -3 3] * lvec[3 2; 1] * rvec[-1 -2; -4]
end

function regularize!(v::MPOTensor, lvec::MPSBondTensor, rvec::MPSBondTensor)
    λ = @plansor lvec[2; 1] * removeunit(removeunit(v, 3), 2)[1; 2]
    return add!(v, insertleftunit(insertrightunit(rvec, 1; dual = isdual(space(v, 2))), 3), -λ)
end
