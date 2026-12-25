"""
    struct MPO{TO, V <: AbstractVector{TO}} <: AbstractMPO{TO}

Matrix Product Operator (MPO) acting on a tensor product space with a linear order.

See also: [`FiniteMPO`](@ref), [`InfiniteMPO`](@ref)
"""
struct MPO{TO, V <: AbstractVector{TO}} <: AbstractMPO{TO}
    O::V
end

"""
    FiniteMPO(Os::Vector{O}) -> FiniteMPO{O}
    FiniteMPO(O::AbstractTensorMap{S, N, N}) where {S, N} -> FiniteMPO{O <: MPOTensor}

Matrix Product Operator (MPO) acting on a finite tensor product space with a linear order.
"""
const FiniteMPO{O} = MPO{O, Vector{O}}
Base.isfinite(::Type{<:FiniteMPO}) = true
GeometryStyle(::Type{<:FiniteMPO}) = FiniteChainStyle()
OperatorStyle(::Type{<:MPO}) = MPOStyle()

function FiniteMPO(Os::AbstractVector{O}) where {O}
    for i in eachindex(Os)[1:(end - 1)]
        right_virtualspace(Os[i]) == left_virtualspace(Os[i + 1]) ||
            throw(SpaceMismatch("unmatching virtual spaces at site $i"))
    end
    return FiniteMPO{O}(Os)
end

function FiniteMPO(O::AbstractTensorMap{T, S, N, N}) where {T, S, N}
    return FiniteMPO(decompose_localmpo(add_util_leg(O)))
end

"""
    InfiniteMPO(Os::PeriodicVector{O}) -> InfiniteMPO{O}

Matrix Product Operator (MPO) acting on an infinite tensor product space with a linear order.
"""
const InfiniteMPO{O} = MPO{O, PeriodicVector{O}}
Base.isfinite(::Type{<:InfiniteMPO}) = false
GeometryStyle(::Type{<:InfiniteMPO}) = InfiniteChainStyle()

function InfiniteMPO(Os::AbstractVector{O}) where {O}
    for i in eachindex(Os)
        right_virtualspace(Os[i]) == left_virtualspace(Os[mod1(i + 1, end)]) ||
            throw(SpaceMismatch("unmatching virtual spaces at site $i"))
    end
    return InfiniteMPO{O}(Os)
end

const DenseMPO = MPO{<:TensorMap}

DenseMPO(mpo::MPO) = mpo isa DenseMPO ? copy(mpo) : MPO(map(TensorMap, parent(mpo)))

# Utility
# -------
Base.parent(mpo::MPO) = mpo.O
Base.copy(mpo::MPO) = MPO(copy.(parent(mpo)))
eachsite(mpo::InfiniteMPO) = PeriodicArray(eachindex(mpo))

function Base.similar(mpo::MPO{<:MPOTensor}, ::Type{O}, L::Int) where {O <: MPOTensor}
    return MPO(similar(parent(mpo), O, L))
end
function Base.similar(mpo::MPO, ::Type{T}) where {T <: Union{Number, DenseVector}}
    return MPO(similar.(parent(mpo), T))
end

Base.repeat(mpo::MPO, n::Int) = MPO(repeat(parent(mpo), n))
Base.repeat(mpo::MPO, rows::Int, cols::Int) = MultilineMPO(fill(repeat(mpo, cols), rows))

function add_physical_charge(mpo::MPO, charges::AbstractVector{<:Sector})
    O = map(add_physical_charge, parent(mpo), charges)
    if isfinite(mpo)
        return FiniteMPO(O)
    else
        return InfiniteMPO(O)
    end
end

# Converters
# ----------
function Base.convert(::Type{<:FiniteMPS}, mpo::FiniteMPO)
    return FiniteMPS(map(_mpo_to_mps, parent(mpo)))
end
function Base.convert(::Type{<:InfiniteMPS}, mpo::InfiniteMPO)
    return InfiniteMPS(map(_mpo_to_mps, parent(mpo)))
end
# bending O's own physical leg into an ancilla leg is a real crossing for anyonic sectors
# overbraiding or underbraiding give different R-symbols, not just a relabeling
# so it's a choice, and every other density-matrix-facing braid elsewhere
# (transfer.jl, mpo_derivatives.jl, expval.jl) is defined relative to it
# the current choice is to braid the ancilla leg over the MPO virtual leg
function _mpo_to_mps(O::MPOTensor)
    O′ = O isa AbstractBlockTensorMap ? TensorMap(O) : O
    @plansor A[-1 -2 -3; -4] := O′[-1 -2; 1 2] * τ'[1 2; -4 -3]
    return A isa AbstractBlockTensorMap ? TensorMap(A) : A
end

function Base.convert(::Type{<:FiniteMPO}, mps::FiniteMPS)
    return FiniteMPO(map(_mps_to_mpo, [mps.AC[1]; mps.AR[2:end]]))
end
function Base.convert(::Type{<:InfiniteMPO}, mps::InfiniteMPS)
    return InfiniteMPO(map(_mps_to_mpo, mps.AL))
end
function _mps_to_mpo(A::GenericMPSTensor{S, 3}) where {S}
    @plansor O[-1 -2; -3 -4] := A[-1 -2 1; 2] * τ[-3 2; -4 1]
    return O
end

function Base.convert(::Type{TensorMap}, mpo::FiniteMPO{<:MPOTensor})
    # a single site is both the first and the last one, so strip both of its virtual legs rather
    # than contracting `mpo[1]` with `mpo[end]` -- which is the same tensor
    length(mpo) == 1 && return removeunit(removeunit(only(mpo), 4), 1)
    L = removeunit(mpo[1], 1)
    R = removeunit(mpo[end], 4)
    M = Tuple(mpo[2:(end - 1)])
    return convert(TensorMap, _instantiate_finitempo(L, M, R))
end

Base.complex(mpo::MPO) = MPO(map(complex, parent(mpo)))

# Linear Algebra
# --------------
# VectorInterface.scalartype(::Type{FiniteMPO{O}}) where {O} = scalartype(O)

Base.:+(mpo::MPO) = MPO(map(+, parent(mpo)))
function Base.:+(mpo1::FiniteMPO{<:MPOTensor}, mpo2::FiniteMPO{<:MPOTensor})
    N = check_length(mpo1, mpo2)
    @assert left_virtualspace(mpo1, 1) == left_virtualspace(mpo2, 1) &&
        right_virtualspace(mpo1, N) == right_virtualspace(mpo2, N)

    # A single site has no internal bond to fuse -- the boundary virtual spaces are fixed by the
    # assertion above -- so the sum is simply the sum of the two tensors. The generic branch below
    # cannot express this: it splits the chain into a left and a right block and fuses them at the
    # seam, and for `N == 1` there is no seam (both blocks would write site 1).
    N == 1 && return FiniteMPO([mpo1[1] + mpo2[1]])

    halfN = N ÷ 2
    # the fusers carry the promoted scalar type, so every contraction below follows suit
    T = promote_type(scalartype(mpo1), scalartype(mpo2))
    A = TensorKit.similarstoragetype(storagetype(eltype(mpo1)), T)

    # left half
    F₁ = isometry(
        A, (right_virtualspace(mpo1, 1) ⊕ right_virtualspace(mpo2, 1)),
        right_virtualspace(mpo1, 1)
    )
    F₂ = left_null(F₁)
    @assert _lastspace(F₂) == right_virtualspace(mpo2, 1)'

    @plansor O[-3 -1 -2; -4] := mpo1[1][-1 -2; -3 1] * conj(F₁[-4; 1]) +
        mpo2[1][-1 -2; -3 1] * conj(F₂[-4; 1])

    # making sure that the new operator is "full rank"
    O, R = qr_compact!(O)
    O′ = transpose(O, ((2, 3), (1, 4)))
    mpo = similar(mpo1, typeof(O′))
    mpo[1] = O′

    for i in 2:halfN
        # incorporate fusers from left side
        @plansor O₁[-1 -2; -3 -4] := R[-1; 1] * F₁[1; 2] * mpo1[i][2 -2; -3 -4]
        @plansor O₂[-1 -2; -3 -4] := R[-1; 1] * F₂[1; 2] * mpo2[i][2 -2; -3 -4]

        # incorporate fusers from right side
        F₁ = isometry(
            A, (right_virtualspace(mpo1, i) ⊕ right_virtualspace(mpo2, i)),
            right_virtualspace(mpo1, i)
        )
        F₂ = left_null(F₁)
        @assert _lastspace(F₂) == right_virtualspace(mpo2, i)'
        @plansor O[-3 -1 -2; -4] := O₁[-1 -2; -3 1] * conj(F₁[-4; 1]) +
            O₂[-1 -2; -3 1] * conj(F₂[-4; 1])

        # making sure that the new operator is "full rank"
        O, R = qr_compact!(O)
        mpo[i] = transpose(O, ((2, 3), (1, 4)))
    end

    C₁, C₂ = F₁, F₂

    # right half
    F₁ = isometry(
        A, left_virtualspace(mpo1, N) ⊕ left_virtualspace(mpo2, N),
        left_virtualspace(mpo1, N)
    )
    F₂ = left_null(F₁)
    @assert _lastspace(F₂) == left_virtualspace(mpo2, N)'

    @plansor O[-1; -3 -4 -2] := F₁[-1; 1] * mpo1[N][1 -2; -3 -4] +
        F₂[-1; 1] * mpo2[N][1 -2; -3 -4]

    # making sure that the new operator is "full rank"
    L, O = lq_compact!(O)
    mpo[end] = transpose(O, ((1, 4), (2, 3)))

    for i in (N - 1):-1:(halfN + 1)
        # incorporate fusers from right side
        @plansor O₁[-1 -2; -3 -4] := mpo1[i][-1 -2; -3 2] * conj(F₁[1; 2]) * L[1; -4]
        @plansor O₂[-1 -2; -3 -4] := mpo2[i][-1 -2; -3 2] * conj(F₂[1; 2]) * L[1; -4]

        # incorporate fusers from left side
        F₁ = isometry(
            A, left_virtualspace(mpo1, i) ⊕ left_virtualspace(mpo2, i),
            left_virtualspace(mpo1, i)
        )
        F₂ = left_null(F₁)
        @assert _lastspace(F₂) == left_virtualspace(mpo2, i)'
        @plansor O[-1; -3 -4 -2] := F₁[-1; 1] * O₁[1 -2; -3 -4] +
            F₂[-1; 1] * O₂[1 -2; -3 -4]

        # making sure that the new operator is "full rank"
        L, O = lq_compact!(O)
        mpo[i] = transpose(O, ((1, 4), (2, 3)))
    end

    # create center gauge and absorb to the right
    C₁ = C₁ * F₁'
    C₂ = C₂ * F₂'
    C = R * (C₁ + C₂) * L
    @plansor mpo[halfN + 1][-1 -2; -3 -4] := mpo[halfN + 1][1 -2; -3 -4] * C[-1; 1]

    return FiniteMPO(mpo)
end

function VectorInterface.scale!(mpo::MPO, α::Number)
    scale!(first(mpo), α)
    return mpo
end
function VectorInterface.scale!(dst::MPO, src::MPO, α::Number)
    N = check_length(dst, src)
    for i in 1:N
        scale!(dst[i], src[i], i == 1 ? α : One())
    end
    return dst
end

function Base.:*(mpo1::FiniteMPO{<:MPOTensor}, mpo2::FiniteMPO{<:MPOTensor})
    N = check_length(mpo1, mpo2)
    (S = spacetype(mpo1)) == spacetype(mpo2) || throw(SectorMismatch())


    if (!isunitspace(left_virtualspace(mpo1, 1)) || !isunitspace(left_virtualspace(mpo2, 1))) ||
            (!isunitspace(right_virtualspace(mpo1, N)) || !isunitspace(right_virtualspace(mpo2, N)))
        @warn "left/right virtual space is not trivial, fusion may not be unique"
        # this is a warning because technically any isomorphism that fuses the left/right
        # would work and for now I dont feel like figuring out if this is important
    end

    O = map(fuse_mul_mpo, parent(mpo1), parent(mpo2))
    return changebonds!(FiniteMPO(O), SvdCut(; trunc = notrunc()))
end
function Base.:*(mpo1::InfiniteMPO, mpo2::InfiniteMPO)
    check_length(mpo1, mpo2)
    Os = map(fuse_mul_mpo, parent(mpo1), parent(mpo2))
    return InfiniteMPO(Os)
end

function Base.:*(mpo::FiniteMPO, mps::FiniteMPS)
    N = check_length(mpo, mps)
    T = TensorOperations.promote_contract(scalartype(mpo), scalartype(mps))
    A = TensorKit.similarstoragetype(eltype(mps), T)
    Fₗ = fuser(A, left_virtualspace(mps, 1), left_virtualspace(mpo, 1))
    A2 = Vector{tensormaptype(spacetype(mps), 2, 1, A)}(undef, N)
    for i in 1:N
        A1 = i == 1 ? mps.AC[1] : mps.AR[i]
        Fᵣ = fuser(A, right_virtualspace(mps, i), right_virtualspace(mpo, i))
        A2[i] = _fuse_mpo_mps(mpo[i], A1, Fₗ, Fᵣ)
        Fₗ = Fᵣ
    end
    trunc = trunctol(; atol = eps(real(T)))
    return changebonds!(FiniteMPS(A2), SvdCut(; trunc); normalize = false)
end
function Base.:*(mpo::InfiniteMPO, mps::InfiniteMPS)
    L = check_length(mpo, mps)
    T = promote_type(scalartype(mpo), scalartype(mps))
    A = TensorKit.similarstoragetype(eltype(mps), T)
    fusers = PeriodicArray(
        fuser.(A, left_virtualspace.(Ref(mps), 1:L), left_virtualspace.(Ref(mpo), 1:L))
    )
    As = map(1:L) do i
        return _fuse_mpo_mps(mpo[i], mps.AL[i], fusers[i], fusers[i + 1])
    end
    return changebonds(InfiniteMPS(As), SvdCut(; trunc = notrunc()))
end

"""
Fuse the left and right virtual legs of the product of MPO-MPS tensors
```
        ┌---A---┐
    1 --Fl  |  Fr-- 3   =>  A′[1 2; 3]
        └---O---┘
            |
            2
```
"""
function _fuse_mpo_mps(O::MPOTensor, A::MPSTensor, Fₗ, Fᵣ; allocator = DefaultAllocator())
    @plansor allocator = allocator A′[-1 -2; -3] := Fₗ[-1; 1 3] * A[1 2; 4] * O[3 -2; 2 5] * conj(Fᵣ[-3; 4 5])
    return A′ isa AbstractBlockTensorMap ? TensorMap(A′) : A′
end
"""
Fuse the left virtual legs of the product of MPO-MPS tensors
```
        ┌---A--- 3
    1 --Fl  |       =>  A′[1 2; 3 4]
        └---O--- 4
            |
            2
```
"""
function _fuse_mpo_mps_left(O::MPOTensor, A::MPSTensor, Fₗ; allocator = DefaultAllocator())
    @plansor allocator = allocator A′[-1 -2; -3 -4] := Fₗ[-1; 1 3] * A[1 2; -3] * O[3 -2; 2 -4]
    return A′
end
"""
Fuse the right virtual legs of the product of MPO-MPS tensors
```
    1 --A---┐
        |  Fr-- 3   =>  A′[1 2; 3 4]
    2 --O---┘
        |
        4
```
"""
function _fuse_mpo_mps_right(O::MPOTensor, A::MPSTensor, Fᵣ; allocator = DefaultAllocator())
    # the resulting tensor is partitioned across the new bond
    # `_transpose_front` of the right factor is again an MPS tensor
    @plansor allocator = allocator A′[-1 -2; -3 -4] := A[-1 1; 2] * O[-2 -4; 1 3] * Fᵣ[2 3; -3]
    return A′
end

function Base.:*(mpo::FiniteMPO{<:MPOTensor}, x::AbstractTensorMap)
    @assert length(mpo) > 1
    @assert numout(x) == length(mpo)
    L = removeunit(mpo[1], 1)
    M = Tuple(mpo[2:(end - 1)])
    R = removeunit(mpo[end], 4)
    y = _apply_finitempo(x, L, M, R)
    return convert(TensorMap, y)
end

# TODO: I think the fastest order is to start from both ends, and take the overlap at the
# largest virtual space cut, but it might be better to just multithread both sides and meet
# in the middle
function TensorKit.dot(
        bra::FiniteMPS{T}, mpo::FiniteMPO{<:MPOTensor}, ket::FiniteMPS{T}
    ) where {T}
    N = check_length(bra, mpo, ket)
    Nhalf = N ÷ 2
    # left half
    ρ_left = isomorphism(
        storagetype(T),
        left_virtualspace(bra, 1) ⊗ left_virtualspace(mpo, 1)',
        left_virtualspace(ket, 1)
    )
    T_left = TransferMatrix(ket.AL[1:Nhalf], mpo[1:Nhalf], bra.AL[1:Nhalf])
    ρ_left = ρ_left * T_left

    # right half
    ρ_right = isomorphism(
        storagetype(T),
        right_virtualspace(ket, N) ⊗ right_virtualspace(mpo, N),
        right_virtualspace(bra, N)
    )
    T_right = TransferMatrix(
        ket.AR[(Nhalf + 1):end], mpo[(Nhalf + 1):end],
        bra.AR[(Nhalf + 1):end]
    )
    ρ_right = T_right * ρ_right

    # center
    return @plansor ρ_left[3 4; 1] * ket.C[Nhalf][1; 5] * ρ_right[5 4; 2] *
        conj(bra.C[Nhalf][3; 2])
end
function TensorKit.dot(
        bra::InfiniteMPS, mpo::InfiniteMPO, ket::InfiniteMPS;
        ishermitian = false, krylovdim = 30, kwargs...
    )
    ρ₀ = allocate_GL(bra, mpo, ket, 1)
    randomize!(ρ₀)

    val, = fixedpoint(
        flip(TransferMatrix(ket.AL, parent(mpo), bra.AL)), ρ₀, :LM;
        ishermitian, krylovdim, kwargs...
    )
    return val
end

function TensorKit.dot(mpo₁::FiniteMPO{<:MPOTensor}, mpo₂::FiniteMPO{<:MPOTensor})
    length(mpo₁) == length(mpo₂) || throw(ArgumentError("dimension mismatch"))
    N = length(mpo₁)
    Nhalf = N ÷ 2
    # left half
    @plansor ρ_left[-1; -2] := conj(mpo₁[1][1 2; 3 -1]) * mpo₂[1][1 2; 3 -2]
    for i in 2:Nhalf
        @plansor ρ_left[-1; -2] := ρ_left[1; 2] * conj(mpo₁[i][1 3; 4 -1]) *
            mpo₂[i][2 3; 4 -2]
    end
    # right half
    @plansor ρ_right[-1; -2] := conj(mpo₁[N][-2 1; 2 3]) * mpo₂[N][-1 1; 2 3]
    for i in (N - 1):-1:(Nhalf + 1)
        @plansor ρ_right[-1; -2] := ρ_right[1; 2] * conj(mpo₁[i][-2 4; 3 2]) *
            mpo₂[i][-1 4; 3 1]
    end
    return @plansor ρ_left[1; 2] * ρ_right[2; 1]
end

function LinearAlgebra.tr(mpo::FiniteMPO)
    N = length(mpo)
    # @assert BraidingStyle(sectortype(mpo)) isa SymmetricBraiding
    Nhalf = N ÷ 2

    # left half
    @plansor ρ_left[(); -1] := removeunit(mpo[1], 1)[1; 1 -1]
    for i in 2:Nhalf
        @plansor tmp[-1; -2 -3] := ρ_left[(); 1] * mpo[i][1 -1; -2 -3]
        @plansor ρ_left[(); -1] := tmp[1; 1 -1]
        # @plansor ρ_left[-1; -2] := ρ_left[-1; 1] * mpo[i][1 2; 2 -2]
    end

    # right half
    @plansor ρ_right[-1; ()] := removeunit(mpo[N], 4)[-1 1; 1]
    for i in (N - 1):-1:(Nhalf + 1)
        @plansor tmp[-1 -2; -3] := mpo[i][-1 -2; -3 1] * ρ_right[1; ()]
        @plansor ρ_right[-1; ()] := tmp[-1 1; 1]
        # @plansor ρ_right[-1; -2] := mpo[i][-1 2; 2 1] * ρ_right[1]
    end

    return @plansor ρ_left[(); 1] * ρ_right[1; ()]
end
function LinearAlgebra.tr(mpo::InfiniteMPO; ishermitian = false, kwargs...)
    T = prod(parent(mpo)) do O
        @plansor Tᵢ[-1; -2] := O[-1 3; 1 2] * τ[1 2; -2 3]
    end
    v₀ = randn(scalartype(mpo), domain(T))
    val, = fixedpoint(Base.Fix1(*, T), v₀, :LM; kwargs...)
    return val
end

function Base.isapprox(
        mpo₁::MPO, mpo₂::MPO;
        atol::Real = 0, rtol::Real = atol > 0 ? 0 : √eps(real(scalartype(mpo₁)))
    )
    check_length(mpo₁, mpo₂)
    # computing ||mpo₁ - mpo₂|| without constructing mpo₁ - mpo₂
    # ||mpo₁ - mpo₂||² = ||mpo₁||² + ||mpo₂||² - 2 ⟨mpo₁, mpo₂⟩
    norm₁² = abs(dot(mpo₁, mpo₁))
    norm₂² = abs(dot(mpo₂, mpo₂))
    norm₁₂² = norm₁² + norm₂² - 2 * real(dot(mpo₁, mpo₂))

    # don't take square roots to avoid precision loss
    return norm₁₂² ≤ max(atol^2, rtol^2 * max(norm₁², norm₂²))
end

@doc """
    swap(mpo::FiniteMPO, i::Integer; inv::Bool = false, alg = Defaults.alg_svd(), trunc)
    swap!(mpo::FiniteMPO, i::Integer; inv::Bool = false, alg = Defaults.alg_svd(), trunc)

Compose the mpo with a swap gate applied to indices `i` and `i + 1`, effectively creating an
operator that acts on the Hilbert spaces with those factors swapped.
The keyword arguments `alg` and `trunc` can be used to control how the resulting tensor
is truncated again.
""" swap, swap!

swap(mpo::FiniteMPO, i::Integer; kwargs...) = swap!(copy(mpo), i; kwargs...)
function swap!(
        mpo::FiniteMPO{<:MPOTensor}, i::Integer;
        inv::Bool = false,
        alg = Defaults.alg_svd(), trunc = trunctol(; atol = eps(real(scalartype(mpo)))^(4 / 5))
    )
    O₁, O₂ = mpo[i], mpo[i + 1]

    if inv
        # `τ'` must not be the first tensor here (QuantumKitHub/TensorKit.jl#622)
        @plansor O₂₁[-1 -2 -3; -4 -5 -6] :=
            O₁[-2 4; 2 1] * O₂[1 5; 3 -5] * τ[2 3; -1 -4] * τ'[-3 -6; 4 5]
    else
        @plansor O₂₁[-1 -2 -3; -4 -5 -6] :=
            τ[-3 -6; 4 5] * O₁[-2 4; 2 1] * O₂[1 5; 3 -5] * τ'[2 3; -1 -4]
    end

    U, S, Vᴴ = svd_trunc!(O₂₁; alg, trunc = trunc)
    sqrtS = sqrt(S)
    @plansor mpo[i][-1 -2; -3 -4] := U[-3 -1 -2; 1] * sqrtS[1; -4]
    @plansor mpo[i + 1][-1 -2; -3 -4] := sqrtS[-1; 1] * Vᴴ[1; -3 -4 -2]
    return mpo
end

@doc """
    multiply_neighbours(mpo::FiniteMPO, i::Integer)
    multiply_neighbours!(mpo::FiniteMPO, i::Integer)

Construct the mpo of length `length(mpo) - 1` which is formed by multiplying the operators
on site `i` and `i + 1`.
""" multiply_neighbours, multiply_neighbours!

multiply_neighbours(mpo::FiniteMPO, i::Integer) = multiply_neighbours!(copy(mpo), i)
function multiply_neighbours!(mpo::FiniteMPO{<:MPOTensor}, i::Integer)
    1 <= i < length(mpo) || throw(BoundsError(mpo, i))
    O₁ = mpo[i]
    O₂ = popat!(parent(mpo), i + 1)
    @plansor mpo[i][-1 -2; -3 -4] := O₁[-1 -2; 1 2] * τ[1 2; 3 4] * O₂[3 4; -3 -4]
    return mpo
end
