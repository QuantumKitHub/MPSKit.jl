"""
    struct MPODerivativeOperator{L, O <: Tuple, R, B, A}

Effective local operator obtained from taking the partial derivative of an MPS-MPO-MPS sandwich.

The `backend` and `allocator` fields are the ones used by the application of the operator. They
default to `DefaultBackend()` and `DefaultAllocator()`, i.e. this operator does not hold on to
any scratch space of its own unless it is explicitly given some.
"""
struct MPODerivativeOperator{L, O <: Tuple, R, B <: AbstractBackend, A} <: DerivativeOperator
    leftenv::L
    operators::O
    rightenv::R
    backend::B
    allocator::A
end

Base.length(H::MPODerivativeOperator) = length(H.operators)

const MPO_C_Hamiltonian{L, R, B, A} = MPODerivativeOperator{L, Tuple{}, R, B, A}
MPO_C_Hamiltonian(
    GL, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
) = MPODerivativeOperator(GL, (), GR, backend, allocator)

const MPO_AC_Hamiltonian{L, O, R, B, A} = MPODerivativeOperator{L, Tuple{O}, R, B, A}
MPO_AC_Hamiltonian(
    GL, O, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
) = MPODerivativeOperator(GL, (O,), GR, backend, allocator)

const MPO_AC2_Hamiltonian{L, O₁, O₂, R, B, A} = MPODerivativeOperator{L, Tuple{O₁, O₂}, R, B, A}
MPO_AC2_Hamiltonian(
    GL, O1, O2, GR, backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
) = MPODerivativeOperator(GL, (O1, O2), GR, backend, allocator)

# Constructors
# ------------
function C_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Bool = true,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    GL = leftenv(envs, site + 1, below; backend, allocator)
    GR = rightenv(envs, site, below; backend, allocator)
    H_C = MPO_C_Hamiltonian(GL, GR, backend, allocator)
    return prepare ? prepare_operator!!(H_C) : H_C
end
function AC_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Bool = true,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    prepare && operator isa Union{FiniteMPO, InfiniteMPO} && has_halves(envs) &&
        return hamiltonian_from_halves(Val(1), site, below, envs, backend, allocator)
    O = isnothing(operator) ? nothing : operator[site]
    GL = leftenv(envs, site, below; backend, allocator)
    GR = rightenv(envs, site, below; backend, allocator)
    H_AC = MPO_AC_Hamiltonian(GL, O, GR, backend, allocator)
    return prepare ? prepare_operator!!(H_AC) : H_AC
end
function AC2_hamiltonian(
        site::Int, below, operator, above, envs; prepare::Bool = true,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    prepare && operator isa Union{FiniteMPO, InfiniteMPO} && has_halves(envs) &&
        return hamiltonian_from_halves(Val(2), site, below, envs, backend, allocator)
    O1, O2 = isnothing(operator) ? (nothing, nothing) : (operator[site], operator[site + 1])
    GL = leftenv(envs, site, below; backend, allocator)
    GR = rightenv(envs, site + 1, below; backend, allocator)
    H_AC2 = MPO_AC2_Hamiltonian(GL, O1, O2, GR, backend, allocator)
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
    backend, allocator = h.backend, h.allocator
    @plansor backend = backend allocator = allocator begin
        y[-1; -2] ≔ h.leftenv[-1 3; 1] * x[1; 2] * h.rightenv[2 3; -2]
    end
    return y isa AbstractBlockTensorMap ? only(y) : y
end

function (h::MPO_AC_Hamiltonian{<:MPSTensor, <:MPOTensor, <:MPSTensor})(x::MPSTensor)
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

# `out` is either `nothing`, to allocate the output on the heap, or the allocator to take the
# output from as a temporary (see `apply_into_scratch`). The output is allocated before the
# checkpoint of the scratch space, so that the reset below leaves it intact even when `out`
# and `H.allocator` are the same buffer.
(H::PrecomputedCDerivative)(x::MPSBondTensor) = _precomputed_apply(H, x, nothing)
(H::PrecomputedACDerivative)(x::MPSTensor) = _precomputed_apply(H, x, nothing)
(H::PrecomputedAC2Derivative)(x::MPOTensor) = _precomputed_apply(H, x, nothing)
apply_into_scratch(H::PrecomputedCDerivative, x::MPSBondTensor, out) = _precomputed_apply(H, x, out)
apply_into_scratch(H::PrecomputedACDerivative, x::MPSTensor, out) = _precomputed_apply(H, x, out)
apply_into_scratch(H::PrecomputedAC2Derivative, x::MPOTensor, out) = _precomputed_apply(H, x, out)

function _precomputed_apply(H::PrecomputedCDerivative, x::MPSBondTensor, out)
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv
    TC = TensorOperations.promote_contract(scalartype(x), scalartype(H))

    LxR = if isnothing(out)
        nothing
    else
        TT = tensormaptype(spacetype(L), numout(L), numin(R), TensorKit.similarstoragetype(L, TC))
        TensorOperations.tensoralloc(TT, codomain(L) ← domain(R), Val(true), out)
    end

    cp = allocator_checkpoint!(allocator)
    xR = TensorOperations.tensoralloc_contract(
        TC, x, ((1,), (2,)), false, R, ((1,), (3, 2)), false, ((1, 3), (2,)), Val(true), allocator
    )
    mul_front!(xR, x, R, One(), Zero(), backend, allocator)
    LxR = isnothing(LxR) ? L * xR : mul!(LxR, L, xR)

    TensorOperations.tensorfree!(xR, allocator)
    allocator_reset!(allocator, cp)

    return LxR
end
function _precomputed_apply(H::PrecomputedACDerivative, x::MPSTensor, out)
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv

    L_fused = fuse_legs(L, 2, 1)
    x_fused = fuse_legs(x, 2, 1)
    LxR_fused = _precomputed_apply(PrecomputedDerivative(L_fused, R, backend, allocator), x_fused, out)

    return TensorMap{scalartype(LxR_fused)}(LxR_fused.data, codomain(L) ← domain(R))
end
function _precomputed_apply(H::PrecomputedAC2Derivative, x::MPOTensor, out)
    backend, allocator = H.backend, H.allocator
    L, R = H.leftenv, H.rightenv

    L_fused = fuse_legs(L, 2, 1)
    x_fused = fuse_legs(x, 2, 2)
    R_fused = fuse_legs(R, 1, 2)
    LxR_fused = _precomputed_apply(PrecomputedDerivative(L_fused, R_fused, backend, allocator), x_fused, out)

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
