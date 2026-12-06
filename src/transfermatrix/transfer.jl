# ------------------------------------------
# | transfers for (vector, tensor, tensor) |
# ------------------------------------------

# transfer of density matrix (with possible utility legs in its domain) by generic mps tensors

"""
    transfer_left(v, A, Ā)

apply a transfer matrix to the left.

```
 ┌─A─
-v │
 └─Ā─
```
"""
@generated function transfer_left(
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂},
        Abar::GenericMPSTensor{S, N₂};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:v, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, 2:(N₂ + 1), -(N₁ + 1))
    t_bot = tensorexpr(:Abar, (1, (3:(N₂ + 1))...), -1)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    return macroexpand(
        @__MODULE__, :(return @plansor backend = backend allocator = allocator $t_out := $t_in * $t_top * conj($t_bot))
    )
end

"""
    transfer_right(v, A, Ā)
    
apply a transfer matrix to the right.

```
─A─┐
 │ v-
─Ā─┘
```
"""
@generated function transfer_right(
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂},
        Abar::GenericMPSTensor{S, N₂};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:v, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, (-1, reverse(3:(N₂ + 1))...), 1)
    t_bot = tensorexpr(:Abar, (-(N₁ + 1), reverse(3:(N₂ + 1))...), 2)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    return macroexpand(
        @__MODULE__, :(return @plansor backend = backend allocator = allocator $t_out := $t_top * conj($t_bot) * $t_in)
    )
end

# transfer, but the upper A is an excited tensor
function transfer_left(v::MPSBondTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator t[-1; -2 -3] := v[1; 2] * A[2 3; -2 -3] * conj(Ab[1 3; -1])
end
function transfer_right(v::MPSBondTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator t[-1; -2 -3] := A[-1 3; -2 1] * v[1; 2] * conj(Ab[-3 3; 2])
end

# transfer, but the upper A is an excited tensor and there is an mpo leg being passed through
function transfer_left(v::MPSTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[1 3; 4] * A[4 5; -3 -4] * τ[3 2; 5 -2] * conj(Ab[1 2; -1])
end

function transfer_right(v::MPSTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 4; -3 5] * τ[-2 3; 4 2] * conj(Ab[-4 3; 1]) * v[5 2; 1]
end

# the transfer operation of a density matrix with a utility leg in its codomain is ill defined - how should one braid the utility leg?
# hence the checks - to make sure that this operation is uniquely defined
function transfer_left(v::MPSTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S}; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()) where {S}
    check_unambiguous_braiding(space(v, 2))
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] := v[1 2; 4] * A[4 5; -3] * τ[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right(v::MPSTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S}; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()) where {S}
    check_unambiguous_braiding(space(v, 2))
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 2; 1] * τ[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
end
# similar for Matrix Product Density Operators
function transfer_left(
        v::MPSTensor{S}, A::GenericMPSTensor{S, 3}, Ab::GenericMPSTensor{S, 3};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] ≔ v[1 3; 8] * A[8 7 6; -3] * τ[3 2; 7 5] * τ[5 4; 6 -2] *
        conj(Ab[1 2 4; -1])
end
function transfer_right(
        v::MPSTensor{S}, A::GenericMPSTensor{S, 3}, Ab::GenericMPSTensor{S, 3};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] ≔ A[-1 4 2; 1] * τ[-2 6; 4 5] * τ[5 7; 2 3] *
        conj(Ab[-3 6 7; 8]) * v[1 3; 8]
end

# the transfer operation with a utility leg in both the domain and codomain is also ill defined - only due to the codomain utility space
function transfer_left(v::MPOTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S}; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()) where {S}
    check_unambiguous_braiding(space(v, 2))
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[1 2; -3 4] * A[4 5; -4] * τ[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right(v::MPOTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S}; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()) where {S}
    check_unambiguous_braiding(space(v, 2))
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 2; 1] * τ[-2 4; 2 3] * conj(Ab[-4 4; 5]) * v[1 3; -3 5]
end

#transfer for 2 mpo tensors
function transfer_left(v::MPSBondTensor, A::MPOTensor, B::MPOTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator t[-1; -2] := v[1; 2] * A[2 3; 4 -2] * conj(B[1 3; 4 -1])
end
function transfer_right(v::MPSBondTensor, A::MPOTensor, B::MPOTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator t[-1; -2] := A[-1 3; 4 1] * conj(B[-2 3; 4 2]) * v[1; 2]
end

# ----------------------------------------------------
# | transfers for (vector, operator, tensor, tensor) |
# ----------------------------------------------------

transfer_left(v, ::Nothing, A, B; kwargs...) = transfer_left(v, A, B; kwargs...);
transfer_right(v, ::Nothing, A, B; kwargs...) = transfer_right(v, A, B; kwargs...);
#mpo transfer
function transfer_left(x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right(v::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator v[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
end

#mpo transfer, but with A an excitation-tensor
function transfer_left(v::MPSTensor, O::MPOTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := v[4 2; 1] * A[1 3; -3 -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
end
function transfer_right(v::MPSTensor, O::MPOTensor, A::MPOTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator t[-1 -2; -3 -4] := A[-1 4; -3 5] * O[-2 2; 4 3] * conj(Ab[-4 2; 1]) * v[5 3; 1]
end

#mpo transfer, with an excitation leg
function transfer_left(v::MPOTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator v[-1 -2; -3 -4] := v[4 2; -3 1] * A[1 3; -4] * O[2 5; 3 -2] * conj(Ab[4 5; -1])
end
function transfer_right(v::MPOTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor; backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator())
    return @plansor backend = backend allocator = allocator v[-1 -2; -3 -4] := A[-1 4; 5] * O[-2 2; 4 3] *
        conj(Ab[-4 2; 1]) * v[5 3; -3 1]
end

# density matrix transfer
# braid handedness dependent on MPO-to-MPS conversion
function transfer_left(
        x::MPSTensor, O::MPOTensor, A::GenericMPSTensor{<:Any, 3}, Ab::GenericMPSTensor{<:Any, 3};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    return @plansor backend = backend allocator = allocator y[-1 -2; -3] ≔ x[1 2; 6] * A[6 7 8; -3] * O[2 3; 7 5] * τ[5 4; 8 -2] *
        conj(Ab[1 3 4; -1])
end
function transfer_right(
        x::MPSTensor, O::MPOTensor, A::GenericMPSTensor{<:Any, 3}, Ab::GenericMPSTensor{<:Any, 3};
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    return @plansor backend = backend allocator = allocator y[-1 -2; -3] ≔ A[-1 4 2; 1] * O[-2 6; 4 5] * τ[5 7; 2 3] *
        conj(Ab[-3 6 7; 8]) * x[1 3; 8]
end

# ------------------------------------------------------------
# | in-place (accumulating) transfers: y ← β * y + α * T(x)  |
# ------------------------------------------------------------
# These mirror the index conventions of the out-of-place `transfer_left`/`transfer_right`
# exactly (same `@plansor` expressions), but write into a preallocated `y`. They allow
# accumulating the contributions of several MPO entries into a single destination, and
# filling preallocated scratch buffers, without creating garbage.

_iszero_scalar(β) = β isa Zero || iszero(β)

# `@_plansor_inplace backend allocator α β y[...] := rhs` expands to an overwrite (for `β = 0`,
# such that uninitialized memory in `y` is never read) or a rescale + accumulate otherwise.
macro _plansor_inplace(backend, allocator, α, β, ex)
    (ex isa Expr && ex.head in (:(:=), :(≔))) ||
        throw(ArgumentError("expected `y[...] := rhs`"))
    lhs, rhs = ex.args
    y = lhs.args[1]
    return esc(
        quote
            if $(GlobalRef(MPSKit, :_iszero_scalar))($β)
                @plansor backend = $backend allocator = $allocator $lhs = $α * $rhs
            else
                isone($β) || scale!($y, $β)
                @plansor backend = $backend allocator = $allocator $lhs += $α * $rhs
            end
            $y
        end
    )
end

"""
    transfer_left!(y, x, [O], A, Ā, α, β; backend, allocator) -> y
    transfer_right!(y, x, [O], A, Ā, α, β; backend, allocator) -> y

In-place versions of [`transfer_left`](@ref) and [`transfer_right`](@ref), computing
`y ← β * y + α * transfer(x, [O], A, Ā)`. For `β = 0` (or `Zero()`), `y` is overwritten.
"""
function transfer_left! end
function transfer_right! end

@generated function transfer_left!(
        y::AbstractTensorMap{<:Any, S, 1, N₁},
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂},
        Abar::GenericMPSTensor{S, N₂},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:y, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, 2:(N₂ + 1), -(N₁ + 1))
    t_bot = tensorexpr(:Abar, (1, (3:(N₂ + 1))...), -1)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    return macroexpand(
        @__MODULE__,
        :(return @_plansor_inplace backend allocator α β $t_out := $t_in * $t_top * conj($t_bot))
    )
end
@generated function transfer_right!(
        y::AbstractTensorMap{<:Any, S, 1, N₁},
        v::AbstractTensorMap{<:Any, S, 1, N₁},
        A::GenericMPSTensor{S, N₂},
        Abar::GenericMPSTensor{S, N₂},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S, N₁, N₂}
    t_out = tensorexpr(:y, -1, -(2:(N₁ + 1)))
    t_top = tensorexpr(:A, (-1, reverse(3:(N₂ + 1))...), 1)
    t_bot = tensorexpr(:Abar, (-(N₁ + 1), reverse(3:(N₂ + 1))...), 2)
    t_in = tensorexpr(:v, 1, (-(2:N₁)..., 2))
    return macroexpand(
        @__MODULE__,
        :(return @_plansor_inplace backend allocator α β $t_out := $t_top * conj($t_bot) * $t_in)
    )
end

# utility leg in the codomain, passed through by braiding
function transfer_left!(
        y::MPSTensor{S}, v::MPSTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    return @_plansor_inplace backend allocator α β y[-1 -2; -3] := v[1 2; 4] * A[4 5; -3] * τ[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right!(
        y::MPSTensor{S}, v::MPSTensor{S}, A::MPSTensor{S}, Ab::MPSTensor{S},
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    ) where {S}
    check_unambiguous_braiding(space(v, 2))
    return @_plansor_inplace backend allocator α β y[-1 -2; -3] := A[-1 2; 1] * τ[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
end

# signatures without a dedicated in-place contraction (e.g. tensors with several physical legs)
function transfer_left!(y, v, O, A, Ab, α::Number, β::Number; kwargs...)
    return _accumulate!(y, transfer_left(v, O, A, Ab; kwargs...), α, β)
end
function transfer_right!(y, v, O, A, Ab, α::Number, β::Number; kwargs...)
    return _accumulate!(y, transfer_right(v, O, A, Ab; kwargs...), α, β)
end
_accumulate!(y, x, α, β) = _iszero_scalar(β) ? scale!(y, x, α) : add!(y, x, α, β)

function transfer_left!(y, v, ::Nothing, A, Ab, α::Number, β::Number; kwargs...)
    return transfer_left!(y, v, A, Ab, α, β; kwargs...)
end
function transfer_right!(y, v, ::Nothing, A, Ab, α::Number, β::Number; kwargs...)
    return transfer_right!(y, v, A, Ab, α, β; kwargs...)
end

# mpo transfer (`O` may also be a `BraidingTensor`, representing an identity MPO entry)
function transfer_left!(
        y::MPSTensor, x::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    return @_plansor_inplace backend allocator α β y[-1 -2; -3] := x[1 2; 4] * A[4 5; -3] * O[2 3; 5 -2] * conj(Ab[1 3; -1])
end
function transfer_right!(
        y::MPSTensor, v::MPSTensor, O::MPOTensor, A::MPSTensor, Ab::MPSTensor,
        α::Number, β::Number;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    return @_plansor_inplace backend allocator α β y[-1 -2; -3] := A[-1 2; 1] * O[-2 4; 2 3] * conj(Ab[-3 4; 5]) * v[1 3; 5]
end

# Output space of the transfer of a vector with space `Vx`, for the (plain `TensorMap`)
# signatures that have an in-place implementation; `nothing` if there is none.
const _InplaceTransferMiddle = Union{Nothing, TensorMap, BraidingTensor}
function _transfer_left_space(Vx, O, A, Ab)
    _has_inplace_transfer(Vx, O, A, Ab) || return nothing
    Vout = O === nothing ? (numout(Vx) == 1 ? nothing : codomain(Vx)[2]) :
        right_virtualspace(O)'
    return isnothing(Vout) ? (right_virtualspace(Ab) ← right_virtualspace(A)) :
        (right_virtualspace(Ab) ⊗ Vout ← right_virtualspace(A))
end
function _transfer_right_space(Vx, O, A, Ab)
    _has_inplace_transfer(Vx, O, A, Ab) || return nothing
    Vout = O === nothing ? (numout(Vx) == 1 ? nothing : codomain(Vx)[2]) :
        left_virtualspace(O)
    return isnothing(Vout) ? (left_virtualspace(A) ← left_virtualspace(Ab)) :
        (left_virtualspace(A) ⊗ Vout ← left_virtualspace(Ab))
end
function _has_inplace_transfer(Vx, O, A, Ab)
    Vx isa HomSpace || return false
    (A isa TensorMap && Ab isa TensorMap) || return false
    (numout(A) == 2 && numin(A) == 1 && numout(Ab) == 2 && numin(Ab) == 1) || return false
    O isa _InplaceTransferMiddle || return false
    numin(Vx) == 1 || return false
    O === nothing && return numout(Vx) in (1, 2)
    return numout(O) == 2 && numin(O) == 2 && numout(Vx) == 2
end
