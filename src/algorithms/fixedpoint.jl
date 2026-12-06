# wrapper around KrylovKit.jl's eigsolve function

function fixedpoint(A, x₀, which::Symbol; kwargs...)
    alg = KrylovKit.eigselector(A, scalartype(x₀); kwargs...)
    return fixedpoint(A, x₀, which, alg)
end

"""
    fixedpoint(A, x₀, which::Symbol; kwargs...) -> val, vec, info
    fixedpoint(A, x₀, which::Symbol, alg) -> val, vec, info

Compute the fixed point of a given linear operator `A` with initial guess `x₀`.
The dominant eigenvector is assumed to be unique.
"""
function fixedpoint(A, x₀, which::Symbol, alg::Lanczos)
    vals, vecs, info = eigsolve(A, x₀, 1, which, alg)
    return vals[1], vecs[1], info
end
function fixedpoint(A, x₀, which::Symbol, alg::Arnoldi)
    TT, vecs, vals, info = schursolve(A, x₀, 1, which, alg)
    size(TT, 2) > 1 && TT[2, 1] != 0 && @warn "non-unique fixed point detected" _group = :mpskit_warning
    return vals[1], vecs[1], info
end

# Scratch-backed local solves
# ---------------------------
# A Krylov solve applies the effective operator many times, and every output is a tensor of the
# size of the vector it acts on. When a `BufferAllocator` is supplied, those outputs are carved
# out of it instead of the heap: the whole solve runs between a checkpoint and a reset of the
# buffer, and whatever the solver returns that still lives in the buffer is copied out before
# the reset.
#
# How much of the Krylov basis ends up in the buffer depends on the solver (KrylovKit 0.10.4).
# Lanczos orthogonalizes an output in place and reuses it as the next basis vector. Arnoldi, and
# GMRES which is built on it, instead push a rescaled copy, `push!(V, scale(r, 1 / β))`, which
# lives on the heap, so for them the buffer only serves the operator outputs themselves.

"""
    ScratchOutputOperator(op, allocator, limit)

Wraps the linear operator `op` such that its first `limit` outputs are allocated from
`allocator`, which is reset once the solve that uses the wrapper has finished. See
[`apply_into_scratch`](@ref).

The scratch space is only released as a whole, so `limit` bounds how much of it a solve that
restarts many times can claim; it is meant to cover the applications that build up one Krylov
subspace. Further outputs are regular allocations.
"""
struct ScratchOutputOperator{O, A}
    op::O
    allocator::A
    remaining::Base.RefValue{Int}
end
ScratchOutputOperator(op, allocator, limit::Int) =
    ScratchOutputOperator(op, allocator, Ref(limit))
function (S::ScratchOutputOperator)(x)
    S.remaining[] > 0 || return S.op(x)
    S.remaining[] -= 1
    return apply_into_scratch(S.op, x, S.allocator)
end
(S::ScratchOutputOperator)(x, t::Number) = S(x)

# the number of applications that build up a Krylov subspace of `alg`, plus the initial residual
scratch_outputs(alg) = hasproperty(alg, :krylovdim) ? alg.krylovdim + 2 : Defaults.krylovdim + 2

"""
    apply_into_scratch(op, x, allocator)

Apply `op` to `x`, allocating the result from `allocator` as a temporary when `op` supports
this. The result may therefore only be used until `allocator` is reset. The fallback simply
calls `op(x)`.
"""
apply_into_scratch(op, x, allocator) = op(x)

"""
    fixedpoint(A, x₀, which::Symbol, alg, scratch) -> val, vec, info

Variant of `fixedpoint` that serves the outputs of `A` from the scratch allocator `scratch`.
With `Lanczos` these outputs become the Krylov basis vectors, whereas `Arnoldi` keeps heap
copies of them as its basis. Only a `TensorOperations.BufferAllocator` is used this way; any
other allocator falls back on the plain solve. The returned vectors never refer to the scratch
space.
"""
fixedpoint(A, x₀, which::Symbol, alg, scratch) = fixedpoint(A, x₀, which, alg)
function fixedpoint(A, x₀, which::Symbol, alg, scratch::BufferAllocator)
    return with_scratch(scratch) do
        fixedpoint(ScratchOutputOperator(A, scratch, scratch_outputs(alg)), x₀, which, alg)
    end
end

"""
    linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch) -> x, info

Variant of `KrylovKit.linsolve` that serves the outputs of `A` from the scratch allocator
`scratch`, in the same way as [`fixedpoint`](@ref) does. Note that `GMRES` keeps heap copies of
these outputs as its Krylov basis.
"""
linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch) = linsolve(A, b, x₀, alg, a₀, a₁)
function linsolve_scratch(A, b, x₀, alg, a₀, a₁, scratch::BufferAllocator)
    return with_scratch(scratch) do
        linsolve(ScratchOutputOperator(A, scratch, scratch_outputs(alg)), b, x₀, alg, a₀, a₁)
    end
end

# `f(t′)` for a temporary copy `t′` of `t`, which lives in `allocator` if that is a buffer
with_scratch_copy(f, t, allocator) = f(copy(t))
function with_scratch_copy(f, t::TensorMap, allocator::BufferAllocator)
    cp = allocator_checkpoint!(allocator)
    try
        t′ = TensorOperations.tensoralloc(typeof(t), space(t), Val(true), allocator)
        return f(copy!(t′, t))
    finally
        allocator_reset!(allocator, cp)
    end
end

"""
    with_scratch(f, allocator)

Run `f()` between a checkpoint and a reset of `allocator`, copying anything in the result that
still refers to the scratch space of `allocator` out of it first.
"""
with_scratch(f, allocator) = f()
function with_scratch(f, allocator::BufferAllocator)
    cp = allocator_checkpoint!(allocator)
    result = try
        detach_scratch(f(), allocator)
    finally
        allocator_reset!(allocator, cp)
    end
    return result
end

# copy anything that refers to the buffer's memory out of it
detach_scratch(x, ::BufferAllocator) = x
detach_scratch(x::Tuple, buffer::BufferAllocator) = map(y -> detach_scratch(y, buffer), x)
detach_scratch(x::AbstractVector, buffer::BufferAllocator) =
    any(y -> detach_scratch(y, buffer) !== y, x) ? map(y -> detach_scratch(y, buffer), x) : x
detach_scratch(x::Number, ::BufferAllocator) = x
function detach_scratch(t::TensorMap, buffer::BufferAllocator)
    return in_scratch(t.data, buffer) ? copy(t) : t
end
function detach_scratch(info::KrylovKit.ConvergenceInfo, buffer::BufferAllocator)
    residual = detach_scratch(info.residual, buffer)
    residual === info.residual && return info
    return KrylovKit.ConvergenceInfo(
        info.converged, residual, info.normres, info.numiter, info.numops
    )
end

function in_scratch(data::DenseArray, buffer::BufferAllocator)
    isempty(data) && return false
    lo = UInt(pointer(buffer.buffer))
    hi = lo + UInt(length(buffer))
    p = UInt(pointer(data))
    return lo ≤ p < hi
end
in_scratch(data, ::BufferAllocator) = false
