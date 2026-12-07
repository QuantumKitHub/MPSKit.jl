"""
    expectation_value(ψ, O, [environments]) -> val
    expectation_value(ψ, inds => O) -> val
    expectation_value(ψ, (mpo, site => O), [environments]) -> val

Compute the expectation value of an operator `O` on a state `ψ`, normalized by `⟨ψ|ψ⟩`.
Optionally, it is possible to make the computations more efficient by also passing in
previously calculated `environments`.

In general, the operator `O` may consist of an arbitrary MPO `O <: AbstractMPO` that acts
on all sites, a local operator `O = inds => operator` acting on a subset of sites, or a local MPO tensor
acting on a site within a network whose environment is determined by another MPO `mpo`.
In the second case, `inds` is a tuple of indices that specify the sites on which the operator
acts, while the operator is either a `AbstractTensorMap` or a `FiniteMPO`. In the latter case,
the operator is a `AbstractTensorMap` that acts on the physical space of a single site.

# Arguments

- `ψ::AbstractMPS`: the state on which to compute the expectation value
- `O::Union{AbstractMPO, Pair, AbstractTensorMap}`: the operator to compute the expectation value of.
    This can either be an `AbstractMPO`, a pair of indices and local operator, or a local MPO tensor
    represented as a `AbstractTensorMap`.
- `environments::AbstractMPSEnvironments`: the environments to use for the calculation. If not given, they will be calculated.
    Depending on the type of `O`, these will be the environments of the operator `O` or the MPO `mpo`.

# Returns

- `val::Number`: the (normalized) expectation value `⟨ψ|O|ψ⟩ / ⟨ψ|ψ⟩`.

!!! note "Finite Hamiltonians without environments"
    For a [`FiniteMPS`](@ref) and a `FiniteMPOHamiltonian`, or a `LinearCombination` or `LazySum`
    thereof, leaving out `environments` is also lighter on memory: only the environment that is
    currently needed is kept, instead of those at all sites. This case accepts the keywords
    `backend` and `allocator` for the tensor contractions of a single `FiniteMPOHamiltonian`.

!!! note "Infinite operators"
    For an infinite state and an infinite operator (e.g. an `InfiniteMPOHamiltonian`), the
    return value is the total over one unit cell; divide by `length(ψ)` to obtain a
    per-site value.

!!! note "Multiline operators"
    There is no method for a `MultilineMPS` `ψ` with a `MultilineMPO` `O`; use
    [`leading_eigenvalue`](@ref) instead.

    The lines of `ψ` are not independent states. Line `i + 1` is the boundary obtained by
    applying row `i` of `O` to line `i`, i.e. `O[i] * ψ[i] ∝ ψ[i + 1]`. Contracting row `i`
    therefore gives `⟨ψ[i + 1]|O[i]|ψ[i]⟩`, with a different state as bra and ket. This
    number is a factor of the eigenvalue of the transfer operator, not an expectation value
    `⟨ϕ|O|ϕ⟩` of any state `ϕ`.

    An expectation value in a two-dimensional network needs the boundaries on both sides
    of the operator: the fixed point from above, and a second [`leading_boundary`](@ref) run
    for the fixed point from below, contracted together through mixed environments.
    This is not implemented.

    For a single-line `InfiniteMPS` and `InfiniteMPO`, bra and ket are the same state.
    The eigenvalue and the expectation value then coincide, which is why this method
    returns the dominant eigenvalue for that pair.

# Examples

```jldoctest
julia> ψ = FiniteMPS(ones(Float64, (ℂ^2)^4));

julia> S_x = TensorMap(Float64[0 1; 1 0], ℂ^2, ℂ^2);

julia> round(expectation_value(ψ, 2 => S_x))
1.0

julia> round(expectation_value(ψ, (2, 3) => S_x ⊗ S_x))
1.0
```
"""
function expectation_value end

# Local operators
# ---------------
function expectation_value(ψ::AbstractMPS, (inds, O)::Pair)
    @boundscheck foreach(Base.Fix1(Base.checkbounds, ψ), inds)

    # special cases that can be handled more efficiently
    if length(inds) == 1
        return local_expectation_value1(ψ, inds[1], O)
    elseif length(inds) == 2 && eltype(inds) <: Integer && inds[1] + 1 == inds[2]
        return local_expectation_value2(ψ, inds[1], O)
    end

    # generic case: convert to MPO and write as Vl * T^N * Vr
    sites, local_mpo = instantiate_operator(ψ, inds => O)

    # left side
    Vl = insertrightunit(l_LL(ψ, sites[1]), 1; dual = true)

    # middle
    M = foldl(zip(sites, local_mpo); init = Vl) do v, (site, o)
        if o isa Number
            return scale!(v * TransferMatrix(ψ.AL[site], ψ.AL[site]), o)
        else
            return v * TransferMatrix(ψ.AL[site], o, ψ.AL[site])
        end
    end

    # right side
    E = @plansor removeunit(M, 2)[1; 2] * ψ.C[sites[end]][2; 3] * conj(ψ.C[sites[end]][1; 3])
    return E / norm(ψ)^2
end

function local_expectation_value1(ψ::AbstractMPS, site, O)
    E = contract_mpo_expval1(ψ.AC[site], O, ψ.AC[site])
    return E / norm(ψ)^2
end
function local_expectation_value2(ψ::AbstractMPS, site, O)
    AC = ψ.AC[site]
    AR = ψ.AR[site + 1]
    E = contract_mpo_expval2(AC, AR, O, AC, AR)
    return E / norm(ψ)^2
end

# MPOHamiltonian
# --------------
function contract_mpo_expval(
        AC::MPSTensor, GL::MPSTensor, O::MPOTensor, GR::MPSTensor, ACbar::MPSTensor = AC
    )
    return @plansor GL[1 2; 3] * AC[3 7; 5] * GR[5 8; 6] * O[2 4; 7 8] * conj(ACbar[1 4; 6])
end
# generic fallback
function contract_mpo_expval(AC, GL, O, GR, ACbar = AC)
    return dot(ACbar, MPO_AC_Hamiltonian(GL, O, GR) * AC)
end

function contract_mpo_expval1(AC::MPSTensor, O::AbstractTensorMap, ACbar::MPSTensor = AC)
    numin(O) == numout(O) == 1 || throw(ArgumentError("O is not a single-site operator"))
    return @plansor conj(ACbar[2 3; 4]) * O[3; 1] * AC[2 1; 4]
end
function contract_mpo_expval1(
        AC::GenericMPSTensor{S, 3}, O::AbstractTensorMap{<:Any, S},
        ACbar::GenericMPSTensor{S, 3} = AC
    ) where {S}
    numin(O) == numout(O) == 1 || throw(ArgumentError("O is not a single-site operator"))
    return @plansor conj(ACbar[2 3 4; 5]) * O[3; 1] * AC[2 1 4; 5]
end

function contract_mpo_expval2(
        A1::MPSTensor, A2::MPSTensor, O::AbstractTensorMap,
        A1bar::MPSTensor = A1, A2bar::MPSTensor = A2
    )
    numin(O) == numout(O) == 2 || throw(ArgumentError("O is not a two-site operator"))
    return @plansor conj(A1bar[4 5; 6]) * conj(A2bar[6 7; 8]) * O[5 7; 2 3] * A1[4 2; 1] *
        A2[1 3; 8]
end
# the ancilla braid needs to be inverted due to handedness of converting MPO to MPS
function contract_mpo_expval2(
        A1::GenericMPSTensor{S, 3}, A2::GenericMPSTensor{S, 3},
        O::AbstractTensorMap{<:Any, S},
        A1bar::GenericMPSTensor{S, 3} = A1, A2bar::GenericMPSTensor{S, 3} = A2
    ) where {S}
    numin(O) == numout(O) == 2 || throw(ArgumentError("O is not a two-site operator"))
    return @plansor conj(A1bar[8 3 4; 11]) * conj(A2bar[11 12 13; 14]) * τ'[9 6; 1 2] *
        τ[3 4; 9 10] * A1[8 1 2; 5] * A2[5 7 13; 14] * O[10 12; 6 7]
end

function expectation_value(
        ψ::FiniteMPS, H::FiniteMPOHamiltonian, envs::AbstractMPSEnvironments
    )
    return dot(ψ, H, ψ, envs) / norm(ψ)^2
end
function expectation_value(
        ψ::FiniteMPS, H::FiniteMPOHamiltonian;
        backend::AbstractBackend = Defaults.backend(),
        allocator = default_allocator(ψ, SerialScheduler())
    )
    E = _streaming_expval(ψ, H; backend, allocator)
    return E / norm(ψ)^2
end

# `⟨ψ|H|ψ⟩`, contracted at the first site, as `dot` does with freshly constructed environments.
# The right environments are only needed one after the other, so none of them are stored.
function _streaming_expval(ψ::FiniteMPS, H::FiniteMPOHamiltonian; backend, allocator)
    AC = ψ.AC[1] # first, as this moves the gauge center all the way to the left
    GR = finite_rightstart(ψ, H, ψ)
    for site in length(ψ):-1:2
        AR = ψ.AR[site]
        GR = TransferMatrix(AR, H[site], AR; backend, allocator) * GR
    end
    return contract_mpo_expval(AC, finite_leftstart(ψ, H, ψ), H[1], GR, AC)
end

function expectation_value(
        ψ::WindowMPS, H::WindowMPOHamiltonian,
        envs::AbstractMPSEnvironments = environments(ψ, H; storage = MemoryStorage())
    )
    return dot(ψ, H, ψ, envs) / norm(ψ)^2
end

function expectation_value(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian,
        envs::AbstractMPSEnvironments = environments(ψ, H, ψ; storage = MemoryStorage())
    )
    T = TensorOperations.promote_contract(scalartype(ψ), scalartype(H))
    s = zero(T)
    for site in 1:length(ψ)
        s += contract_mpo_expval(
            ψ.AC[site], envs.GLs[site], H[site][:, 1, 1, end], envs.GRs[site][end]
        )::T
    end
    return s
end

# MPO tensor
#-----------
function expectation_value(
        ψ::InfiniteMPS, mpo_pair::Tuple{InfiniteMPO, Pair{Int, <:MPOTensor}},
        envs::AbstractMPSEnvironments = environments(ψ, first(mpo_pair), ψ; storage = MemoryStorage())
    )
    O_mpo, (site, O) = mpo_pair
    return contract_mpo_expval(ψ.AC[site], envs.GLs[site], O, envs.GRs[site]) /
        expectation_value(ψ, O_mpo, envs)
end

# DenseMPO
# --------
function expectation_value(ψ::FiniteMPS, mpo::FiniteMPO)
    return dot(ψ, mpo, ψ) / norm(ψ)^2
end
function expectation_value(ψ::FiniteQP, mpo::FiniteMPO)
    return expectation_value(convert(FiniteMPS, ψ), mpo)
end
function expectation_value(ψ::InfiniteMPS, mpo::InfiniteMPO, envs...)
    return leading_eigenvalue(ψ, mpo, envs...)
end
# fallback
function expectation_value(ψ::AbstractMPS, mpo::AbstractMPO, envs...)
    return dot(ψ, mpo, ψ) / dot(ψ, ψ)
end

# Dominant eigenvalues
# --------------------
"""
    leading_eigenvalue(ψ, O, [environments]) -> λ

Eigenvalue of the transfer operator `O` for the boundary MPS `ψ`, accumulated over one unit
cell of the network. See the manual at [One fixed point, many lines](@ref) on how to
interpret the role of the lines in a `MultilineMPS` and how the eigenvalue is
accumulated over them.

# Arguments

- `ψ::Union{InfiniteMPS, MultilineMPS}`: the boundary MPS
- `O::Union{InfiniteMPO, MultilineMPO}`: the transfer operator
- `environments`: the environments to use, calculated if not given

# Returns

- `λ::Number`: the eigenvalue for one unit cell. Complex in general, since a transfer
    operator need not be Hermitian.

!!! note "This is not an expectation value"
    For a [`MultilineMPO`](@ref) with more than one row this is not an overlap. The
    contraction pairs row `i` of the operator with line `i` of `ψ` as the ket and line
    `i + 1` as the bra, so no `⟨ϕ|O|ϕ⟩` is computed anywhere.
    A genuine expectation value of a two-dimensional operator additionally requires the
    fixed point on the other side of the network, which is a separate
    [`leading_boundary`](@ref) run, contracted through mixed environments.

    For a single line the bra and the ket coincide and the two notions agree, which is why
    [`expectation_value`](@ref) forwards here for `InfiniteMPS`/`InfiniteMPO`.

# See also

[`leading_boundary`](@ref), [`expectation_value`](@ref)
"""
function leading_eigenvalue(ψ::InfiniteMPS, O::InfiniteMPO)
    return leading_eigenvalue(convert(MultilineMPS, ψ), convert(MultilineMPO, O))
end
function leading_eigenvalue(ψ::InfiniteMPS, O::InfiniteMPO, envs::AbstractMPSEnvironments)
    return leading_eigenvalue(
        convert(MultilineMPS, ψ), convert(MultilineMPO, O), convert(MultilineEnvironments, envs)
    )
end
function leading_eigenvalue(
        ψ::InfiniteMultilineMPS, O::InfiniteMultilineMPO,
        envs::MultilineEnvironments = environments(ψ, O, ψ; storage = MemoryStorage())
    )
    #TODO: a true overlap needs the top and bottom fixed points with mixed environments
    return prod(product(1:length(ψ), 1:width(ψ))) do (i, j)
        GL = envs[i].GLs[j]
        GR = envs[i].GRs[j]
        return contract_mpo_expval(ψ.AC[i, j], GL, O[i, j], GR, ψ.AC[i + 1, j])
    end
end

# Lazy operators
# --------------
function expectation_value(ψ, op::UntimedOperator, args...)
    return op.f * expectation_value(ψ, op.op, args...)
end

function expectation_value(ψ, ops::LazySum)
    return sum(op -> expectation_value(ψ, op), ops.ops)
end
function expectation_value(ψ, ops::LazySum, envs::MultipleEnvironments)
    return sum(((op, env),) -> expectation_value(ψ, op, env), zip(ops.ops, envs))
end

# for now we also have LinearCombination
# the summands of a finite state are evaluated one by one, without keeping their environments
function expectation_value(ψ::FiniteMPS, H::LinearCombination)
    return sum(((c, op),) -> c * expectation_value(ψ, op), zip(H.coeffs, H.opps))
end
function expectation_value(ψ, H::LinearCombination, envs::LazyLincoCache = environments(ψ, H; storage = MemoryStorage()))
    return sum(
        ((c, op, env),) -> c * expectation_value(ψ, op, env),
        zip(H.coeffs, H.opps, envs.envs)
    )
end

# ProjectionOperator
# ------------------
function expectation_value(
        ψ::FiniteMPS, O::ProjectionOperator,
        envs::FiniteEnvironments = environments(ψ, O, ψ; storage = MemoryStorage())
    )
    ens = zeros(scalartype(ψ), length(ψ))
    for i in 1:length(ψ)
        ens[i] = dot(ψ.AC[i], AC_projection(i, ψ, O, ψ, envs))
    end
    n = norm(ψ.AC[end])^2
    return sum(ens) / (n * length(ψ))
end

# Density matrices
# ----------------
function expectation_value(ρ::FiniteMPO, args...)
    return expectation_value(convert(FiniteMPS, ρ), args...)
end
function expectation_value(ρ::InfiniteMPO, args...)
    return expectation_value(convert(InfiniteMPS, ρ), args...)
end
