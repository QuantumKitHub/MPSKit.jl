"""
$(TYPEDEF)

MPO representation of a Hamiltonian.
This is a specific form of an [`AbstractMPO`](@ref), where all the sites are represented by an
upper triangular block matrix of the following form:

```math
\\begin{pmatrix}
1 & C & D \\\\
0 & A & B \\\\
0 & 0 & 1
\\end{pmatrix}
```

where `A`, `B`, `C`, and `D` are `MPOTensor`s, or (sparse) blocks thereof.

# Constructors

The finite and infinite variants, [`FiniteMPOHamiltonian`](@ref) and
[`InfiniteMPOHamiltonian`](@ref), are constructed from a lattice of physical spaces together
with a set of `inds => operator` pairs describing the local terms:

    FiniteMPOHamiltonian(lattice::AbstractArray{<:VectorSpace}, local_operators...)
    InfiniteMPOHamiltonian(lattice::AbstractArray{<:VectorSpace}, local_operators...)

# Properties

- `A`: bulk block of interacting operators at each site
- `B`: operators that finish an interaction
- `C`: operators that start an interaction
- `D`: on-site terms

# Examples

A nearest-neighbour term is a two-element index tuple `(i, i + 1) => O₁₂`; an on-site term
is a one-element tuple `(i,) => O`. For the finite variant the lattice lists every site; for
the infinite variant it is a single unit cell and indices wrap around it periodically.

```jldoctest
julia> X = TensorMap(Float64[0 1; 1 0], ℂ^2, ℂ^2);

julia> Hf = FiniteMPOHamiltonian(fill(ℂ^2, 3), ((i, i + 1) => X ⊗ X for i in 1:2));

julia> Hf isa FiniteMPOHamiltonian, length(Hf)
(true, 3)

julia> Hi = InfiniteMPOHamiltonian(fill(ℂ^2, 1), (1, 2) => X ⊗ X, (1,) => X);

julia> Hi isa InfiniteMPOHamiltonian, length(Hi)
(true, 1)
```

# See also

[`instantiate_operator`](@ref) is responsible for instantiating the local operators in a form
that is compatible with this constructor.
"""
struct MPOHamiltonian{TO <: JordanMPOTensor, V <: AbstractVector{TO}} <: AbstractMPO{TO}
    W::V
end
OperatorStyle(::Type{<:MPOHamiltonian}) = HamiltonianStyle()
TensorKit.storagetype(::Type{MPOHamiltonian{O, V}}) where {O, V} = storagetype(O)

const FiniteMPOHamiltonian{O <: MPOTensor} = MPOHamiltonian{O, Vector{O}}
Base.isfinite(::Type{<:FiniteMPOHamiltonian}) = true
GeometryStyle(::Type{<:FiniteMPOHamiltonian}) = FiniteChainStyle()

function FiniteMPOHamiltonian(Ws::AbstractVector{O}) where {O <: MPOTensor}
    for i in eachindex(Ws)[1:(end - 1)]
        right_virtualspace(Ws[i]) == left_virtualspace(Ws[i + 1]) ||
            throw(ArgumentError("The virtual spaces of the MPO tensors at site $i do not match."))
    end
    return FiniteMPOHamiltonian{O}(Ws)
end

const InfiniteMPOHamiltonian{O <: MPOTensor} = MPOHamiltonian{O, PeriodicVector{O}}
Base.isfinite(::Type{<:InfiniteMPOHamiltonian}) = false
GeometryStyle(::Type{<:InfiniteMPOHamiltonian}) = InfiniteChainStyle()

function InfiniteMPOHamiltonian(Ws::AbstractVector{O}) where {O <: MPOTensor}
    for i in eachindex(Ws)
        right_virtualspace(Ws[i]) == left_virtualspace(Ws[mod1(i + 1, end)]) ||
            throw(ArgumentError("The virtual spaces of the MPO tensors at site $i do not match."))
    end
    return InfiniteMPOHamiltonian{O}(Ws)
end

"""
    FiniteMPOHamiltonian(Ws::Vector{<:AbstractMatrix})

Create a `FiniteMPOHamiltonian` from a vector of matrices, such that `Ws[i][j, k]` represents
the operator at site `i`, left level `j` and right level `k`.
Here, the entries can be either `MPOTensor`, `Missing` or `Number`.
"""
function FiniteMPOHamiltonian(Ws::Vector{<:AbstractMatrix})
    T = promote_type(_split_mpoham_types.(Ws)...)
    W = jordanmpotensortype(T)
    return FiniteMPOHamiltonian{W}(Ws)
end
function FiniteMPOHamiltonian{O}(W_mats::Vector{<:AbstractMatrix}) where {O <: JordanMPOTensor}
    T = scalartype(O)
    L = length(W_mats)
    # initialize sumspaces
    S = spacetype(O)
    Vspaces = Vector{SumSpace{S}}(undef, L + 1)
    Pspaces = Vector{S}(undef, L)

    # left end
    nlvls = size(W_mats[1], 1)
    @assert nlvls == 1 "left boundary should have a single level"
    tm = _find_first_mpotensor(W_mats)
    sp = left_virtualspace(tm)
    _rightunit = rightunitspace(sp)
    @assert _rightunit == leftunitspace(sp) "only diagonal hamiltonians allowed"

    Vspaces[1] = SumSpace(_rightunit)
    # right end
    nlvls = size(W_mats[end], 2)
    @assert nlvls == 1 "right boundary should have a single level"
    Vspaces[end] = SumSpace(_rightunit)

    # start filling spaces
    # note that we assume that the FSA does not contain "dead ends", as this would mess with the
    # ability to deduce spaces
    for (site, W_mat) in enumerate(W_mats)
        # physical space
        operator_id = findfirst(x -> x isa MPOTensor, W_mat)
        @assert !isnothing(operator_id) "could not determine physical space at site $site"
        Pspaces[site] = physicalspace(W_mat[operator_id])

        Vs_left = Vspaces[site]
        if site == L
            Vs_right = Vspaces[site + 1]
        else
            # start by assuming trivial spaces everywhere -- replace everything that we know
            # assume spacecheck errors will happen when filling the BlockTensors
            nlvls = size(W_mat, 2)
            Vs_right = SumSpace(fill(_rightunit, nlvls))
        end

        for I in eachindex(IndexCartesian(), W_mat)
            Welem = W_mat[I]
            ismissing(Welem) && continue
            row, col = I.I
            if Welem isa MPOTensor
                V_left = left_virtualspace(Welem)
                @assert Vs_left[row] == V_left "incompatible space between sites $(site - 1) and $site at level $row"
                V_right = right_virtualspace(Welem)
                Vs_right[col] = V_right
            elseif !iszero(Welem) # Welem isa Number
                V_left = V_right = Vs_left[row]
                Vs_right[col] = V_right
            end
        end

        Vspaces[site + 1] = Vs_right
    end

    # instantiate tensors
    Ws = map(enumerate(W_mats)) do (site, W_mat)
        W = jordanmpotensortype(S, T)(
            undef,
            Vspaces[site] ⊗ Pspaces[site] ← Pspaces[site] ⊗ Vspaces[site + 1]
        )
        for (I, v) in enumerate(W_mat)
            ismissing(v) && continue
            if v isa MPOTensor
                W[I] = v
            elseif !iszero(v)
                τ = similar_braidingtensor(W, eachspace(W)[I])
                W[I] = isone(v) ? τ : τ * v
            end
        end
        return W
    end

    return FiniteMPOHamiltonian(Ws)
end

"""
    InfiniteMPOHamiltonian(Ws::Vector{<:AbstractMatrix})

Create an `InfiniteMPOHamiltonian` from a vector of matrices, such that `Ws[i][j, k]`
represents the operator at site `i`, left level `j` and right level `k`.
Here, the entries can be either `MPOTensor`, `Missing` or `Number`.
"""
function InfiniteMPOHamiltonian(Ws::Vector{<:AbstractMatrix})
    T = promote_type(_split_mpoham_types.(Ws)...)
    TW = jordanmpotensortype(T)
    return InfiniteMPOHamiltonian{TW}(Ws)
end
function InfiniteMPOHamiltonian{O}(W_mats::Vector{<:AbstractMatrix}) where {O <: MPOTensor}
    # InfiniteMPOHamiltonian only works for square matrices:
    for W_mat in W_mats
        size(W_mat, 1) == size(W_mat, 2) ||
            throw(ArgumentError("matrices should be square"))
    end
    allequal(Base.Fix2(size, 1), W_mats) ||
        throw(ArgumentError("matrices should have the same size"))
    nlvls = size(W_mats[1], 1)

    T = scalartype(O)
    L = length(W_mats)
    # initialize sumspaces
    S = spacetype(O)

    # physical spaces
    Pspaces = map(W_mats) do W_mat
        operator_id = findfirst(x -> x isa MPOTensor, W_mat)
        @assert !isnothing(operator_id) "could not determine physical space"
        return physicalspace(W_mat[operator_id])
    end

    # virtual spaces:
    # note that we assume that the FSA does not contain "dead ends", as this would mess with the
    # ability to deduce spaces.
    # also assume spacecheck errors will happen when filling the BlockTensors
    MissingS = Union{Missing, S}
    Vspaces = PeriodicArray([Vector{MissingS}(missing, nlvls) for _ in 1:L])
    tm = _find_first_mpotensor(W_mats)
    sp = left_virtualspace(tm)
    _rightunit = rightunitspace(sp)
    @assert _rightunit == leftunitspace(sp) "only diagonal hamiltonians allowed"
    for V in Vspaces
        V[1] = V[end] = _rightunit
    end

    haschanged = true
    while haschanged
        haschanged = false
        # sweep left-to-right-to-left
        for site in vcat(1:length(W_mats), reverse(1:(length(W_mats) - 1)))
            W_mat = W_mats[site]
            Vs_left = Vspaces[site]
            Vs_right = Vspaces[site + 1]

            for I in eachindex(IndexCartesian(), W_mat)
                Welem = W_mat[I]
                ismissing(Welem) && continue
                row, col = I.I
                if Welem isa MPOTensor
                    V_left = left_virtualspace(Welem)
                    if ismissing(Vs_left[row])
                        Vs_left[row] = V_left
                        haschanged = true
                    else
                        @assert Vs_left[row] == V_left "incompatible space between sites $(site - 1) and $site at level $row"
                    end

                    V_right = right_virtualspace(Welem)
                    if ismissing(Vs_right[col])
                        Vs_right[col] = V_right
                        haschanged = true
                    else
                        @assert Vs_right[col] == V_right "incompatible space between sites $(site) and $(site + 1) at level $col"
                    end
                elseif !iszero(Welem) # Welem isa Number
                    if ismissing(Vs_left[row]) && !ismissing(Vs_right[col])
                        Vs_left[row] = Vs_right[col]
                        haschanged = true
                    elseif !ismissing(Vs_left[row]) && ismissing(Vs_right[col])
                        Vs_right[col] = Vs_left[row]
                        haschanged = true
                    else
                        @assert Vs_left[row] == Vs_right[col] "incompatible space between sites $(site - 1) and $site at level $row"
                    end
                end
            end

            Vspaces[site] = Vs_left
            Vspaces[site + 1] = Vs_right
        end
    end

    foreach(Base.Fix2(replace!, missing => _rightunit), Vspaces)
    Vsumspaces = map(Vspaces) do V
        return SumSpace(collect(S, V))
    end

    # instantiate tensors
    Ws = map(enumerate(W_mats)) do (site, W_mat)
        W = jordanmpotensortype(S, T)(
            undef,
            Vsumspaces[site] ⊗ Pspaces[site] ← Pspaces[site] ⊗ Vsumspaces[site + 1]
        )
        for (I, v) in enumerate(W_mat)
            ismissing(v) && continue
            if v isa MPOTensor
                W[I] = v
            elseif !iszero(v)
                τ = similar_braidingtensor(W, eachspace(W)[I])
                W[I] = isone(v) ? τ : τ * v
            end
        end
        return W
    end

    return InfiniteMPOHamiltonian(Ws)
end

function _split_mpoham_types(W::Matrix)::Type{<:MPOTensor}
    # attempt to deduce from eltype -- hopefully type-stable
    T = eltype(W)
    if T <: MPOTensor
        return T
    elseif T <: Union{Missing, Number, MPOTensor}
        Ts = collect(DataType, Base.uniontypes(T))
        # find MPO type
        iTO = findall(x -> x <: MPOTensor, Ts)
        @assert !isempty(iTO) "should not happen"
        TO = promote_type(Ts[iTO]...)
        # check scalar type
        iTE = findall(x -> x <: Number, Ts)
        if !isempty(iTE)
            all(i -> Ts[i] <: scalartype(TO), iTE) ||
                throw(ArgumentError("scalar type should be a subtype of the tensor scalar type"))
        end
        return TO
    end

    # didn't work, so we check all types
    TO = Base.Bottom # mpotensor type
    TE = Base.Bottom # scalar type
    for x in W
        Tx = typeof(x)
        if Tx <: MPOTensor
            TO = promote_type(TO, Tx)
        elseif Tx <: Number
            TE = promote_type(TE, Tx)
        else
            Tx === Missing || throw(ArgumentError("invalid type $Tx in matrix"))
        end
    end
    TO === Base.Bottom && throw(ArgumentError("no MPOTensor found in matrix"))
    TE <: scalartype(TO) ||
        throw(ArgumentError("scalar type should be a subtype of the tensor scalar type"))

    return TO
end

"""
    instantiate_operator(state, O::Pair)
    instantiate_operator(lattice::AbstractArray{<:VectorSpace}, O::Pair)

Instantiate a local operator `O` for a `state` or `lattice` as a vector of MPO tensors, and
a vector of linear site indices.

The Hamiltonian constructors also accept custom term types for which
`instantiate_operator(lattice, term)` is overloaded, returning `sites => local_mpo` in the
same form.
"""
function instantiate_operator(state::AbstractMPS, O::Pair)
    return instantiate_operator(physicalspace(state), O)
end
function instantiate_operator(lattice::AbstractArray{<:VectorSpace}, (inds, O)::Pair)
    mpo = O isa FiniteMPO ? O : FiniteMPO(O)
    return _local_mpo(lattice, _linear_indices(lattice, inds), mpo)
end

# Turn a term into `(indices, operator, λ)`, where `operator` is a tensor or a `FiniteMPO`.
# Pairs of site indices and a tensor are not decomposed yet, such that equal and proportional
# operators are decomposed only once. For other terms, `λ` collects the padding scalars.
function _local_term(lattice, term)
    if term isa Pair && last(term) isa Union{AbstractTensorMap, FiniteMPO}
        inds = first(term)
        if _is_site_index(inds) ||
                (inds isa Union{Tuple, AbstractVector} && all(_is_site_index, inds))
            return _linear_indices(lattice, inds), last(term), true
        end
    end
    sites, local_mpo = instantiate_operator(lattice, term)
    indices = Int[]
    tensors = Any[]
    λ = true
    for (site, o) in zip(sites, local_mpo)
        if o isa Number
            λ *= o
        else
            push!(indices, site)
            push!(tensors, o)
        end
    end
    isempty(tensors) && throw(ArgumentError("term should act on at least one site"))
    return indices, FiniteMPO(map(identity, tensors)), λ
end
_is_site_index(i) = i isa Union{Int, CartesianIndex}

# The local MPO on consecutive sites, with sorted and merged indices and identity padding.
function _local_mpo(lattice, indices::Vector{Int}, mpo::FiniteMPO)
    # only copy when canonicalizing modifies the MPO, to keep the `===` fast paths working
    issorted(indices) && allunique(indices) || (mpo = copy(mpo))
    indices, mpo = canonicalize_indices!(indices, mpo)
    operators = parent(mpo)
    @assert allunique(indices) && issorted(indices) "From here on we require unique and ascending indices\n$indices"

    T = eltype(mpo)
    local_mpo = Union{T, scalartype(T)}[]
    sites = Int[]

    i = 1
    for j in first(indices):last(indices)
        if j == indices[i]
            # TODO: fix this check for density matrices
            if !(eltype(lattice) <: ProductSpace) && physicalspace(operators[i]) != lattice[j]
                throw(SpaceMismatch("physical space does not match at site $j"))
            end
            push!(local_mpo, operators[i])
            i += 1
        else
            push!(local_mpo, one(scalartype(T)))
        end
        push!(sites, j)
    end

    return sites => local_mpo
end

function _linear_indices(lattice, inds′)
    inds = inds′ isa Union{Int, CartesianIndex} ? (inds′,) : inds′
    # not `LinearIndices`: indices outside of an infinite unit cell must not be bounds-checked
    return Int[Base._to_linear_index(lattice, Tuple(ind)...) for ind in inds]
end

function canonicalize_indices!(indices, mpo)
    # swap non-sorted entries
    for i in 2:length(indices)
        for j in reverse(i:length(indices))
            if indices[j] < indices[j - 1]
                swap!(mpo, j - 1)
                indices[j - 1], indices[j] = indices[j], indices[j - 1]
            end
        end
    end
    for i in length(indices):-1:2
        if indices[i] == indices[i - 1]
            multiply_neighbours!(mpo, i - 1)
            popat!(indices, i)
        end
    end
    return indices, mpo
end

# The virtual channels in use at a single site. Handing out the smallest free channel keeps
# the bond dimension free of gaps.
mutable struct ChannelPool
    used::BitSet
    # `2:contiguous` are all in use, which makes `claim_channel!` amortised constant time
    contiguous::Int
end
ChannelPool() = ChannelPool(BitSet(), 1)

# Claim the smallest free channel `≥ max(init, 2)`: never dropping below `init` keeps the
# Jordan block form upper triangular.
function claim_channel!(pool::ChannelPool, init::Int)
    key = max(init, 2)
    if key ≤ pool.contiguous + 1
        key = pool.contiguous + 1
    else
        while key in pool.used
            key += 1
        end
    end
    push!(pool.used, key)
    while (pool.contiguous + 1) in pool.used
        pool.contiguous += 1
    end
    return key
end

# The scalar `λ` for which `O_new ≈ λ * O_old`, or `nothing`. Callers comparing one operator
# against many can pass in the squared norms.
function _proportionality(O_new::Number, O_old::Number; kwargs...)
    iszero(O_old) && return nothing
    return O_new / O_old
end
_proportionality(::Number, ::AbstractTensorMap; kwargs...) = nothing
_proportionality(::AbstractTensorMap, ::Number; kwargs...) = nothing
function _proportionality(
        O_new::AbstractTensorMap, O_old::AbstractTensorMap;
        tol = eps(real(promote_type(scalartype(O_new), scalartype(O_old))))^(3 / 4),
        norm_squared_new = nothing, norm_squared_old = nothing
    )
    O_new === O_old && return one(scalartype(O_new))
    space(O_new) == space(O_old) || return nothing
    norm_squared_old = @something norm_squared_old real(inner(O_old, O_old))
    norm_squared_new = @something norm_squared_new real(inner(O_new, O_new))
    (iszero(norm_squared_old) || iszero(norm_squared_new)) && return nothing
    λ = inner(O_old, O_new) / norm_squared_old
    norm(add(O_new, O_old, -λ)) ≤ tol * sqrt(norm_squared_new) || return nothing
    return λ
end

# Turn every term into `indices => mpo`, with all MPOs of one concrete type. The terms are
# bucketed by operator type, i.e. by number of sites, such that the decomposition is compiled
# once per bucket. This handles arbitrary collections of terms, so it is neither specialized
# nor inferred.
Base.@nospecializeinfer function _decompose_operators(lattice, @nospecialize(local_operators))
    terms = Any[Base.inferencebarrier(_local_term)(lattice, term) for term in local_operators]
    isempty(terms) && throw(ArgumentError("no operators given"))
    types = Any[O isa FiniteMPO ? eltype(O) : typeof(O) for (_, O, _) in terms]
    all(O -> isconcretetype(O) && O <: AbstractTensorMap, types) ||
        throw(ArgumentError("operators should be concretely typed tensors or MPOs thereof"))
    T = _mpo_tensortype(types)
    isnothing(T) && throw(ArgumentError("operators should have the same spacetype"))
    E = mapreduce(term -> typeof(term[3]), promote_type, terms; init = scalartype(T))
    E === scalartype(T) || (T = tensormaptype(spacetype(T), 2, 2, similarstoragetype(T, E)))

    # promote every operator only once, such that repeated operators stay identical
    promoted = IdDict{Any, Any}()
    categories = Any[]
    for (inds, O, λ) in terms
        O′ = get!(() -> Base.inferencebarrier(_promote_operator)(T, O), promoted, O)
        isone(λ) || (O′ = _scale_last(O′, convert(scalartype(T), λ)))
        TP = Pair{Vector{Int}, typeof(O′)}
        i = findfirst(category -> eltype(category) === TP, categories)
        if isnothing(i)
            push!(categories, TP[])
            i = lastindex(categories)
        end
        push!(categories[i], inds => O′)
    end

    decomposed = Pair{Vector{Int}, FiniteMPO{T}}[]
    for category in categories
        append!(decomposed, Base.inferencebarrier(_decompose_category)(T, category))
    end
    return decomposed
end

# The MPO tensor type for operators of the given types, or `nothing` if these don't determine
# it. Also used to infer the constructed type.
function _mpo_tensortype(operator_types)
    types = map(O -> O <: FiniteMPO ? eltype(O) : O, operator_types)
    !isempty(types) && all(O -> isconcretetype(O) && O <: AbstractTensorMap, types) ||
        return nothing
    S = spacetype(first(types))
    all(O -> spacetype(O) === S, types) || return nothing
    E = mapreduce(scalartype, promote_type, types)
    A = mapreduce(O -> similarstoragetype(O, E), promote_storagetype, types)
    return tensormaptype(S, 2, 2, A)
end

# The Hamiltonian type as far as determined by the type `LO` of the terms, which keeps the
# constructors inferrable despite the barriers. `:foldable` lets inference evaluate it.
Base.@assume_effects :foldable function _hamiltoniantype(::Type{H}, ::Type{LO}) where {H, LO}
    T = _mpo_tensortype(_operator_types(LO))
    return isnothing(T) ? H : H{jordanmpotensortype(T)}
end
_operator_types(::Type{T}) where {T <: Tuple} = map(_pair_valtype, fieldtypes(T))
_operator_types(::Type{T}) where {T <: AbstractVector} = (_pair_valtype(eltype(T)),)
_operator_types(::Type) = (Any,) # e.g. generators, whose eltype is unknown
_pair_valtype(::Type{Pair{K, V}}) where {K, V} = V
_pair_valtype(::Type) = Any

_promote_operator(::Type{T}, O::FiniteMPO) where {T} =
    O isa FiniteMPO{T} ? O : FiniteMPO(convert(Vector{T}, parent(O)))
function _promote_operator(::Type{T}, O::AbstractTensorMap) where {T}
    TO = tensormaptype(spacetype(T), numout(O), numin(O), storagetype(T))
    return O isa TO ? O : copy!(TO(undef, space(O)), O)
end

# Decompose the operators into MPOs, once per set of proportional operators. These share their
# tensors, with the factor in the last one, such that `_assign_channels!` recognizes them: the
# SVDs of proportional operators need not be related by that factor.
_decompose_category(::Type{T}, terms::Vector{Pair{Vector{Int}, FiniteMPO{T}}}) where {T} = terms
function _decompose_category(::Type{T}, terms::Vector{<:Pair{Vector{Int}}}) where {T}
    operators = last.(terms)
    mpos = similar(operators, FiniteMPO{T})
    representatives = Int[]
    norms² = real(scalartype(T))[]
    for (k, O) in enumerate(operators)
        r = findfirst(i -> operators[i] === O, representatives)
        if !isnothing(r)
            mpos[k] = mpos[representatives[r]]
            continue
        end
        n² = real(inner(O, O))
        for (i, n²_i) in zip(representatives, norms²)
            λ = _proportionality(O, operators[i]; norm_squared_new = n², norm_squared_old = n²_i)
            isnothing(λ) && continue
            mpos[k] = isone(λ) ? mpos[i] : _scale_last(mpos[i], λ)
            break
        end
        isassigned(mpos, k) && continue
        mpos[k] = FiniteMPO(O)
        push!(representatives, k)
        push!(norms², n²)
    end
    return [first(term) => mpo for (term, mpo) in zip(terms, mpos)]
end

function _scale_last(mpo::FiniteMPO, λ)
    Os = copy(parent(mpo))
    Os[end] = λ * Os[end]
    return FiniteMPO(Os)
end

# Distribute the local MPOs over the virtual channels, storing per site the channel pairs
# `(key_L, key_R)` and the operators on them; `key_R == 0` denotes the last channel.
#
# A term reuses an existing channel whenever its next operator is proportional to an edge from
# the same incoming channel, carrying the factor along to its final operator. Terms that start
# out the same thus share channels, which keeps e.g. long-range interactions linear in their
# range. Proportional final operators are merged into a single edge. Since every channel is
# created for a unique combination of site, incoming channel and operator, sharing can never
# generate paths that don't correspond to a term.
function _assign_channels!(nonzero_keys, nonzero_opps, local_mpos)
    L = length(nonzero_keys)
    # edges per site, indexed by incoming channel, and kept separately for edges onto `IdR`
    outgoing = [Dict{Int, Vector{Int}}() for _ in 1:L]
    terminating = [Dict{Int, Vector{Int}}() for _ in 1:L]
    pools = [ChannelPool() for _ in 1:L]

    for (sites, local_mpo) in local_mpos
        key_R = 1
        coeff = 1
        for (i, (site, O)) in enumerate(zip(sites, local_mpo))
            key_L = i == 1 ? 1 : key_R
            keys_site, opps_site = nonzero_keys[site], nonzero_opps[site]

            if i == length(local_mpo)
                O_final = isone(coeff) ? O : coeff * O
                edges = get!(Vector{Int}, terminating[mod1(site, L)], key_L)
                merged = false
                for edge in edges
                    λ = _proportionality(O_final, opps_site[edge])
                    isnothing(λ) && continue
                    opps_site[edge] = (1 + λ) * opps_site[edge]
                    merged = true
                    break
                end
                if !merged
                    push!(keys_site, (key_L, 0))
                    push!(opps_site, O_final)
                    push!(edges, length(opps_site))
                end
                break
            end

            edges = get!(Vector{Int}, outgoing[mod1(site, L)], key_L)
            shared = nothing
            for edge in edges
                λ = _proportionality(O, opps_site[edge])
                if !isnothing(λ)
                    shared = (last(keys_site[edge]), λ)
                    break
                end
            end

            if isnothing(shared)
                key_R = claim_channel!(pools[mod1(site, L)], key_L)
                push!(keys_site, (key_L, key_R))
                push!(opps_site, O)
                push!(edges, length(opps_site))
            else
                key_R, λ = shared
                coeff = coeff * λ
            end
        end
    end

    return nonzero_keys, nonzero_opps
end

# The channel graph of the terms, shared between the finite and infinite case
function _channel_graph(lattice, terms::Vector{Pair{Vector{Int}, FiniteMPO{T}}}) where {T}
    local_mpos = [_local_mpo(lattice, inds, mpo) for (inds, mpo) in terms]
    sort!(local_mpos; by = x -> length(x[1]))
    nonzero_keys = similar(lattice, Vector{NTuple{2, Int}})
    nonzero_opps = similar(lattice, Vector{Union{T, scalartype(T)}})
    for i in eachindex(nonzero_keys)
        nonzero_keys[i] = NTuple{2, Int}[]
        nonzero_opps[i] = Union{T, scalartype(T)}[]
    end
    return _assign_channels!(nonzero_keys, nonzero_opps, local_mpos)
end

# not `one(S)`, since the unit can depend on the space for multifusion categories
function _unitspace(lattice)
    P = first(lattice)
    P = P isa ProductSpace ? P[length(P)] : P
    V = rightunitspace(P)
    @assert V == leftunitspace(P) "only diagonal hamiltonians allowed"
    return V
end

function _find_first_mpotensor(Ws)
    for W in Ws, x in W
        x isa MPOTensor && return x
    end
    return nothing
end

function FiniteMPOHamiltonian(lattice::AbstractArray{<:VectorSpace}, local_operators)
    terms = _decompose_operators(lattice, local_operators)
    H = Base.inferencebarrier(_finite_mpohamiltonian)(lattice, terms)
    return H::_hamiltoniantype(FiniteMPOHamiltonian, typeof(local_operators))
end
function _finite_mpohamiltonian(
        lattice, terms::Vector{Pair{Vector{Int}, FiniteMPO{T}}}
    ) where {T}
    nonzero_keys, nonzero_opps = _channel_graph(lattice, terms)

    S = spacetype(T)
    unit = _unitspace(lattice)
    virtualsumspaces = Vector{SumSpace{S}}(undef, length(lattice) + 1)
    virtualsumspaces[1] = SumSpace(fill(unit, 1))
    virtualsumspaces[end] = SumSpace(fill(unit, 1))
    for i in 1:(length(lattice) - 1)
        n_channels = maximum(last, nonzero_keys[i]; init = 1) + 1
        V = SumSpace(fill(unit, n_channels))
        if n_channels > 2
            for ((key_L, key_R), O) in zip(nonzero_keys[i], nonzero_opps[i])
                V[key_R == 0 ? end : key_R] = if O isa T
                    right_virtualspace(O)
                else
                    virtualsumspaces[i][key_L]
                end
            end
        end
        virtualsumspaces[i + 1] = V
    end

    TW = jordanmpotensortype(T)
    Os = map(1:length(lattice)) do site
        return _jordan_mpotensor(
            TW, virtualsumspaces[site], lattice[site], virtualsumspaces[site + 1],
            nonzero_keys[site], nonzero_opps[site]
        )
    end
    return FiniteMPOHamiltonian(Os)
end

function InfiniteMPOHamiltonian(lattice′::AbstractArray{<:VectorSpace}, local_operators)
    lattice = PeriodicVector(lattice′)
    terms = _decompose_operators(lattice, local_operators)
    H = Base.inferencebarrier(_infinite_mpohamiltonian)(lattice, terms)
    return H::_hamiltoniantype(InfiniteMPOHamiltonian, typeof(local_operators))
end
function _infinite_mpohamiltonian(
        lattice, terms::Vector{Pair{Vector{Int}, FiniteMPO{T}}}
    ) where {T}
    nonzero_keys, nonzero_opps = _channel_graph(lattice, terms)

    S = spacetype(T)
    unit = _unitspace(lattice)
    operator_size = maximum(K -> maximum(last, K; init = 1) + 1, nonzero_keys)
    virtualspaces = PeriodicArray(
        [Vector{Union{Missing, S}}(missing, operator_size) for _ in 1:length(nonzero_keys)]
    )
    for V in virtualspaces
        V[1] = unit
        V[end] = unit
    end

    # the spaces adjacent to a tensor are fixed by that tensor
    for i in 1:length(lattice)
        for j in findall(x -> x isa T, nonzero_opps[i])
            key_L, key_R′ = nonzero_keys[i][j]
            key_R = key_R′ == 0 ? operator_size : key_R′
            O = nonzero_opps[i][j]::T

            if ismissing(virtualspaces[i - 1][key_L])
                virtualspaces[i - 1][key_L] = left_virtualspace(O)
            else
                @assert virtualspaces[i - 1][key_L] == left_virtualspace(O)
            end
            if ismissing(virtualspaces[i][key_R])
                virtualspaces[i][key_R] = right_virtualspace(O)
            else
                @assert virtualspaces[i][key_R] == right_virtualspace(O)
            end
        end
    end

    # propagate those along the identity edges, which can wrap around the unit cell
    ischanged = true
    while ischanged
        ischanged = false
        for i in 1:length(lattice)
            for j in findall(x -> !(x isa T), nonzero_opps[i])
                key_L, key_R′ = nonzero_keys[i][j]
                key_R = key_R′ == 0 ? operator_size : key_R′

                if !ismissing(virtualspaces[i - 1][key_L]) &&
                        ismissing(virtualspaces[i][key_R])
                    virtualspaces[i][key_R] = virtualspaces[i - 1][key_L]
                    ischanged = true
                end
                if ismissing(virtualspaces[i - 1][key_L]) &&
                        !ismissing(virtualspaces[i][key_R])
                    virtualspaces[i - 1][key_L] = virtualspaces[i][key_R]
                    ischanged = true
                end
            end
        end
    end

    foreach(Base.Fix2(replace!, missing => unit), virtualspaces)
    virtualsumspaces = map(V -> SumSpace(collect(S, V)), virtualspaces)

    TW = jordanmpotensortype(T)
    Os = map(1:length(lattice)) do site
        return _jordan_mpotensor(
            TW, virtualsumspaces[site - 1], lattice[site], virtualsumspaces[site],
            nonzero_keys[site], nonzero_opps[site]
        )
    end
    return InfiniteMPOHamiltonian(PeriodicArray(Os))
end

function _jordan_mpotensor(::Type{TW}, V_left, P, V_right, keys, opps) where {TW}
    O = TW(undef, V_left * P ← P * V_right)
    for ((key_L, key_R′), o) in zip(keys, opps)
        key_R = key_R′ == 0 ? length(V_right) : key_R′
        O[key_L, 1, 1, key_R] += if o isa scalartype(TW)
            iszero(o) && continue
            τ = similar_braidingtensor(TW, eachspace(O)[key_L, 1, 1, key_R])
            isone(o) ? τ : τ * o
        else
            o
        end
    end
    return O
end

function FiniteMPOHamiltonian(lattice::AbstractArray{<:VectorSpace}, local_operators::Pair...)
    return FiniteMPOHamiltonian(lattice, local_operators)
end

function InfiniteMPOHamiltonian(lattice::AbstractArray{<:VectorSpace}, local_operators::Pair...)
    return InfiniteMPOHamiltonian(lattice, local_operators)
end

function InfiniteMPOHamiltonian(local_operator::TensorMap{E, S, N, N}) where {E, S, N}
    lattice_space = space(local_operator, 1)
    n_sites = length(domain(local_operator))
    lattice = PeriodicArray([lattice_space])
    return InfiniteMPOHamiltonian(lattice, (tuple(collect(1:n_sites)...) => local_operator))
end

Base.parent(H::MPOHamiltonian) = H.W
Base.repeat(H::MPOHamiltonian, i::Int) = MPOHamiltonian(repeat(parent(H), i))

Base.copy(H::MPOHamiltonian) = MPOHamiltonian(map(copy, parent(H)))

function remove_orphans!(H::FiniteMPOHamiltonian; tol = eps(real(scalartype(H)))^(3 / 4))
    foreach(W -> droptol!(W.tensors, tol), parent(H)) # identities live in W.scalars: never dropped

    # forward sweep: column j of site i unused -> drop level j between sites i and i + 1
    for i in 1:(length(H) - 1)
        keep = _jordan_usedlevels(H[i], 4)
        H[i] = _jordan_slice(H[i], 1:size(H[i], 1), keep)
        H[i + 1] = _jordan_slice(H[i + 1], keep, 1:size(H[i + 1], 4))
    end

    # backward sweep: row j of site i unused -> drop level j between sites i - 1 and i
    for i in length(H):-1:2
        keep = _jordan_usedlevels(H[i], 1)
        H[i] = _jordan_slice(H[i], keep, 1:size(H[i], 4))
        H[i - 1] = _jordan_slice(H[i - 1], 1:size(H[i - 1], 1), keep)
    end
    return H
end

# levels used along `dim`
function _jordan_usedlevels(W::JordanMPOTensor, dim::Int)
    used = falses(size(W, dim))
    used[1] = used[end] = true # always keep the identity channels
    for I in nonzero_keys(W)
        used[I[dim]] = true
    end
    return findall(used)
end

# `W` restricted to the virtual levels `rows` and `cols`, keeping the identities as scalars
function _jordan_slice(W::JordanMPOTensor, rows::AbstractVector{Int}, cols::AbstractVector{Int})
    scalars = Dict{CartesianIndex{4}, scalartype(W)}()
    for (K, c) in W.scalars
        i = findfirst(==(K[1]), rows)
        j = findfirst(==(K[4]), cols)
        (isnothing(i) || isnothing(j)) && continue
        scalars[CartesianIndex(i, 1, 1, j)] = c
    end
    return JordanMPOTensor(W.tensors[rows, :, :, cols], scalars)
end

function Base.getproperty(H::MPOHamiltonian, sym::Symbol)
    if sym === :A
        return map(h -> h.A, parent(H))
    elseif sym === :B
        return map(h -> h[2:(end - 1), 1, 1, end], parent(H))
    elseif sym === :C
        return map(h -> h[1, 1, 1, 2:(end - 1)], parent(H))
    elseif sym === :D
        return map(h -> h[1:1, 1, 1, end:end], parent(H))
    else
        return getfield(H, sym)
    end
end

function isidentitylevel(H::InfiniteMPOHamiltonian{<:JordanMPOTensor}, i::Int)
    if i == 1 || i == size(H[1], 1)
        return true
    else
        # a diagonal level is an identity level iff every site stores a unit identity
        # scalar there; pure identities live in `scalars` (genuine/scaled operators do not)
        return all(parent(H)) do W
            c = get(W.scalars, CartesianIndex(i, 1, 1, i), nothing)
            return c !== nothing && isone(c)
        end
    end
end
function isemptylevel(H::InfiniteMPOHamiltonian, i::Int)
    return any(parent(H)) do h
        return !haskey(h, CartesianIndex(i, 1, 1, i))
    end
end

function Base.convert(::Type{TensorMap}, H::FiniteMPOHamiltonian)
    # A single site is both boundaries; strip its utility legs only once.
    length(H) == 1 && return removeunit(removeunit(TensorMap(only(H)), 4), 1)
    L = removeunit(H[1], 1)
    R = removeunit(H[end], 4)
    M = Tuple(H[2:(end - 1)])
    return convert(TensorMap, _instantiate_finitempo(L, M, R))
end

function Base.convert(
        ::Type{FiniteMPOHamiltonian{O1}}, H::FiniteMPOHamiltonian{O2}
    ) where {O1, O2}
    O1 === O2 && return H
    return FiniteMPOHamiltonian(convert.(O1, parent(H)))
end
function Base.convert(
        ::Type{InfiniteMPOHamiltonian{O1}}, H::InfiniteMPOHamiltonian{O2}
    ) where {O1, O2}
    O1 === O2 && return H
    return InfiniteMPOHamiltonian(convert.(O1, parent(H)))
end

function Base.promote_rule(
        ::Type{FiniteMPOHamiltonian{O1}}, ::Type{FiniteMPOHamiltonian{O2}}
    ) where {O1 <: JordanMPOTensor, O2 <: JordanMPOTensor}
    return FiniteMPOHamiltonian{promote_type(O1, O2)}
end
function Base.promote_rule(
        ::Type{InfiniteMPOHamiltonian{O1}}, ::Type{InfiniteMPOHamiltonian{O2}}
    ) where {O1 <: JordanMPOTensor, O2 <: JordanMPOTensor}
    return InfiniteMPOHamiltonian{promote_type(O1, O2)}
end

function add_physical_charge(H::MPOHamiltonian, charges::AbstractVector{<:Sector})
    W = map(add_physical_charge, parent(H), charges)
    if isfinite(H)
        return FiniteMPOHamiltonian(W)
    else
        return InfiniteMPOHamiltonian(W)
    end
end

# TODO: remove once complex(::BraidingTensor) isa BraidingTensor
# Base.complex(H::MPOHamiltonian) = MPOHamiltonian(map(complex, parent(H)))
function Base.complex(H::MPOHamiltonian)
    scalartype(H) <: Complex && return H
    Ws = map(complex, parent(H))
    return MPOHamiltonian(Ws)
end

function Base.similar(H::MPOHamiltonian, ::Type{O}, L::Int) where {O <: MPOTensor}
    return MPOHamiltonian(similar(parent(H), O, L))
end
function Base.similar(H::MPOHamiltonian, ::Type{TorA}) where {TorA <: Union{Number, DenseVector}}
    return MPOHamiltonian(similar.(parent(H), TorA))
end
Base.circshift(H::InfiniteMPOHamiltonian, shift::Integer) = InfiniteMPOHamiltonian(circshift(parent(copy(H)), shift))
# Linear Algebra
# --------------
function Base.:+(
        H₁::FiniteMPOHamiltonian{O1}, H₂::FiniteMPOHamiltonian{O2}
    ) where {O1 <: JordanMPOTensor, O2 <: JordanMPOTensor}
    O1 === O2 || return +(promote(H₁, H₂)...)
    N = check_length(H₁, H₂)
    H = similar(parent(H₁))
    # same as rightunitspace (asserted within construction FiniteMPOHamiltonian)
    Vtriv = leftunitspace(first(physicalspace(H₁)))

    for i in 1:N
        A = cat(H₁[i].A, H₂[i].A; dims = (1, 4))
        B = cat(H₁[i].B, H₂[i].B; dims = 1)
        C = cat(H₁[i].C, H₂[i].C; dims = 3)
        D = H₁[i].D + H₂[i].D

        Vleft = i == 1 ? left_virtualspace(H₁, 1) :
            ⊞(Vtriv, left_virtualspace(A), Vtriv)
        Vright = i == N ? right_virtualspace(H₁, N) :
            ⊞(Vtriv, right_virtualspace(A), Vtriv)
        V = Vleft ⊗ physicalspace(A) ← physicalspace(A) ⊗ Vright

        H[i] = JordanMPOTensor(V, A, B, C, D)
    end
    return FiniteMPOHamiltonian(H)
end
function Base.:+(
        H₁::InfiniteMPOHamiltonian{O1},
        H₂::InfiniteMPOHamiltonian{O2}
    ) where {O1 <: JordanMPOTensor, O2 <: JordanMPOTensor}
    O1 === O2 || return +(promote(H₁, H₂)...)
    N = check_length(H₁, H₂)
    H = similar(parent(H₁))
    # same as rightunitspace (asserted within construction of InfiniteMPOHamiltonian)
    Vtriv = leftunitspace(first(physicalspace(H₁)))
    for i in 1:N
        A = cat(H₁[i].A, H₂[i].A; dims = (1, 4))
        B = cat(H₁[i].B, H₂[i].B; dims = 1)
        C = cat(H₁[i].C, H₂[i].C; dims = 3)
        D = H₁[i].D + H₂[i].D

        Vleft = ⊞(Vtriv, left_virtualspace(A), Vtriv)
        Vright = ⊞(Vtriv, right_virtualspace(A), Vtriv)
        V = Vleft ⊗ physicalspace(A) ← physicalspace(A) ⊗ Vright

        H[i] = JordanMPOTensor(V, A, B, C, D)
    end
    return InfiniteMPOHamiltonian(H)
end

function Base.:+(H::FiniteMPOHamiltonian, λs::AbstractVector{<:Number})
    check_length(H, λs)
    lattice = [physicalspace(H, i) for i in 1:length(H)]
    M = TensorKit.similarstoragetype(storagetype(H), promote_type(scalartype(H), eltype(λs)))
    Hλ = FiniteMPOHamiltonian(
        lattice,
        i => scale!(id(M, lattice[i]), λs[i]) for i in 1:length(H)
    )
    return H + Hλ
end
function Base.:+(H::InfiniteMPOHamiltonian, λs::AbstractVector{<:Number})
    check_length(H, λs)
    lattice = [physicalspace(H, i) for i in 1:length(H)]
    M = TensorKit.similarstoragetype(storagetype(H), promote_type(scalartype(H), eltype(λs)))
    Hλ = InfiniteMPOHamiltonian(
        lattice,
        i => scale!(id(M, lattice[i]), λs[i]) for i in 1:length(H)
    )
    return H + Hλ
end
function Base.:+(λs::AbstractVector{<:Number}, H::MPOHamiltonian)
    return H + λs
end

Base.:-(H::MPOHamiltonian, λs::AbstractVector{<:Number}) = H + (-λs)
Base.:-(λs::AbstractVector{<:Number}, H::MPOHamiltonian) = λs + (-H)
Base.:-(H1::MPOHamiltonian, H2::MPOHamiltonian) = H1 + (-H2)

# scaling a Jordan MPO Hamiltonian scales every path exactly once, by scaling the
# transitions out of the starting level (the top row, excluding the identity corner)
function VectorInterface.scale!(
        H::MPOHamiltonian{O}, λ::Number
    ) where {O <: JordanMPOTensor}
    for W in parent(H)
        for (I, v) in nonzero_pairs(W.tensors)
            I[1] == 1 && scale!(v, λ)
        end
        for K in collect(keys(W.scalars))
            (K[1] == 1 && K[4] != 1) && (W.scalars[K] *= λ)
        end
    end
    return H
end
function VectorInterface.scale!(
        Hdst::MPOHamiltonian{<:JordanMPOTensor},
        Hsrc::MPOHamiltonian{<:JordanMPOTensor}, λ::Number
    )
    check_length(Hdst, Hsrc)
    for (Wd, Ws) in zip(parent(Hdst), parent(Hsrc))
        for (I, v) in nonzero_pairs(Ws.tensors)
            Wd.tensors[I] = I[1] == 1 ? scale(v, λ) : copy(v)
        end
        empty!(Wd.scalars)
        for (K, c) in Ws.scalars
            Wd.scalars[K] = (K[1] == 1 && K[4] != 1) ? c * λ : c
        end
    end
    return Hdst
end

function Base.:*(H1::MPOHamiltonian, H2::MPOHamiltonian)
    check_length(H1, H2)
    Ws = fuse_mul_mpo.(parent(H1), parent(H2))
    return MPOHamiltonian(Ws)
end

function Base.:*(H::FiniteMPOHamiltonian, mps::FiniteMPS)
    N = check_length(H, mps)
    @assert N > 2 "MPS should have at least three sites, to be implemented otherwise"
    A = convert.(BlockTensorMap, [mps.AC[1]; mps.AR[2:end]])
    A′ = similar(
        A,
        tensormaptype(
            spacetype(mps), numout(eltype(mps)), numin(eltype(mps)),
            promote_type(storagetype(H), storagetype(mps))
        )
    )
    # left to middle
    @plansor a[-1 -2; -3 -4] := A[1][-1 1; -3] * removeunit(H[1], 1)[-2; 1 -4]
    Q, R = qr_compact!(a)
    A′[1] = TensorMap(Q)

    for i in 2:(N ÷ 2)
        @plansor a[-1 -2; -3 -4] := R[-1; 1 2] * A[i][1 3; -3] * H[i][2 -2; 3 -4]
        Q, R = qr_compact!(a)
        A′[i] = TensorMap(Q)
    end

    # right to middle
    @plansor a[-1 -2; -3 -4] := A[end][-1 1; -3] * removeunit(H[end], 4)[-2 -4; 1]
    L, Q = lq_compact!(a)
    A′[end] = transpose(TensorMap(Q), ((1, 3), (2,)))

    for i in (N - 1):-1:(N ÷ 2 + 2)
        @plansor a[-1 -2; -3 -4] := A[i][-1 3; 1] * H[i][-2 -4; 3 2] * L[1 2; -3]
        L, Q = lq_compact!(a)
        A′[i] = transpose(TensorMap(Q), ((1, 3), (2,)))
    end

    # connect pieces
    @plansor a[-1 -2; -3] := R[-1; 1 2] * A[N ÷ 2 + 1][1 3; 4] * H[N ÷ 2 + 1][2 -2; 3 5] *
        L[4 5; -3]
    A′[N ÷ 2 + 1] = TensorMap(a)

    return FiniteMPS(A′)
end

function Base.:*(H::FiniteMPOHamiltonian{<:MPOTensor}, x::AbstractTensorMap)
    @assert length(H) > 1
    @assert numout(x) == length(H)
    L = removeunit(H[1], 1)
    M = Tuple(H[2:(end - 1)])
    R = removeunit(H[end], 4)
    return TensorMap(_apply_finitempo(x, L, M, R))
end

function TensorKit.dot(H₁::FiniteMPOHamiltonian, H₂::FiniteMPOHamiltonian)
    N = check_length(H₁, H₂)
    Nhalf = N ÷ 2
    # left half
    @plansor ρ_left[-1; -2] := conj(H₁[1][1 2; 3 -1]) * H₂[1][1 2; 3 -2]
    for i in 2:Nhalf
        @plansor ρ_left[-1; -2] := ρ_left[1; 2] * conj(H₁[i][1 3; 4 -1]) *
            H₂[i][2 3; 4 -2]
    end
    # right half
    @plansor ρ_right[-1; -2] := conj(H₁[N][-2 1; 2 3]) * H₂[N][-1 1; 2 3]
    for i in (N - 1):-1:(Nhalf + 1)
        @plansor ρ_right[-1; -2] := ρ_right[1; 2] * conj(H₁[i][-2 4; 3 2]) *
            H₂[i][-1 4; 3 1]
    end
    return @plansor ρ_left[1; 2] * ρ_right[2; 1]
end

function TensorKit.dot(
        bra::FiniteMPS, H::FiniteMPOHamiltonian, ket::FiniteMPS = bra,
        envs = environments(bra, H, ket)
    )
    @assert ket === bra "TBA"
    # find where environments had already been computed
    N = something(
        findfirst(i -> bra.ARs[i] !== envs.rdependencies[i], 1:length(bra)),
        length(bra) ÷ 2
    )
    return contract_mpo_expval(
        ket.AC[N], leftenv(envs, N, bra), H[N],
        rightenv(envs, N, bra), bra.AC[N]
    )
end

function Base.isapprox(
        H₁::FiniteMPOHamiltonian, H₂::FiniteMPOHamiltonian;
        atol::Real = 0, rtol::Real = atol > 0 ? 0 : √eps(real(scalartype(H₁)))
    )
    check_length(H₁, H₂)

    # computing ||H₁ - H₂|| without constructing H₁ - H₂
    # ||H₁ - H₂||² = ||H₁||² + ||H₂||² - 2 ⟨H₁, H₂⟩
    norm₁² = abs(dot(H₁, H₁))
    norm₂² = abs(dot(H₂, H₂))
    norm₁₂² = norm₁² + norm₂² - 2 * real(dot(H₁, H₂))

    # don't take square roots to avoid precision loss
    return norm₁₂² ≤ max(atol^2, rtol^2 * max(norm₁², norm₂²))
end

DenseMPO(H::FiniteMPOHamiltonian) = DenseMPO(FiniteMPO(H))
DenseMPO(H::InfiniteMPOHamiltonian) = DenseMPO(InfiniteMPO(H))
