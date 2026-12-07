"""
    struct FiniteEnvironments <: AbstractMPSEnvironments

Environment manager for `FiniteMPS` and `WindowMPS`. This structure is responsible for automatically checking
if the queried environment is still correctly cached and if not recalculates.

In `MemoryStorage`, the prepared halves of the effective Hamiltonians are cached as well, see
`lefthalf`, and the finite sweeps release those that became outdated, see
`release_outdated_halves!`. In `DiskStorage` they are not cached, as they would live on the heap
and can be several times larger than the environments.
"""
struct FiniteEnvironments{A, B, C, D, H, S <: EnvironmentStorage} <: AbstractMPSEnvironments
    above::A

    operator::B #the operator

    ldependencies::Vector{C} #the data we used to calculate leftenvs/rightenvs
    rdependencies::Vector{C}

    GLs::Vector{D}
    GRs::Vector{D}

    halves::H # prepared halves of the effective Hamiltonians, see `lefthalf`, or `nothing`

    storage::S # where `GLs` and `GRs` live
end

"""
    PreparedHalves{L, R, G}

The prepared left and right halves of the effective Hamiltonian of one window size at every site, each
stored with the environment it was prepared from. Entries are `nothing` until first queried, and
again once they are dropped because they can no longer be used.
"""
struct PreparedHalves{L, R, G}
    left::Vector{Union{Nothing, L}}
    right::Vector{Union{Nothing, R}}
    lsources::Vector{Union{Nothing, G}}
    rsources::Vector{Union{Nothing, G}}
    function PreparedHalves{L, R, G}(left, right, lsources, rsources) where {L, R, G}
        return new{L, R, G}(left, right, lsources, rsources)
    end
end
function PreparedHalves{L, R, G}(N::Int) where {L, R, G}
    unset(T) = fill!(Vector{Union{Nothing, T}}(undef, N), nothing)
    return PreparedHalves{L, R, G}(unset(L), unset(R), unset(G), unset(G))
end

"""
    environment_halves(storage::EnvironmentStorage, operator, G, N)
    environment_halves(operator, G, N)

The cache for the prepared halves of the effective Hamiltonians of `operator` on `N` sites
with environments of type `G` that are kept in `storage`, or `nothing` if there is none: either
because `operator` has no prepared halves, or because `storage` is a `DiskStorage`, as the
halves would take up heap memory that `DiskStorage` is meant to save.
"""
environment_halves(operator, G, N) = nothing
environment_halves(::EnvironmentStorage, operator, ::Type{G}, N) where {G} =
    environment_halves(operator, G, N)
environment_halves(::DiskStorage, operator, ::Type{G}, N) where {G} = nothing

function initialize_environments(
        below::AbstractFiniteMPS, operator, above, leftstart, rightstart;
        storage::EnvironmentStorage = default_storage(below)
    )
    above = above === below ? nothing : above
    N = length(below)
    storage = owned_storage(storage)
    leftstart = instorage(storage, leftstart)
    rightstart = instorage(storage, rightstart)
    leftenvs = [i == 0 ? leftstart : similar_instorage(storage, leftstart) for i in 0:N]
    rightenvs = [i == N ? rightstart : similar_instorage(storage, rightstart) for i in 0:N]

    t = similar(below.AL[1])
    halves = environment_halves(storage, operator, eltype(leftenvs), N)
    return FiniteEnvironments(
        above, operator, fill(t, N), fill(t, N), leftenvs, rightenvs, halves, storage
    )
end

function environments(
        below::FiniteMPS, operator::Union{FiniteMPO, FiniteMPOHamiltonian}, above;
        leftstart = nothing, rightstart = nothing, storage::EnvironmentStorage = default_storage(below)
    )
    isnothing(leftstart) && (leftstart = finite_leftstart(below, operator, above))
    isnothing(rightstart) && (rightstart = finite_rightstart(below, operator, above))
    return initialize_environments(below, operator, above, leftstart, rightstart; storage)
end

# the outermost environments of `operator` on a finite chain, between `below` and `above`
function finite_leftstart(below::FiniteMPS{S}, operator, above) where {S}
    Vl_bot = left_virtualspace(below, 1)
    Vl_mid = left_virtualspace(operator, 1)
    Vl_top = isnothing(above) ? left_virtualspace(below, 1) : left_virtualspace(above, 1)
    return isomorphism(storagetype(S), Vl_bot ⊗ Vl_mid' ← Vl_top)
end
function finite_rightstart(below::FiniteMPS{S}, operator, above) where {S}
    N = length(below)
    Vr_bot = right_virtualspace(below, N)
    Vr_mid = right_virtualspace(operator, N)
    Vr_top = isnothing(above) ? right_virtualspace(below, N) : right_virtualspace(above, N)
    return isomorphism(storagetype(S), Vr_top ⊗ Vr_mid ← Vr_bot)
end
function environments(
        below::WindowMPS, operator::Union{InfiniteMPOHamiltonian, InfiniteMPO}, above;
        lenvs = environments(below.left_gs, operator, below.left_gs; storage = MemoryStorage()),
        renvs = environments(below.right_gs, operator, below.right_gs; storage = MemoryStorage()),
        leftstart = copy(lenvs.GLs[1]),
        rightstart = copy(renvs.GRs[end]),
        storage::EnvironmentStorage = default_storage(below)
    )
    return initialize_environments(below, operator, above, leftstart, rightstart; storage)
end
function environments(
        below::WindowMPS, O::WindowMPOHamiltonian, above = nothing;
        # NOTE: the defaults are deliberately inlined rather than shared via `lenvs`/`renvs`
        # kwargs: when explicit boundaries are passed (e.g. the squared environments in
        # `squaredenvs`), we must not trigger the infinite fixed-point solve, which need not
        # converge for e.g. `conj(H) * H`.
        leftstart = copy(environments(below.left_gs, O.left_ham, below.left_gs; storage = MemoryStorage()).GLs[1]),
        rightstart = copy(environments(below.right_gs, O.right_ham, below.right_gs; storage = MemoryStorage()).GRs[end]),
        storage::EnvironmentStorage = default_storage(below)
    )
    return initialize_environments(below, O.finite_ham, above, leftstart, rightstart; storage)
end

environments(below::S, above::S; kwargs...) where {S <: Union{FiniteMPS, WindowMPS}} =
    environments(below, nothing, above; kwargs...)
function environments(
        below::S, ::Nothing, above::S; storage::EnvironmentStorage = default_storage(below)
    ) where {S <: Union{FiniteMPS, WindowMPS}}
    S isa WindowMPS &&
        (above.left_gs == below.left_gs || throw(ArgumentError("left gs differs")))
    S isa WindowMPS &&
        (above.right_gs == below.right_gs || throw(ArgumentError("right gs differs")))

    ops = fill(nothing, length(below))
    return initialize_environments(below, ops, above, l_LL(above), r_RR(above); storage)
end

function environments(
        state::Union{FiniteMPS, WindowMPS}, operator::ProjectionOperator, above = nothing;
        storage::EnvironmentStorage = default_storage(state)
    )
    @plansor leftstart[-1; -2 -3 -4] := l_LL(operator.ket)[-3; -4] * l_LL(operator.ket)[-1; -2]
    @plansor rightstart[-1; -2 -3 -4] := r_RR(operator.ket)[-1; -2] * r_RR(operator.ket)[-3; -4]
    return initialize_environments(
        state, fill(nothing, length(state)), operator.ket, leftstart, rightstart; storage
    )
end

environment_storage(envs::FiniteEnvironments) = envs.storage

# only `DiskStorage` compacts, and it does not cache halves that could refer to the previous buffer
compact_environments!(envs::FiniteEnvironments; kwargs...) =
    compact!(envs.storage, tensor_slots(envs.GLs, envs.GRs); kwargs...)

function drop_lefthalf!(halves::PreparedHalves, site)
    halves.left[site] = nothing
    halves.lsources[site] = nothing
    return nothing
end
function drop_righthalf!(halves::PreparedHalves, site)
    halves.right[site] = nothing
    halves.rsources[site] = nothing
    return nothing
end

# the environment at `site` was overwritten, so the halves that were prepared from it are stale
invalidate_lefthalves!(::Nothing, site) = nothing
invalidate_righthalves!(::Nothing, site) = nothing
function invalidate_lefthalves!(halves, site)
    checkbounds(Bool, halves.AC.lsources, site) || return nothing
    drop_lefthalf!(halves.AC, site)
    drop_lefthalf!(halves.AC2, site)
    return nothing
end
function invalidate_righthalves!(halves, site)
    checkbounds(Bool, halves.AC.rsources, site) || return nothing
    drop_righthalf!(halves.AC, site)
    drop_righthalf!(halves.AC2, site)
    return nothing
end

# Whether the canonical tensor of `state` at `site` is no longer `dependency`. This only inspects
# what `state` has cached, and never gauges it. A tensor that is not cached counts as replaced, as
# gauging creates a new one. `false` for states whose cache is unknown.
isreplaced_AL(state::AbstractFiniteMPS, site, dependency) = false
isreplaced_AL(state::FiniteMPS, site, dependency) = state.ALs[site] !== dependency
isreplaced_AL(state::WindowMPS, site, dependency) = isreplaced_AL(state.window, site, dependency)
isreplaced_AR(state::AbstractFiniteMPS, site, dependency) = false
isreplaced_AR(state::FiniteMPS, site, dependency) = state.ARs[site] !== dependency
isreplaced_AR(state::WindowMPS, site, dependency) = isreplaced_AR(state.window, site, dependency)

"""
    release_outdated_halves!(envs, state, direction, site)

Drop the prepared halves that the local update at `site` of a sweep in `direction` left behind:
those whose environment depends on tensors of `state` that have been replaced since, and which
would otherwise be held on to until the sweep in the opposite direction prepares them anew.

Only the halves next to `site` are inspected, as a sweep that calls this after every local update
has dealt with the others before. A half is only dropped if its environment has to be recomputed
before the next use anyway, so this never adds work.
"""
release_outdated_halves!(envs, state, direction, site) = nothing
function release_outdated_halves!(envs::FiniteEnvironments, state, ::Val{:right}, site::Int)
    has_halves(envs) || return nothing
    # the right environment at `k` depends on `AR[k + 1]` onwards, that at the end on nothing
    for k in max(site - 1, 1):min(site, length(state) - 1)
        isreplaced_AR(state, k + 1, envs.rdependencies[k + 1]) || continue
        drop_righthalf!(envs.halves.AC, k)
        drop_righthalf!(envs.halves.AC2, k)
    end
    return nothing
end
function release_outdated_halves!(envs::FiniteEnvironments, state, ::Val{:left}, site::Int)
    has_halves(envs) || return nothing
    # the left environment at `k` depends on `AL[k - 1]` and before, that at the start on nothing
    for k in max(site, 2):min(site + 1, length(state))
        isreplaced_AL(state, k - 1, envs.ldependencies[k - 1]) || continue
        drop_lefthalf!(envs.halves.AC, k)
        drop_lefthalf!(envs.halves.AC2, k)
    end
    return nothing
end

#notify the cache that we updated in-place, so it should invalidate the dependencies
function poison!(ca::FiniteEnvironments, ind)
    ca.ldependencies[ind] = similar(ca.ldependencies[ind])
    return ca.rdependencies[ind] = similar(ca.rdependencies[ind])
end

#rightenv[ind] will be contracteable with the tensor on site [ind]
"""
    rightenv(envs, site, state)

Return the right environment stored in `envs` at `site` for the given `state`: the contraction
of everything to the right of `site` in the network the environments were built for.
The result is gauge-compatible with the tensor of `state` at `site` and can be contracted onto
it directly.

See also [`leftenv`](@ref) and [`environments`](@ref).
"""
function rightenv(
        ca::FiniteEnvironments, ind, state;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    a = findfirst(i -> !(state.AR[i] === ca.rdependencies[i]), length(state):-1:(ind + 1))
    a = isnothing(a) ? nothing : length(state) - a + 1

    if !isnothing(a)
        #we need to recalculate
        for j in a:-1:(ind + 1)
            above = isnothing(ca.above) ? state.AR[j] : ca.above.AR[j]
            T = TransferMatrix(above, ca.operator[j], state.AR[j]; backend, allocator)
            update_slot!(ca.storage, ca.GRs, j, T, ca.GRs[j + 1])
            invalidate_righthalves!(ca.halves, j - 1) # `GRs[j]` is `rightenv(ca, j - 1)`
            ca.rdependencies[j] = state.AR[j]
        end
    end

    return ca.GRs[ind + 1]
end

"""
    leftenv(envs, site, state)

Return the left environment stored in `envs` at `site` for the given `state`: the contraction
of everything to the left of `site` in the network the environments were built for.
The result is gauge-compatible with the tensor of `state` at `site` and can be contracted onto
it directly.

See also [`rightenv`](@ref) and [`environments`](@ref).
"""
function leftenv(
        ca::FiniteEnvironments, ind, state;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    a = findfirst(i -> !(state.AL[i] === ca.ldependencies[i]), 1:(ind - 1))

    if !isnothing(a)
        #we need to recalculate
        for j in a:(ind - 1)
            above = isnothing(ca.above) ? state.AL[j] : ca.above.AL[j]
            T = TransferMatrix(above, ca.operator[j], state.AL[j]; backend, allocator)
            update_slot!(ca.storage, ca.GLs, j + 1, flip(T), ca.GLs[j])
            invalidate_lefthalves!(ca.halves, j + 1)
            ca.ldependencies[j] = state.AL[j]
        end
    end

    return ca.GLs[ind]
end

"""
    lefthalf(Val(N), envs, site, state; backend, allocator)
    righthalf(Val(N), envs, site, state; backend, allocator)

Return the prepared half of the effective Hamiltonian of an `N`-site window (`AC_hamiltonian`
for `N = 1`, `AC2_hamiltonian` for `N = 2`) that depends only on the left (right) environment
of `site` for `state`, where `site` is the first (last) site of the window.
A half is prepared when first queried, and again whenever its environment has been replaced.
Only available if `has_halves(envs)`; otherwise, for instance in `DiskStorage`, the
effective Hamiltonians are built from the environments at every local update.

See also [`leftenv`](@ref) and [`rightenv`](@ref).
"""
function lefthalf(
        n::Val, envs::FiniteEnvironments, site::Int, state;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    GL = leftenv(envs, site, state; backend, allocator)
    halves = halfstorage(envs, n)
    if halves.lsources[site] !== GL
        halves.left[site] = prepare_operator_left(n, envs.operator, envs, GL, site, backend, allocator)
        halves.lsources[site] = GL
    end
    return something(halves.left[site])
end
function righthalf(
        n::Val, envs::FiniteEnvironments, site::Int, state;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    GR = rightenv(envs, site, state; backend, allocator)
    halves = halfstorage(envs, n)
    if halves.rsources[site] !== GR
        halves.right[site] = prepare_operator_right(n, envs.operator, envs, GR, site, backend, allocator)
        halves.rsources[site] = GR
    end
    return something(halves.right[site])
end

has_halves(envs) = false
has_halves(envs::FiniteEnvironments) = !isnothing(envs.halves)
