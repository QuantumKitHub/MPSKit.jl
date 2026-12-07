"""
    InfiniteEnvironments <: AbstractMPSEnvironments

Environments for an infinite MPS-MPO-MPS combination. These solve the corresponding fixedpoint equations:
```math
GLs[i] * T_LL[i] = λ GLs[i + 1]
T_RR[i] * GRs[i] = λ GRs[i - 1]
```
where `T_LL` and `T_RR` are the (regularized) transfer matrix operators on a give site for `AL-O-AL` and `AR-O-AR` respectively.
"""
struct InfiniteEnvironments{V <: GenericMPSTensor, S <: EnvironmentStorage} <: AbstractMPSEnvironments
    GLs::PeriodicVector{V}
    GRs::PeriodicVector{V}

    storage::S # where `GLs` and `GRs` live
    scratch::EnvironmentScratch # reused between recalculations
end
function InfiniteEnvironments(GLs, GRs, storage::EnvironmentStorage = MemoryStorage())
    storage = owned_storage(storage)
    stored(Gs) = PeriodicVector([instorage(storage, Gs[i]) for i in eachindex(Gs)])
    return InfiniteEnvironments(stored(GLs), stored(GRs), storage, EnvironmentScratch())
end

environment_storage(envs::InfiniteEnvironments) = envs.storage

function compact_environments!(envs::InfiniteEnvironments; kwargs...)
    return compact!(envs.storage, tensor_slots(envs.GLs, envs.GRs); kwargs...)
end

function memory_environments(envs::InfiniteEnvironments)
    envs.storage isa MemoryStorage && return envs
    heap(Gs) = PeriodicVector([copy(Gs[i]) for i in eachindex(Gs)])
    return InfiniteEnvironments(heap(envs.GLs), heap(envs.GRs), MemoryStorage(), EnvironmentScratch())
end

Base.length(envs::InfiniteEnvironments) = length(envs.GLs)

# `backend`/`allocator` are accepted and ignored here: these environments are already
# materialised, so there is nothing to contract. They exist so that callers which do have an
# allocator (the derivatives) can pass it uniformly, without dispatching on environment type.
leftenv(envs::InfiniteEnvironments, site::Int, state; kwargs...) = envs.GLs[site]
rightenv(envs::InfiniteEnvironments, site::Int, state; kwargs...) = envs.GRs[site]

function environments(
        below::InfiniteMPS, operator::Union{InfiniteMPO, InfiniteMPOHamiltonian}, above;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        storage::EnvironmentStorage = default_storage(below), kwargs...
    )
    # `backend`, `scheduler` and `storage` are named explicitly so that they are not swept into
    # `environment_alg`'s keyword arguments, which describe the linear solver.
    alg = environment_alg(below, operator, above; kwargs...)
    return environments(below, operator, above, alg; timeroutput, backend, scheduler, storage)
end
function environments(
        below::InfiniteMPS, operator::Union{InfiniteMPO, InfiniteMPOHamiltonian}, above,
        alg;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        storage::EnvironmentStorage = default_storage(below)
    )
    GLs, GRs = initialize_environments(below, operator, above)
    envs = InfiniteEnvironments(GLs, GRs, storage)
    return recalculate!(envs, below, operator, above, alg; timeroutput, backend, scheduler)
end

function issamespace(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::Union{InfiniteMPO, InfiniteMPOHamiltonian}, above::InfiniteMPS
    )
    L = check_length(below, operator, above)
    for i in 1:L
        space(envs.GLs[i]) ==
            (
            left_virtualspace(below, i) ⊗ left_virtualspace(operator, i)' ←
                left_virtualspace(above, i)
        ) || return false
        space(envs.GRs[i]) ==
            (
            right_virtualspace(above, i) ⊗ right_virtualspace(operator, i) ←
                right_virtualspace(below, i)
        ) || return false
    end
    return true
end

function recalculate!(
        envs::InfiniteEnvironments, below,
        operator::Union{InfiniteMPO, InfiniteMPOHamiltonian}, above = below;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
        kwargs...
    )
    # `backend` and `scheduler` are named explicitly so that they are not swept into
    # `environment_alg`'s keyword arguments, which describe the linear solver.
    alg = environment_alg(below, operator, above; kwargs...)
    return recalculate!(envs, below, operator, above, alg; timeroutput, backend, scheduler)
end
function recalculate!(
        envs::InfiniteEnvironments, below::InfiniteMPS,
        operator::Union{InfiniteMPO, InfiniteMPOHamiltonian},
        above::InfiniteMPS, alg::DefaultAlgorithm;
        kwargs...
    )
    alg = environment_alg(below, operator, above; alg.kwargs...)
    return recalculate!(envs, below, operator, above, alg; kwargs...)
end
function recalculate!(
        envs::InfiniteEnvironments, below::InfiniteMPS,
        operator::Union{InfiniteMPO, InfiniteMPOHamiltonian},
        above::InfiniteMPS, alg::DynamicTol;
        kwargs...
    )
    return recalculate!(envs, below, operator, above, alg.alg; kwargs...)
end
function recalculate!(
        envs::InfiniteEnvironments, below::InfiniteMPS,
        operator::Union{InfiniteMPO, InfiniteMPOHamiltonian},
        above::InfiniteMPS, alg;
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[],
    )
    if !issamespace(envs, below, operator, above)
        # TODO: in-place initialization?
        GLs, GRs = initialize_environments(below, operator, above)
        for i in eachindex(GLs)
            envs.GLs[i] = instorage(envs.storage, GLs[i])
            envs.GRs[i] = instorage(envs.storage, GRs[i])
        end
    end

    tree_point = timer_treepoint(timeroutput)
    # concurrency depends on scheduler, but each half takes its own dedicated scratch allocator
    allocators = half_allocators!(envs.scratch, below)
    tforeach(1:2; scheduler) do half
        allocator = allocators[half]
        sub_timeroutput = subtimer(timeroutput)
        if isone(half)
            @timeit sub_timeroutput "left_envs" compute_leftenvs!(
                envs, below, operator, above, alg; backend, allocator
            )
        else
            @timeit sub_timeroutput "right_envs" compute_rightenvs!(
                envs, below, operator, above, alg; backend, allocator
            )
        end
        merge_subtimer!(timeroutput, sub_timeroutput; tree_point)
    end
    normalize!(envs, below, operator, above)
    compact_environments!(envs)

    return envs
end

# InfiniteMPO environments
# ------------------------
function initialize_environments(
        below::InfiniteMPS, operator::InfiniteMPO, above::InfiniteMPS = below
    )
    L = check_length(below, operator, above)
    GLs = PeriodicVector([randomize!(allocate_GL(below, operator, above, i)) for i in 1:L])
    GRs = PeriodicVector([randomize!(allocate_GR(below, operator, above, i)) for i in 1:L])
    return GLs, GRs
end

function compute_leftenvs!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPO, above::InfiniteMPS,
        alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    # compute eigenvector
    T = TransferMatrix(above.AL, operator, below.AL; backend, allocator)
    λ, GL = fixedpoint(flip(T), envs.GLs[1], :LM, alg, allocator)
    copy!(envs.GLs[1], GL)
    # push through unitcell
    for i in 2:length(operator)
        Tᵢ = TransferMatrix(above.AL[i - 1], operator[i - 1], below.AL[i - 1]; backend, allocator)
        transfer_into!(envs.GLs[i], flip(Tᵢ), envs.GLs[i - 1])
    end
    return λ, envs
end

function compute_rightenvs!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPO, above::InfiniteMPS,
        alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    # compute eigenvector
    T = TransferMatrix(above.AR, operator, below.AR; backend, allocator)
    λ, GR = fixedpoint(T, envs.GRs[end], :LM, alg, allocator)
    copy!(envs.GRs[end], GR)
    # push through unitcell
    for i in reverse(1:(length(operator) - 1))
        Tᵢ = TransferMatrix(above.AR[i + 1], operator[i + 1], below.AR[i + 1]; backend, allocator)
        transfer_into!(envs.GRs[i], Tᵢ, envs.GRs[i + 1])
    end
    return λ, envs
end

# normalization convention of the environments:
# - normalize the right environment to have norm 1
# - normalize the left environment to have overlap 1
# this avoids catastrophic blow-up of norms, while keeping the total normalized
# and does not lead to issues for negative overlaps and real entries.
function TensorKit.normalize!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPO, above::InfiniteMPS
    )
    for i in 1:length(operator)
        normalize!(envs.GRs[i])
        λ = dot(below.C[i], C_projection(i, below, operator, above, envs))
        scale!(envs.GLs[i + 1], inv(λ))
    end
    return envs
end

# InfiniteMPOHamiltonian environments
# -----------------------------------
function initialize_environments(
        below::InfiniteMPS, operator::InfiniteMPOHamiltonian, above::InfiniteMPS = below
    )
    L = check_length(above, operator, below)
    GLs = PeriodicVector([allocate_GL(below, operator, above, i) for i in 1:L])
    GRs = PeriodicVector([allocate_GR(below, operator, above, i) for i in 1:L])

    # GL = (1, 0, 0)
    GL = first(GLs)
    for i in 1:length(GL)
        if i == 1
            GL[i] = isomorphism(storagetype(GL), space(GL[i]))
        else
            fill!(GL[i], zero(scalartype(GL)))
        end
    end

    # GR = (0, 0, 1)^T
    GR = last(GRs)
    for i in 1:length(GR)
        if i == length(GR)
            GR[i] = isomorphism(storagetype(GR), space(GR[i]))
        else
            fill!(GR[i], zero(scalartype(GR)))
        end
    end

    return GLs, GRs
end

# The diagonal MPO entries `operator[site][i, 1, 1, i]` over the unit cell, for the transfer
# matrix of the linear problem of level `i`. Scalar multiples of the identity are kept as
# `BraidingTensor`s, and their scalars are factored out of the (linear) product transfer matrix
# into `λ`, such that `TransferMatrix(A, diag, A) * λ` is the transfer matrix of the diagonal.
function _diagonal_entries(operator::InfiniteMPOHamiltonian, i::Int)
    K = CartesianIndex(i, 1, 1, i)
    λ = one(scalartype(operator))
    diag = Vector{Any}(undef, length(operator))
    for site in eachindex(diag)
        W = operator[site]
        if haskey(W, K)
            O, c = _jordan_entry(W, K)
            λ *= c
            diag[site] = O
        else
            diag[site] = W[K] # zero tensor
        end
    end
    return map(identity, diag), λ
end

function compute_leftenvs!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPOHamiltonian, above::InfiniteMPS,
        alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    L = check_length(below, above, operator)
    GLs = envs.GLs
    vsize = length(first(GLs))

    @assert above === below "not implemented"

    ρ_left = l_LL(above)
    ρ_right = r_LL(above)

    # the start element
    # TODO: check if this is necessary
    # leftutil = similar(above.AL[1], space(GL[1], 2)[1])
    # fill_data!(leftutil, one)
    # @plansor backend = backend allocator = allocator GL[1][1][-1 -2; -3] = ρ_left[-1; -3] * leftutil[-2]

    (L > 1) && left_cyclethrough!(1, GLs, below, operator, above; backend, allocator)

    for i in 2:vsize
        with_scratch_copy(GLs[1][i], allocator) do prev
            zerovector!(GLs[1][i])
            left_cyclethrough!(i, GLs, below, operator, above; backend, allocator)

            if isidentitylevel(operator, i) # identity matrices; do the hacky renormalization
                T = regularize(TransferMatrix(above.AL, below.AL; backend, allocator), ρ_left, ρ_right)
                x, convhist = linsolve_scratch(flip(T), GLs[1][i], prev, alg, 1, -1, allocator)
                copy!(GLs[1][i], x)
                convhist.converged == 0 &&
                    @warn "GL$i failed to converge: normres = $(convhist.normres)"

                (L > 1) && left_cyclethrough!(i, GLs, below, operator, above; backend, allocator)

                # go through the unitcell, again subtracting fixpoints
                for site in 1:L
                    @plansor backend = backend allocator = allocator GLs[site][i][-1 -2; -3] -= GLs[site][i][1 -2; 2] *
                        r_LL(above, site - 1)[2; 1] * l_LL(above, site)[-1; -3]
                end

            else
                if !isemptylevel(operator, i)
                    diag, λ = _diagonal_entries(operator, i)
                    T = TransferMatrix(above.AL, diag, below.AL; backend, allocator)
                    x, convhist = linsolve_scratch(flip(T), GLs[1][i], prev, alg, 1, -λ, allocator)
                    copy!(GLs[1][i], x)
                    convhist.converged == 0 &&
                        @warn "GL$i failed to converge: normres = $(convhist.normres)"
                end
                (L > 1) && left_cyclethrough!(i, GLs, below, operator, above; backend, allocator)
            end
        end
    end

    return GLs
end

function left_cyclethrough!(
        index::Int, GL,
        below::InfiniteMPS, H::InfiniteMPOHamiltonian, above::InfiniteMPS = below;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    # GL[site + 1][index] = ∑_{j ≤ index} GL[site][j] * T(AL, H[site][j, 1, 1, index], AL),
    # accumulated in place into the existing destination block, visiting only the nonzero
    # MPO entries and without materializing identities or slices of the environments
    for site in eachindex(GL)
        W = H[site]
        src = GL[site]
        # for a single-site unit cell the destination is one of the sources
        dst = length(GL) == 1 ? similar(src[index]) : GL[site + 1][index]
        zerovector!(dst)
        for j in 1:index
            K = CartesianIndex(j, 1, 1, index)
            haskey(W, K) || continue
            O, c = _jordan_entry(W, K)
            transfer_left!(
                dst, src[j], O, above.AL[site], below.AL[site], c, One(); backend, allocator
            )
        end
        length(GL) == 1 && copy!(GL[site + 1][index], dst)
    end
    return GL
end

function compute_rightenvs!(
        envs::InfiniteEnvironments,
        below::InfiniteMPS, operator::InfiniteMPOHamiltonian, above::InfiniteMPS,
        alg;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    L = check_length(above, operator, below)
    GRs = envs.GRs
    vsize = length(last(GRs))

    @assert above === below "not implemented"

    ρ_left = l_RR(above)
    ρ_right = r_RR(above)

    # the start element
    # TODO: check if this is necessary
    # rightutil = similar(state.AL[1], space(GR[end], 2)[end])
    # fill_data!(rightutil, one)
    # @plansor backend = backend allocator = allocator GR[end][end][-1 -2; -3] = r_RR(state)[-1; -3] * rightutil[-2]

    (L > 1) && right_cyclethrough!(vsize, GRs, below, operator, above; backend, allocator) # populate other sites

    for i in (vsize - 1):-1:1
        with_scratch_copy(GRs[end][i], allocator) do prev
            zerovector!(GRs[end][i])
            right_cyclethrough!(i, GRs, below, operator, above; backend, allocator)

            if isidentitylevel(operator, i) # identity matrices; do the hacky renormalization
                # subtract fixpoints
                T = regularize(TransferMatrix(above.AR, below.AR; backend, allocator), ρ_left, ρ_right)
                x, convhist = linsolve_scratch(T, GRs[end][i], prev, alg, 1, -1, allocator)
                copy!(GRs[end][i], x)
                convhist.converged == 0 &&
                    @warn "GR$i failed to converge: normres = $(convhist.normres)"

                L > 1 && right_cyclethrough!(i, GRs, below, operator, above; backend, allocator)

                # go through the unitcell, again subtracting fixpoints
                for site in 1:L
                    @plansor backend = backend allocator = allocator GRs[site][i][-1 -2; -3] -= GRs[site][i][1 -2; 2] *
                        l_RR(above, site + 1)[2; 1] * r_RR(above, site)[-1; -3]
                end
            else
                if !isemptylevel(operator, i)
                    diag, λ = _diagonal_entries(operator, i)
                    T = TransferMatrix(above.AR, diag, below.AR; backend, allocator)
                    x, convhist = linsolve_scratch(T, GRs[end][i], prev, alg, 1, -λ, allocator)
                    copy!(GRs[end][i], x)
                    convhist.converged == 0 &&
                        @warn "GR$i failed to converge: normres = $(convhist.normres)"
                end

                (L > 1) && right_cyclethrough!(i, GRs, below, operator, above; backend, allocator)
            end
        end
    end

    return GRs
end

function right_cyclethrough!(
        index::Int, GR,
        below::InfiniteMPS, operator::InfiniteMPOHamiltonian, above::InfiniteMPS = below;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    # GR[site - 1][index] = ∑_{j ≥ index} T(AR, H[site][index, 1, 1, j], AR) * GR[site][j],
    # accumulated in place (see `left_cyclethrough!`)
    for site in reverse(eachindex(GR))
        W = operator[site]
        src = GR[site]
        dst = length(GR) == 1 ? similar(src[index]) : GR[site - 1][index]
        zerovector!(dst)
        for j in index:length(src)
            K = CartesianIndex(index, 1, 1, j)
            haskey(W, K) || continue
            O, c = _jordan_entry(W, K)
            transfer_right!(
                dst, src[j], O, above.AR[site], below.AR[site], c, One(); backend, allocator
            )
        end
        length(GR) == 1 && copy!(GR[site - 1][index], dst)
    end
    return GR
end

# no normalization necessary -- for consistant interface
function TensorKit.normalize!(
        envs::InfiniteEnvironments, below::InfiniteMPS,
        operator::InfiniteMPOHamiltonian, above::InfiniteMPS
    )
    return envs
end

# Transfer operations
# -------------------

function transfer_leftenv!(
        envs::InfiniteEnvironments, below, operator, above, site::Int;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    T = TransferMatrix(
        above.AL[site - 1], operator[site - 1], below.AL[site - 1]; backend, allocator
    )
    update_slot!(envs.storage, envs.GLs, site, flip(T), envs.GLs[site - 1])
    return envs
end

function transfer_rightenv!(
        envs::InfiniteEnvironments, below, operator, above, site::Int;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    T = TransferMatrix(
        above.AR[site + 1], operator[site + 1], below.AR[site + 1]; backend, allocator
    )
    update_slot!(envs.storage, envs.GRs, site, T, envs.GRs[site + 1])
    return envs
end
