"""
$(TYPEDEF)

Power method algorithm for finding dominant eigenvectors of infinite MPOs.
This method works by iteratively approximating the product of an operator and a state
with a new state of the same bond dimension.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`leading_boundary`](@ref) and [`approximate`](@ref).

# References

* [Vanhecke et al. SciPost Phys. Core 4 (2021)](@cite vanhecke2021)
"""
@kwdef struct VOMPS{F, B} <: Algorithm
    "convergence tolerance on the Galerkin error, see [Ground state accuracy](@ref)"
    tol::Float64 = Defaults.tol

    "maximal amount of iterations"
    maxiter::Int = Defaults.maxiter

    "minimal amount of iterations"
    miniter::Int = 1

    "setting for how much information is displayed"
    verbosity::Int = Defaults.verbosity

    "algorithm used for gauging the `InfiniteMPS`"
    alg_gauge = Defaults.alg_gauge()

    "algorithm used for the MPS environments"
    alg_environments = Defaults.alg_environments()

    "callback function applied after each iteration, of signature `finalize(iter, ψ, H, envs) -> ψ, envs`"
    finalize::F = Defaults._finalize

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    function VOMPS(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_environments, finalize::F, backend::B
        ) where {F, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        return new{F, B}(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_environments, finalize, backend
        )
    end
end

# Internal state of the VOMPS algorithm
struct VOMPSState{S, O, E, A}
    mps::S
    operator::O
    envs::E
    iter::Int
    ϵ::Float64
    "scratch space of the serial parts of an iteration, reused between iterations"
    scratch::A
end

function leading_boundary(
        ψ::InfiniteMultilineMPS, O::InfiniteMultilineMPO, alg::Union{VOMPS, VUMPS},
        envs...
    )
    return dominant_eigsolve(O, ψ, alg, envs...; which = :LM)
end

function dominant_eigsolve(
        operator, mps, alg::VOMPS, envs = environments(mps, operator, mps, alg.alg_environments; storage = MemoryStorage());
        which
    )
    @assert which === :LM "VOMPS only supports the LM eigenvalue problem"
    log = IterLog(alg)
    iter = 0
    scratch = default_allocator(mps, SerialScheduler())
    ϵ = calc_galerkin(mps, operator, mps, envs; alg.backend, allocator = scratch)
    alg_environments = adapt_solver(alg.alg_environments; iter, g_global = ϵ)
    recalculate!(envs, mps, operator, mps, alg_environments)

    state = VOMPSState(mps, operator, envs, iter, ϵ, scratch)
    it = IterativeSolver(alg, state)

    return with_verbosity(; alg.verbosity) do
        @log_initialization loginit!(log, ϵ, leading_eigenvalue(mps, operator, envs))

        for (mps, envs, ϵ) in it
            if ϵ ≤ alg.tol && it.iter ≥ alg.miniter
                @log_convergence logfinish!(log, it.iter, ϵ, leading_eigenvalue(mps, operator, envs))
                return mps, envs, AlgorithmInfo(; converged = true, galerkin = ϵ, numiter = it.iter)
            end
            if it.iter ≥ alg.maxiter
                @log_nonconvergence logcancel!(log, it.iter, ϵ, leading_eigenvalue(mps, operator, envs))
                return mps, envs, AlgorithmInfo(; converged = false, galerkin = ϵ, numiter = it.iter)
            end
            @log_iteration logiter!(log, it.iter, ϵ, leading_eigenvalue(mps, operator, envs))
        end

        # this should never be reached
        return it.state.mps, it.state.envs, it.state.ϵ
    end
end

function Base.iterate(it::IterativeSolver{<:VOMPS}, state::VOMPSState)
    ACs = localupdate_step!(it, state)
    mps = gauge_step!(it, state, ACs)
    envs = envs_step!(it, state, mps)

    # finalizer step
    mps, envs = it.finalize(state.iter, mps, state.operator, envs)::typeof((mps, envs))

    # error criterion
    ϵ = calc_galerkin(mps, state.operator, mps, envs; it.backend, allocator = state.scratch)

    # update state
    it.state = VOMPSState(mps, state.operator, envs, state.iter + 1, ϵ, state.scratch)

    return (mps, envs, ϵ), it.state
end

function localupdate_step!(
        it::IterativeSolver{<:VOMPS}, state, scheduler = Defaults.scheduler[]
    )
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    alg_orth = alg_gauge.alg_orth
    mps = state.mps
    ACs = similar(mps.AC)
    dst_ACs = state.mps isa Multiline ? eachcol(ACs) : ACs

    allocator = _vomps_allocator(state, scheduler)
    tforeach(eachsite(mps); scheduler) do site
        dst_ACs[site] = _localupdate_vomps_step!(
            site, mps, state.operator, state.envs;
            alg_orth, it.backend, allocator
        )
        return nothing
    end

    return ACs
end

# the persistent scratch space may only serve the sites if they are not run concurrently
_vomps_allocator(state::VOMPSState, ::SerialScheduler) = state.scratch
_vomps_allocator(state::VOMPSState, scheduler) = default_allocator(state.mps, scheduler)

function _localupdate_vomps_step!(
        site, mps, operator, envs; alg_orth = Defaults.alg_orth(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    AC = AC_projection(site, mps, operator, mps, envs; backend, allocator)
    C = C_projection(site, mps, operator, mps, envs; backend, allocator)
    return regauge!(AC, C; alg = alg_orth)
end

function gauge_step!(it::IterativeSolver{<:VOMPS}, state, ACs::AbstractVector)
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    return InfiniteMPS(ACs, state.mps.C[end]; alg_gauge...)
end
function gauge_step!(it::IterativeSolver{<:VOMPS}, state, ACs::AbstractMatrix)
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    return MultilineMPS(ACs, @view(state.mps.C[:, end]); alg_gauge...)
end

function envs_step!(it::IterativeSolver{<:VOMPS}, state, mps)
    alg_environments = adapt_solver(it.alg_environments; iter = state.iter, g_global = state.ϵ)
    return recalculate!(state.envs, mps, state.operator, mps, alg_environments)
end
