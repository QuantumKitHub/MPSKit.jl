"""
$(TYPEDEF)

Variational optimization algorithm for uniform matrix product states, based on the combination of DMRG with matrix product state tangent space concepts.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref) and [`leading_boundary`](@ref).

# References

* [Zauner-Stauber et al. Phys. Rev. B 97 (2018)](@cite zauner-stauber2018)
* [Vanderstraeten et al. SciPost Phys. Lect. Notes 7 (2019)](@cite vanderstraeten2019)
"""
@kwdef struct VUMPS{F, B} <: Algorithm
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

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve = Defaults.alg_eigsolve()

    "algorithm used for the MPS environments"
    alg_environments = Defaults.alg_environments()

    "callback function applied after each iteration, of signature `finalize(iter, ψ, H, envs) -> ψ, envs`"
    finalize::F = Defaults._finalize

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    "run the `AC` and `C` fixed-point (eigensolver) steps of each site in parallel"
    parallel::Bool = true

    "update the sites one at a time, regauging the MPS and recalculating the environments after each site"
    sequential::Bool = false

    function VUMPS(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_environments,
            finalize::F, backend::B, parallel = true, sequential = false
        ) where {F, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        return new{F, B}(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_environments,
            finalize, backend, parallel, sequential
        )
    end
end

# Internal state of the VUMPS algorithm
struct VUMPSState{S, O, E, T}
    mps::S
    operator::O
    envs::E
    iter::Int
    ϵ::Float64
    which::Symbol
    timeroutput::T
end

function find_groundstate(
        mps::InfiniteMPS, operator, alg::VUMPS, envs...
    )
    return dominant_eigsolve(operator, mps, alg, envs...; which = :SR)
end

# logged value: the energy for `find_groundstate`, the eigenvalue for `leading_boundary`
vumps_objective(mps, operator, envs) = expectation_value(mps, operator, envs)
vumps_objective(mps::MultilineMPS, operator, envs) = leading_eigenvalue(mps, operator, envs)

function dominant_eigsolve(
        operator, mps, alg::VUMPS, envs = environments(mps, operator, mps, alg.alg_environments);
        which
    )
    log = IterLog(alg)
    timeroutput = alg.verbosity > 3 ? TimerOutput("VUMPS") : NoTimerOutput()
    iter = 0

    mps = copy(mps)
    ϵ = calc_galerkin(
        mps, operator, mps, envs;
        alg.backend, allocator = default_allocator(mps, SerialScheduler())
    )
    alg_environments = adapt_solver(alg.alg_environments; iter, g_global = ϵ)
    recalculate!(
        envs, mps, operator, mps, alg_environments;
        timeroutput, alg.backend
    )

    state = VUMPSState(mps, operator, envs, iter, ϵ, which, timeroutput)
    it = IterativeSolver(alg, state)

    result = with_verbosity(; alg.verbosity) do
        @log_initialization loginit!(log, ϵ, vumps_objective(mps, operator, envs))

        for (mps, envs, ϵ) in it
            if ϵ ≤ alg.tol && it.iter ≥ alg.miniter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_convergence logfinish!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
                return mps, envs, AlgorithmInfo(; converged = true, galerkin = ϵ, numiter = it.iter)
            end
            if it.iter ≥ alg.maxiter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_nonconvergence logcancel!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
                return mps, envs, AlgorithmInfo(; converged = false, galerkin = ϵ, numiter = it.iter)
            end
            @log_iteration logiter!(log, it.iter, ϵ, vumps_objective(mps, operator, envs))
        end

        # this should never be reached
        return it.state.mps, it.state.envs, it.state.ϵ
    end

    return result
end

function Base.iterate(it::IterativeSolver{<:VUMPS}, state::VUMPSState)
    timeroutput = state.timeroutput
    if it.sequential
        mps, envs = sequential_step!(it, state)
    else
        ACs = @timeit timeroutput "localupdate (parallel)" localupdate_step!(it, state)
        mps = @timeit timeroutput "gauge" gauge_step!(it, state, ACs)
        envs = @timeit timeroutput "envs (parallel)" envs_step!(it, state, mps)
    end

    # finalizer step
    mps, envs = @timeit timeroutput "finalize" it.finalize(
        state.iter, mps, state.operator, envs
    )::typeof((mps, envs))

    # error criterion
    ϵ = @timeit timeroutput "calc_galerkin" calc_galerkin(
        mps, state.operator, mps, envs;
        it.backend, allocator = default_allocator(mps, SerialScheduler())
    )

    # update state
    it.state = VUMPSState(
        mps, state.operator, envs, state.iter + 1, ϵ, state.which, timeroutput,
    )

    return (mps, envs, ϵ), it.state
end

# Update the sites one by one, regauging the MPS and recalculating the environments
# after each site before moving on to the next one.
function sequential_step!(it::IterativeSolver{<:VUMPS}, state)
    timeroutput = state.timeroutput
    mps, envs = state.mps, state.envs
    for site in eachsite(mps)
        substate = VUMPSState(
            mps, state.operator, envs, state.iter, state.ϵ, state.which, timeroutput
        )
        ACs = @timeit timeroutput "localupdate" localupdate_step!(
            it, substate; sites = (site,)
        )
        mps = @timeit timeroutput "gauge" gauge_step!(it, substate, ACs)
        envs = @timeit timeroutput "envs" envs_step!(it, substate, mps)
    end
    return mps, envs
end

function localupdate_step!(
        it::IterativeSolver{<:VUMPS}, state, scheduler = Defaults.scheduler[];
        sites = eachsite(state.mps)
    )
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    alg_eigsolve = adapt_solver(it.alg_eigsolve; iter = state.iter, g_global = state.ϵ)
    alg_orth = alg_gauge.alg_orth

    mps = state.mps
    src_Cs = mps isa Multiline ? eachcol(mps.C) : mps.C
    src_ACs = mps isa Multiline ? eachcol(mps.AC) : mps.AC
    ACs = mps.AL
    dst_ACs = mps isa Multiline ? eachcol(ACs) : ACs

    tree_point = timer_treepoint(state.timeroutput)
    allocator = default_allocator(mps, scheduler)
    tforeach(sites; scheduler) do site
        sub_timeroutput = subtimer(state.timeroutput)
        dst_ACs[site] = _localupdate_vumps_step!(
            site, mps, state.operator, state.envs, src_ACs[site], src_Cs[site];
            alg_orth, state.which, alg_eigsolve,
            timeroutput = sub_timeroutput, it.backend, allocator,
            it.parallel, scheduler,
        )
        merge_subtimer!(state.timeroutput, sub_timeroutput; tree_point)
    end

    return ACs
end

function _localupdate_vumps_step!(
        site, mps, operator, envs, AC₀, C₀;
        alg_orth = Defaults.alg_orth(),
        alg_eigsolve = Defaults.eigsolver, which,
        timeroutput = NoTimerOutput(),
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator(),
        parallel::Bool = true, scheduler = Defaults.scheduler[],
    )
    function AC_step(timeroutput, allocator)
        local AC
        @timeit timeroutput "AC_eigsolve" begin
            Hac = AC_hamiltonian(site, mps, operator, mps, envs; backend, allocator)
            _, AC = fixedpoint(Hac, AC₀, which, alg_eigsolve)
        end
        return AC
    end
    function C_step(timeroutput, allocator)
        local C
        @timeit timeroutput "C_eigsolve" begin
            Hc = C_hamiltonian(site, mps, operator, mps, envs; backend, allocator)
            _, C = fixedpoint(Hc, C₀, which, alg_eigsolve)
        end
        return C
    end

    if parallel
        # the two solves run concurrently, so they cannot share a (non-thread-safe) buffer
        tree_point = timer_treepoint(timeroutput)
        sub_timeroutputs = (subtimer(timeroutput), subtimer(timeroutput))
        results = Vector{Any}(undef, 2)
        tforeach(1:2; scheduler) do i
            local_allocator = default_allocator(mps, scheduler)
            results[i] = i == 1 ? AC_step(sub_timeroutputs[1], local_allocator) :
                C_step(sub_timeroutputs[2], local_allocator)
        end
        foreach(sub -> merge_subtimer!(timeroutput, sub; tree_point), sub_timeroutputs)
        AC, C = results
    else
        AC = AC_step(timeroutput, allocator)
        C = C_step(timeroutput, allocator)
    end
    return regauge!(AC, C; alg = alg_orth)
end

function gauge_step!(it::IterativeSolver{<:VUMPS}, state, ACs::AbstractVector)
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    # the gauge sweep is serial, so safe to use non-threadsafe allocator
    allocator = default_allocator(state.mps, SerialScheduler())
    mps = gaugefix!(
        state.mps, ACs, state.mps.C[end];
        order = :R, timeroutput = state.timeroutput, it.backend, allocator, alg_gauge...,
    )
    mul!.(mps.AC, mps.AL, mps.C)
    return mps
end
function gauge_step!(it::IterativeSolver{<:VUMPS}, state, ACs::AbstractMatrix)
    alg_gauge = adapt_solver(it.alg_gauge; iter = state.iter, g_global = state.ϵ)
    return MultilineMPS(ACs, @view(state.mps.C[:, end]); alg_gauge.tol, alg_gauge.maxiter, alg_gauge.alg_orth)
end

function envs_step!(it::IterativeSolver{<:VUMPS}, state, mps)
    alg_environments = adapt_solver(it.alg_environments; iter = state.iter, g_global = state.ϵ)
    return recalculate!(
        state.envs, mps, state.operator, mps, alg_environments;
        state.timeroutput, it.backend
    )
end
