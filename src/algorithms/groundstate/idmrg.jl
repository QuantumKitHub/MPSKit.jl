"""
$(TYPEDEF)

Single site infinite DMRG algorithm for finding the dominant eigenvector.

# Fields

$(TYPEDFIELDS)

# Environments

The environments may be stored with [`DiskStorage`](@ref MPSKit.DiskStorage), by passing them as
`envs = environments(mps, operator, mps; storage = DiskStorage())`. A sweep only touches the environments
of one or two sites at a time, so idle environments can be paged out, and they are compacted into the
memory-mapped buffer after every iteration. The results are identical to those with `MemoryStorage`.

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref), [`leading_boundary`](@ref), and [`approximate`](@ref).
"""
@kwdef struct IDMRG{A, B} <: Algorithm
    "convergence tolerance on the change of the center bond tensor over a sweep, see [Ground state accuracy](@ref)"
    tol::Float64 = Defaults.tol

    "maximal amount of iterations"
    maxiter::Int = Defaults.maxiter

    "minimal amount of iterations"
    miniter::Int = 1

    "setting for how much information is displayed"
    verbosity::Int = Defaults.verbosity

    "algorithm used for gauging the MPS"
    alg_gauge = Defaults.alg_gauge()

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve::A = Defaults.alg_eigsolve()

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    function IDMRG(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve::A, backend::B
        ) where {A, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        return new{A, B}(tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, backend)
    end
end

"""
$(TYPEDEF)

Two-site infinite DMRG algorithm for finding the dominant eigenvector.

# Fields

$(TYPEDFIELDS)

# Environments

The environments may be stored with [`DiskStorage`](@ref MPSKit.DiskStorage), by passing them as
`envs = environments(mps, operator, mps; storage = DiskStorage())`. A sweep only touches the environments
of one or two sites at a time, so idle environments can be paged out, and they are compacted into the
memory-mapped buffer after every iteration. The results are identical to those with `MemoryStorage`.

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref), [`leading_boundary`](@ref), and [`approximate`](@ref).
"""
@kwdef struct IDMRG2{A, S, B} <: Algorithm
    "convergence tolerance on the change of the center bond tensor over a sweep, see [Ground state accuracy](@ref)"
    tol::Float64 = Defaults.tol

    "maximal amount of iterations"
    maxiter::Int = Defaults.maxiter

    "minimal amount of iterations"
    miniter::Int = 1

    "setting for how much information is displayed"
    verbosity::Int = Defaults.verbosity

    "algorithm used for gauging the MPS"
    alg_gauge = Defaults.alg_gauge()

    "algorithm used for the eigenvalue solvers"
    alg_eigsolve::A = Defaults.alg_eigsolve()

    "algorithm used for the singular value decomposition"
    alg_svd::S = Defaults.alg_svd()

    "algorithm used for [truncation](@extref MatrixAlgebraKit.TruncationStrategy) of the two-site update"
    trunc::TruncationStrategy

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()

    function IDMRG2(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve::A, alg_svd::S, trunc,
            backend::B
        ) where {A, S, B}
        check_miniter(maxiter, miniter)
        check_tol(tol)
        return new{A, S, B}(
            tol, maxiter, miniter, verbosity, alg_gauge, alg_eigsolve, alg_svd, trunc, backend
        )
    end
end

# Internal state of the IDMRG/IDMRG2 algorithms
struct IDMRGState{S, O, E, V, T, TO, A}
    mps::S
    operator::O
    envs::E
    iter::Int
    ϵ::Float64 # TODO: Could be any <:Real
    truncation_errors::V
    energy::T
    timeroutput::TO
    allocator::A
end
function IDMRGState{T}(
        mps::S, operator::O, envs::E, iter::Int, ϵ::Float64,
        truncation_errors::V, energy,
        timeroutput::TO, allocator::A,
    ) where {S, O, E, V, T, TO, A}
    return IDMRGState{S, O, E, V, T, TO, A}(
        mps, operator, envs, iter, ϵ, truncation_errors, T(energy), timeroutput, allocator
    )
end

function find_groundstate(mps, operator, alg::alg_type, envs = environments(mps, operator, mps)) where {alg_type <: Union{<:IDMRG, <:IDMRG2}}
    return _find_groundstate_idmrg(mps, operator, alg, envs)
end

function _find_groundstate_idmrg(mps, operator, alg::alg_type, envs) where {alg_type <: Union{<:IDMRG, <:IDMRG2}}
    (length(mps) ≤ 1 && alg isa IDMRG2) && throw(ArgumentError("unit cell should be >= 2"))
    name = alg isa IDMRG ? "IDMRG" : "IDMRG2"
    log = IterLog(alg)
    timeroutput = alg.verbosity > 3 ? TimerOutput(name) : NoTimerOutput()
    mps = copy(mps)
    iter = 0
    # the sweeps are serial, so one allocator serves the whole solve
    allocator = default_allocator(mps, SerialScheduler())
    ϵ = calc_galerkin(mps, operator, mps, envs; alg.backend, allocator)
    E = zero(TensorOperations.promote_contract(scalartype(mps), scalartype(operator)))

    with_verbosity(; alg.verbosity) do
        @log_initialization begin
            E = expectation_value(mps, operator, envs)
            loginit!(log, ϵ, E)
        end
    end

    ϵ_truncs = zeros(real(scalartype(mps)), length(mps))
    state = IDMRGState(mps, operator, envs, iter, ϵ, ϵ_truncs, E, timeroutput, allocator)
    it = IterativeSolver(alg, state)

    return with_verbosity(; alg.verbosity) do
        for (mps, envs, ϵ, ΔE) in it
            if ϵ ≤ alg.tol && it.iter ≥ alg.miniter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_convergence logfinish!(log, it.iter, ϵ, ΔE)
                break
            end
            if it.iter ≥ alg.maxiter
                @info TimerReport(timeroutput) _group = :mpskit_timing
                @log_nonconvergence logcancel!(log, it.iter, ϵ, ΔE)
                break
            end
            @log_iteration logiter!(log, it.iter, ϵ, ΔE)
        end

        alg_gauge = adapt_solver(alg.alg_gauge; iter = it.state.iter, g_global = it.state.ϵ)
        ψ′ = InfiniteMPS(it.state.mps.AR; alg_gauge.tol, alg_gauge.maxiter)
        envs = recalculate!(it.state.envs, ψ′, it.state.operator, ψ′; alg.backend)
        info = AlgorithmInfo(;
            converged = it.state.ϵ <= alg.tol, bondresidual = it.state.ϵ,
            truncation_errors = alg isa IDMRG2 ? it.state.truncation_errors : nothing,
            numiter = it.state.iter
        )
        return ψ′, envs, info
    end
end

function Base.iterate(
        it::IterativeSolver{alg_type}, state::IDMRGState{<:InfiniteMPS, <:Any, <:Any, <:Any, T}
    ) where {alg_type <: Union{<:IDMRG, <:IDMRG2}, T}
    timeroutput = state.timeroutput
    ϵ_truncs = zero(state.truncation_errors) # fresh each sweep, filled by the sweep itself
    mps, envs, C_old, E_new = @timeit timeroutput "localupdate" localupdate_step!(it, state, ϵ_truncs)

    # a sweep that changes bond spaces leaves replaced environment tensors on the heap; move
    # them back into the buffer of DiskStorage (this is cheap, and a no-op for MemoryStorage)
    @timeit timeroutput "compact_envs" compact_environments!(envs)

    # error criterion
    ϵ = bond_change(C_old, mps.C[0])

    # New energy
    ΔE = (E_new - state.energy) / 2
    (alg_type <: IDMRG2 && length(mps) == 2) && (ΔE /= 2) # This extra factor gives the correct energy per unit cell. I have no clue why right now.

    # update state
    it.state = IDMRGState{T}(
        mps, state.operator, envs, state.iter + 1, ϵ, ϵ_truncs, E_new, timeroutput, state.allocator,
    )

    return (mps, envs, ϵ, ΔE), it.state
end

function localupdate_step!(
        it::IterativeSolver{<:IDMRG}, state, ϵ_truncs
    )
    alg_eigsolve = adapt_solver(it.alg_eigsolve; iter = state.iter, g_global = state.ϵ)
    return _localupdate_sweep_idmrg!(
        state.mps, state.operator, state.envs, alg_eigsolve, state.timeroutput;
        it.backend, state.allocator,
    )
end

function localupdate_step!(
        it::IterativeSolver{<:IDMRG2}, state, ϵ_truncs
    )
    alg_eigsolve = adapt_solver(it.alg_eigsolve; iter = state.iter, g_global = state.ϵ)
    return _localupdate_sweep_idmrg2!(
        state.mps, state.operator, state.envs, alg_eigsolve,
        it.trunc, it.alg_svd, state.timeroutput, ϵ_truncs;
        it.backend, state.allocator,
    )
end

function _localupdate_sweep_idmrg!(
        ψ, H, envs, alg_eigsolve, timeroutput;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    local E
    C_old = ψ.C[0]
    # left to right sweep
    for pos in 1:length(ψ)
        @timeit timeroutput "AC_eigsolve" begin
            h = AC_hamiltonian(pos, ψ, H, ψ, envs; backend, allocator)
            _, ψ.AC[pos] = fixedpoint(h, ψ.AC[pos], :SR, alg_eigsolve, allocator)
        end
        @timeit timeroutput "ortho_step" begin
            if pos == length(ψ)
                # AC needed in next sweep
                ψ.AL[pos], ψ.C[pos] = left_orth(ψ.AC[pos]; positive = true)
            else
                ψ.AL[pos], ψ.C[pos] = left_orth!(ψ.AC[pos]; positive = true)
            end
        end
        @timeit timeroutput "transfer_env" transfer_leftenv!(envs, ψ, H, ψ, pos + 1; backend, allocator)
    end

    # right to left sweep
    for pos in length(ψ):-1:1
        @timeit timeroutput "AC_eigsolve" begin
            h = AC_hamiltonian(pos, ψ, H, ψ, envs; backend, allocator)
            E, ψ.AC[pos] = fixedpoint(h, ψ.AC[pos], :SR, alg_eigsolve, allocator)
        end
        @timeit timeroutput "ortho_step" begin
            ψ.C[pos - 1], temp = right_orth!(_transpose_tail(ψ.AC[pos]; copy = (pos == 1)); positive = true)
            ψ.AR[pos] = _transpose_front(temp)
        end
        @timeit timeroutput "transfer_env" transfer_rightenv!(envs, ψ, H, ψ, pos - 1; backend, allocator)
    end
    return ψ, envs, C_old, E
end

function _localupdate_sweep_idmrg2!(
        ψ, H, envs, alg_eigsolve, alg_trunc, alg_svd, timeroutput, ϵ_truncs::AbstractVector;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    # @timeit wraps its body in try-finally, which is a new lexical scope: declare locals
    # at function scope so values can flow between consecutive @timeit blocks.
    local ac2′, c, E
    # sweep from left to right
    for pos in 1:(length(ψ) - 1)
        @timeit timeroutput "AC2_eigsolve" begin
            ac2 = AC2(ψ, pos; kind = :ACAR)
            h_ac2 = AC2_hamiltonian(pos, ψ, H, ψ, envs; backend, allocator)
            _, ac2′ = fixedpoint(h_ac2, ac2, :SR, alg_eigsolve, allocator)
        end
        @timeit timeroutput "svd_trunc" begin
            al, c, ar, ϵ_truncs[pos] = svd_trunc!(ac2′; trunc = alg_trunc, alg = alg_svd)
            normalize!(c)

            ψ.AL[pos] = al
            ψ.C[pos] = complex(c)
            ψ.AR[pos + 1] = _transpose_front(ar)
            ψ.AC[pos + 1] = _transpose_front(c * ar)
        end
        @timeit timeroutput "transfer_env" begin
            transfer_leftenv!(envs, ψ, H, ψ, pos + 1; backend, allocator)
            transfer_rightenv!(envs, ψ, H, ψ, pos; backend, allocator)
        end
    end

    # update the edge
    ψ.AL[end] = ψ.AC[end] / ψ.C[end]
    ψ.AC[1] = _mul_tail(ψ.AL[1], ψ.C[1])
    @timeit timeroutput "AC2_eigsolve" begin
        ac2 = AC2(ψ, 0; kind = :ALAC)
        h_ac2 = AC2_hamiltonian(0, ψ, H, ψ, envs; backend, allocator)
        _, ac2′ = fixedpoint(h_ac2, ac2, :SR, alg_eigsolve, allocator)
    end
    @timeit timeroutput "svd_trunc" begin
        al, c, ar, ϵ_truncs[end] = svd_trunc!(ac2′; trunc = alg_trunc, alg = alg_svd)
        normalize!(c)

        ψ.AL[end] = al
        ψ.C[end] = complex(c)
        ψ.AR[1] = _transpose_front(ar)

        ψ.AC[end] = _mul_tail(al, c)
        ψ.AC[1] = _transpose_front(c * ar)
        ψ.AL[1] = ψ.AC[1] / ψ.C[1]
    end

    C_old = complex(c)

    # update environments
    @timeit timeroutput "transfer_env" begin
        transfer_leftenv!(envs, ψ, H, ψ, 1; backend, allocator)
        transfer_rightenv!(envs, ψ, H, ψ, 0; backend, allocator)
    end

    # sweep from right to left
    for pos in (length(ψ) - 1):-1:1
        @timeit timeroutput "AC2_eigsolve" begin
            ac2 = AC2(ψ, pos; kind = :ALAC)
            h_ac2 = AC2_hamiltonian(pos, ψ, H, ψ, envs; backend, allocator)
            _, ac2′ = fixedpoint(h_ac2, ac2, :SR, alg_eigsolve, allocator)
        end
        @timeit timeroutput "svd_trunc" begin
            al, c, ar, ϵ_truncs[pos] = svd_trunc!(ac2′; trunc = alg_trunc, alg = alg_svd)
            normalize!(c)

            ψ.AL[pos] = al
            ψ.AC[pos] = _mul_tail(al, c)
            ψ.C[pos] = complex(c)
            ψ.AR[pos + 1] = _transpose_front(ar)
            ψ.AC[pos + 1] = _transpose_front(c * ar)
        end
        @timeit timeroutput "transfer_env" begin
            transfer_leftenv!(envs, ψ, H, ψ, pos + 1; backend, allocator)
            transfer_rightenv!(envs, ψ, H, ψ, pos; backend, allocator)
        end
    end

    # update the edge
    ψ.AC[end] = _mul_front(ψ.C[end - 1], ψ.AR[end])
    ψ.AR[1] = _transpose_front(ψ.C[end] \ _transpose_tail(ψ.AC[1]))
    @timeit timeroutput "AC2_eigsolve" begin
        ac2 = AC2(ψ, 0; kind = :ACAR)
        h_ac2 = AC2_hamiltonian(0, ψ, H, ψ, envs; backend, allocator)
        E, ac2′ = fixedpoint(h_ac2, ac2, :SR, alg_eigsolve, allocator)
    end
    @timeit timeroutput "svd_trunc" begin
        al, c, ar, ϵ_truncs[end] = svd_trunc!(ac2′; trunc = alg_trunc, alg = alg_svd)
        normalize!(c)

        ψ.AL[end] = al
        ψ.C[end] = complex(c)
        ψ.AR[1] = _transpose_front(ar)

        ψ.AR[end] = _transpose_front(ψ.C[end - 1] \ _transpose_tail(al * c))
        ψ.AC[1] = _transpose_front(c * ar)
    end

    @timeit timeroutput "transfer_env" begin
        transfer_leftenv!(envs, ψ, H, ψ, 1; backend, allocator)
        transfer_rightenv!(envs, ψ, H, ψ, 0; backend, allocator)
    end
    return ψ, envs, C_old, E
end
