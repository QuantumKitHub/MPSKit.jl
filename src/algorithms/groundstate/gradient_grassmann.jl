"""
$(TYPEDEF)

Variational gradient-based optimization algorithm that keeps the MPS in left-canonical form,
as points on a Grassmann manifold. The optimization is then a Riemannian gradient descent
with a preconditioner to induce the metric from the Hilbert space inner product.

# Constructors

    GradientGrassmann(; kwargs...)

# Keyword Arguments

- `method = ConjugateGradient`: instance of optimization algorithm, or type of optimization
    algorithm to construct
- `finalize!`: finalizer algorithm
- `tol = Defaults.tol`: convergence tolerance on the norm of the gradient, see [Ground state accuracy](@ref)
- `maxiter = Defaults.maxiter`: maximum amount of iterations
- `verbosity = Defaults.verbosity - 1`: level of information display
- `hasconverged = OptimKit.DefaultHasConverged(tol)`: convergence criterium
- `shouldstop = OptimKit.DefaultShouldStop(maxiter)`: stopping criterium
- `backend = Defaults.backend()`: backend for tensor contractions and index manipulations

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`find_groundstate`](@ref) and [`leading_boundary`](@ref).

# References

* [Hauru et al. SciPost Phys. 10 (2021)](@cite hauru2021)
"""
struct GradientGrassmann{O <: OptimKit.OptimizationAlgorithm, F, B} <: Algorithm
    "optimization algorithm"
    method::O
    "callback function applied after each iteration, of signature `finalize!(x, f, g, numiter) -> x, f, g`"
    finalize!::F
    "backend for tensor contractions and index manipulations"
    backend::B
    "function indicating whether the optimization has converged, of signature `hasconverged(x, f, g, normgrad) -> Bool`"
    hasconverged
    "function indicating whether the optimization should terminate, of signature `shouldstop(x, f, g, numfg, numiter, t) -> Bool`"
    shouldstop

    function GradientGrassmann(;
            method = ConjugateGradient, (finalize!) = OptimKit._finalize!,
            tol = Defaults.tol, maxiter = Defaults.maxiter,
            verbosity = Defaults.verbosity - 1,
            hasconverged = nothing, # can't set proper default until method is instantiated
            shouldstop = nothing, # can't set proper default until method is instantiated
            backend = Defaults.backend()
        )
        if isa(method, OptimKit.OptimizationAlgorithm)
            # We were given an optimisation method, just use it.
            m = method
        elseif method <: OptimKit.OptimizationAlgorithm
            # We were given an optimisation method type, construct an instance of it.
            # restrict linesearch maxiter
            linesearch = OptimKit.HagerZhangLineSearch(;
                verbosity = verbosity - 2, maxiter = 100
            )
            m = method(; maxiter, verbosity, gradtol = tol, linesearch)
        else
            msg = "method should be either an instance or a subtype of `OptimKit.OptimizationAlgorithm`."
            throw(ArgumentError(msg))
        end
        if isnothing(hasconverged)
            hasconverged = OptimKit.DefaultHasConverged(m.gradtol)
        end
        if isnothing(shouldstop)
            shouldstop = OptimKit.DefaultShouldStop(m.maxiter)
        end
        return new{typeof(m), typeof(finalize!), typeof(backend)}(m, finalize!, backend, hasconverged, shouldstop)
    end
end

function find_groundstate(
        ψ::S, H, alg::GradientGrassmann, envs::P = environments(ψ, H, ψ)
    )::Tuple{S, P, AlgorithmInfo} where {S, P}
    !isa(ψ, FiniteMPS) || dim(ψ.C[end]) == 1 ||
        @warn "This is not fully supported - split the mps up in a sum of mps's and optimize separately"
    normalize!(ψ)

    method_verbosity = hasproperty(alg.method, :verbosity) ? alg.method.verbosity : 0
    # function barrier: the timer type must be concrete for the closures below to elide timing
    timeroutput = method_verbosity > 3 ? TimerOutput("GradientGrassmann") : NoTimerOutput()

    # read the scheduler here rather than in `fg`, so that the allocator it selects is inferable
    scheduler = Defaults.scheduler[]

    return _find_groundstate(ψ, H, alg, envs, scheduler, timeroutput, method_verbosity)
end

function _find_groundstate(ψ, H, alg::GradientGrassmann, envs, scheduler, timeroutput, method_verbosity)
    # persistent scratch allocators, so that every call of `fg` reuses the same buffers
    scratch = GrassmannMPS.fg_scratch(ψ)
    fg(x) = timeit(
        () -> GrassmannMPS.fg(x, H, envs; timeroutput, alg.backend, scheduler, scratch),
        timeroutput, "fg",
    )
    retract(state, g, α) = timeit(
        () -> GrassmannMPS.retract(state, g, α), timeroutput, "retract",
    )
    transport!(h, state, g, α, state′) = timeit(
        () -> GrassmannMPS.transport!(h, state, g, α, state′), timeroutput, "transport!",
    )
    precondition(state, g) = timeit(
        () -> GrassmannMPS.precondition(state, g), timeroutput, "precondition",
    )

    x, f, g, _, normgradhistory = optimize(
        fg, ψ, alg.method;
        retract, transport!, precondition,
        GrassmannMPS.inner,
        GrassmannMPS.scale!,
        GrassmannMPS.add!,
        alg.finalize!,
        alg.hasconverged,
        alg.shouldstop,
        isometrictransport = true,
    )

    with_verbosity(; verbosity = method_verbosity) do
        @info TimerReport(timeroutput) _group = :mpskit_timing
    end

    info = _optimkit_info(alg, x, f, g, normgradhistory)
    return x, envs, info
end

# `optimize` returns its full history as `[fhistory normgradhistory]`, with the initial point
# before the first iteration as its first row. Convergence is judged by the same `hasconverged`
# the optimizer stopped on.
function _optimkit_info(alg::GradientGrassmann, x, f, g, normgradhistory)
    normres = normgradhistory[end, 2]
    return AlgorithmInfo(;
        converged = alg.hasconverged(x, f, g, normres), gradientnorm = normres,
        numiter = size(normgradhistory, 1) - 1
    )
end
