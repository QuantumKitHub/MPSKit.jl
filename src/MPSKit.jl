module MPSKit

# Public API
# ----------
# utility:
export PeriodicArray, PeriodicVector, PeriodicMatrix
export WindowArray
export left_virtualspace, right_virtualspace, physicalspace
export braille

# states:
export FiniteMPS
export InfiniteMPS
export WindowMPS
export MultilineMPS, InfiniteMultilineMPS, FiniteMultilineMPS
export QP, LeftGaugedQP, RightGaugedQP

# operators:
export AbstractMPO
export MPO, FiniteMPO, InfiniteMPO
export JordanMPOTensor
export MPOHamiltonian, FiniteMPOHamiltonian, InfiniteMPOHamiltonian, WindowMPOHamiltonian
export MultilineMPO, InfiniteMultilineMPO, FiniteMultilineMPO
export UntimedOperator, TimedOperator, MultipliedOperator, LazySum

# environments:
export environments
export leftenv, rightenv

# algorithms:
export find_groundstate, find_groundstate!
export leading_boundary
export approximate, approximate!
export VUMPS, VOMPS, DMRG, DMRG2, IDMRG, IDMRG2, GradientGrassmann
export excitations
export FiniteExcited, QuasiparticleAnsatz, ChepigaAnsatz, ChepigaAnsatz2
export time_evolve, timestep, timestep!, make_time_mpo
export AlgorithmInfo, convergence_measure
export TDVP, TDVP2, BUG, WI, WII, TaylorCluster, ClusterExpansion
export changebonds, changebonds!
export VUMPSSvdCut, OptimalExpand, SvdCut, RandExpand, SketchedExpand, SVD3SExpand
export NoiseSchedule, FunctionalSchedule, ExponentialDecay, Warmup, DMRG3S
export Zipup
export propagator
export DynamicalDMRG, NaiveInvert, Jeckelmann
export linear_solve, linear_solve!
export DMRGSolve, DMRGSolve2, Galerkin, LeastSquares
export exact_diagonalization, fidelity_susceptibility

# toolbox:
export expectation_value, leading_eigenvalue, correlator, variance
export correlation_length, marek_gap, transfer_spectrum
export entropy, entanglement_spectrum
export open_boundary_conditions, periodic_boundary_conditions
export entanglementplot, transferplot
export entanglement_plot, entanglement_plot!, transfer_plot, transfer_plot!
export r_LL, l_LL, r_RR, l_RR, r_RL, r_LR, l_RL, l_LR # TODO: rename

# unexported
using Compat: @compat
@compat public DynamicTols, DynamicTol, AdaptiveKrylov
@compat public VERBOSE_NONE, VERBOSE_WARN, VERBOSE_CONV, VERBOSE_ITER, VERBOSE_ALL
@compat public IterLog, loginit!, logiter!, logfinish!, logcancel!
@compat public @log_initialization, @log_iteration, @log_convergence, @log_nonconvergence
@compat public default_allocator
@compat public EnvironmentStorage, MemoryStorage, DiskStorage

# Imports
# -------
using TensorKit
using TensorKit: BraidingTensor, promote_storagetype, similarstoragetype
using TensorKit: TupleTools as TT
using MatrixAlgebraKit
using MatrixAlgebraKit: TruncationStrategy
using BlockTensorKit
using BlockTensorKit: TensorMapSumSpace
using TensorOperations
using TensorOperations: AbstractBackend, DefaultBackend, DefaultAllocator, BufferAllocator,
    ManualAllocator, allocator_checkpoint!, allocator_reset!
using KrylovKit
using KrylovKit: KrylovAlgorithm
using OptimKit
using Base.Threads
using Base.Iterators
using VectorInterface
using Accessors
using HalfIntegers
using DocStringExtensions
using Mmap: Mmap
using Serialization: Serialization, AbstractSerializer

using LinearAlgebra: diag, Diagonal
using LinearAlgebra: LinearAlgebra
using Random
using Base: @kwdef, @propagate_inbounds
using LoggingExtras
using OhMyThreads
using TimerOutputs: TimerOutput, NoTimerOutput, @timeit, timeit, print_timer

# Includes
# --------
include("algorithms/algorithm.jl")

# submodules
include("utility/dynamictols.jl")
using .DynamicTols

include("utility/defaults.jl")
using .Defaults: VERBOSE_NONE, VERBOSE_WARN, VERBOSE_CONV, VERBOSE_ITER, VERBOSE_ALL
include("utility/allocator.jl")
include("utility/logging.jl")
using .IterativeLoggers
include("utility/iterativesolvers.jl")
include("utility/algorithminfo.jl")

include("utility/styles.jl")
include("utility/periodicarray.jl")
include("utility/windowarray.jl")
include("utility/multiline.jl")
include("utility/utility.jl") # random utility functions
include("utility/plotting.jl")
include("utility/linearcombination.jl")

# maybe we should introduce an abstract state type
include("states/abstractmps.jl")
include("states/infinitemps.jl")
include("states/finitemps.jl")
include("states/multilinemps.jl")
include("states/windowmps.jl")
include("states/orthoview.jl")
include("states/quasiparticle_state.jl")
include("states/ortho.jl")

include("operators/abstractmpo.jl")
include("operators/mpo.jl")
include("operators/jordanmpotensor.jl")
include("operators/mpohamiltonian.jl") # the mpohamiltonian objects
include("operators/windowhamiltonian.jl")
include("operators/ortho.jl")
include("operators/multilinempo.jl")
include("operators/projection.jl")
include("operators/timedependence.jl")
include("operators/multipliedoperator.jl")
include("operators/lazysum.jl")

include("transfermatrix/transfermatrix.jl")
include("transfermatrix/transfer.jl")

include("environments/storage.jl")
include("environments/abstract_envs.jl")
include("environments/finite_envs.jl")
include("environments/infinite_envs.jl")
include("environments/multiline_envs.jl")
include("environments/qp_envs.jl")
include("environments/multiple_envs.jl")
include("environments/lazylincocache.jl")

include("algorithms/fixedpoint.jl")
include("algorithms/derivatives/derivatives.jl")
include("algorithms/derivatives/mpo_derivatives.jl")
include("algorithms/derivatives/hamiltonian_derivatives.jl")
include("algorithms/derivatives/projection_derivatives.jl")
include("algorithms/expval.jl")
include("algorithms/toolbox.jl")
include("algorithms/transfer_spectrum.jl")
include("algorithms/grassmann.jl")
include("algorithms/correlators.jl")

include("algorithms/changebonds/changebonds.jl")
include("algorithms/changebonds/optimalexpand.jl")
include("algorithms/changebonds/vumpssvd.jl")
include("algorithms/changebonds/svdcut.jl")
include("algorithms/changebonds/randexpand.jl")
include("algorithms/changebonds/twopass.jl")
include("algorithms/changebonds/sketchedexpand.jl")
include("algorithms/changebonds/svd3sexpand.jl")

include("algorithms/post_expand/post_expand.jl")
include("algorithms/post_expand/dmrg3s.jl")

include("algorithms/timestep/tdvp.jl")
include("algorithms/timestep/bug.jl")
include("algorithms/timestep/taylorcluster.jl")
include("algorithms/timestep/wii.jl")
include("algorithms/timestep/clusterexpansion.jl")
include("algorithms/timestep/integrators.jl")
include("algorithms/timestep/time_evolve.jl")

include("algorithms/groundstate/vumps.jl")
include("algorithms/groundstate/idmrg.jl")
include("algorithms/groundstate/dmrg.jl")
include("algorithms/groundstate/gradient_grassmann.jl")
include("algorithms/groundstate/find_groundstate.jl")

include("algorithms/propagator/corvector.jl")

include("algorithms/excitation/excitations.jl")
include("algorithms/excitation/quasiparticleexcitation.jl")
include("algorithms/excitation/dmrgexcitation.jl")
include("algorithms/excitation/chepigaansatz.jl")
include("algorithms/excitation/exci_transfer_system.jl")

include("algorithms/statmech/leading_boundary.jl")
include("algorithms/statmech/vomps.jl")
include("algorithms/statmech/gradient_grassmann.jl")
include("algorithms/statmech/idmrg.jl")

include("algorithms/fidelity_susceptibility.jl")

include("algorithms/approximate/approximate.jl")
include("algorithms/approximate/zipup.jl")
include("algorithms/approximate/vomps.jl")
include("algorithms/approximate/fvomps.jl")
include("algorithms/approximate/idmrg.jl")

include("algorithms/ED.jl")

include("algorithms/unionalg.jl")

include("algorithms/linear_solve/linear_solve.jl")
include("algorithms/linear_solve/flinear_solve.jl")

include("utility/show.jl")

function __init__()
    Defaults.set_scheduler!()
    return nothing
end

end
