# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Guidelines for updating this changelog

When making changes to this project, please update the "Unreleased" section with your changes under the appropriate category:

- **Added** for new features.
- **Changed** for changes in existing functionality.
- **Deprecated** for soon-to-be removed features.
- **Removed** for now removed features.
- **Fixed** for any bug fixes.

When releasing a new version, move the "Unreleased" changes to a new version section with the release date.

## [Unreleased](https://github.com/QuantumKitHub/MPSKit.jl/compare/v0.14.2...HEAD)

### Added

- `SVD3SExpand`, a 3S-style bond expansion for `InfiniteMPS` with an `InfiniteMPOHamiltonian`:
  the dominant directions of `H * AC` orthogonal to the state are found with a randomized SVD with
  oversampling, with a sketch per symmetry sector and a global singular value selection. It does
  not preserve the state (the neighbouring tensors are padded with noise of size `noisefactor`),
  and shares its two-pass sweep with the infinite `SketchedExpand`.
- `MPSKit.EnvironmentStorage`, with `MPSKit.MemoryStorage` and `MPSKit.DiskStorage`: a storage layer
  that can keep long-lived tensors in memory-mapped scratch files (Julia 1.11 or later on Unix), in
  a directory set by `MPSKit.Defaults.envdir`. Finite, infinite and quasiparticle environments
  accept it through the `storage` keyword of `environments`. Finite environments in `DiskStorage`
  do not cache the prepared halves of the effective Hamiltonians, which would live on the heap and
  can be several times larger than the environments; they are recomputed at every local update.

### Changed

- `environments` now constructs its environments in `MPSKit.DiskStorage` by default (a new one for every
  environments object) wherever that is supported (Julia 1.11 or later on Unix), and in `MemoryStorage`
  elsewhere. Switch back with `MPSKit.Defaults.set_environment_storage!(:memory)`, the environment variable
  `MPSKIT_ENV_STORAGE=memory`, or `storage = MemoryStorage()`; see `MPSKit.Defaults.environment_storage`.
  Scratch files are created lazily and only above `MPSKit.Defaults.environment_threshold` bytes, and a missing or
  unwritable `MPSKit.Defaults.envdir()` falls back to memory with a warning. Known consequences: finite
  sweeps with `DiskStorage` do not cache the prepared halves of the effective Hamiltonians, which costs about
  9-10% of the time and more allocations in `DMRG` and `DMRG2`; a scratch directory on a `tmpfs` gives no memory
  benefit. Environments that algorithms build for their own temporary use (expectation values, variances,
  excitations, the default environments of `VUMPS`, `VOMPS`, `GradientGrassmann` with a concurrent scheduler,
  infinite `TDVP` and infinite bond expansion) stay in memory.
- The environments of an `InfiniteMPOHamiltonian` allocate less: contributions are accumulated in
  place for the nonzero MPO entries only, identities are no longer materialized as dense tensors,
  intermediates of products of transfer matrices live in the scratch allocator, and `VUMPS`
  evaluates its convergence measure with a scratch allocator.
- Local eigensolves and the environment solves of `InfiniteEnvironments` serve the outputs of the
  operator from a scratch allocator. With KrylovKit 0.10.4 only `Lanczos` also reuses these outputs
  as its Krylov basis vectors; `Arnoldi` and `GMRES` keep heap copies of them as their basis.
- The compatibility bounds are raised to TensorOperations 5.8 and BlockTensorKit 0.3.21.

- `VUMPS` with `sequential = false` and `GradientGrassmann` with a non-serial scheduler, which use
  the environments of all sites at once, now copy environments that are passed in as `DiskStorage`
  into `MemoryStorage` at the start (the passed-in object is left untouched, and the returned
  environments are the in-memory ones), as memory-mapped environments only add overhead there. Pass
  `disk_environments = true` to either algorithm to keep `DiskStorage`. Sequential `VUMPS`,
  `GradientGrassmann` with the `SerialScheduler`, and all finite algorithms are unchanged. The
  internal `MPSKit.memory_environments` performs the conversion.

- `DiskStorage` grows on demand: when a tensor does not fit into its buffer, a new, larger
  memory-mapped buffer is started instead of allocating on the heap until the next compaction, so
  tensors, such as the environments built at the start of the first sweep, live in the scratch file
  from the start. Earlier tensors stay valid, and `compact!` merges the buffers. This does not
  measurably change the peak memory: environments are only a few percent of it, which is dominated
  by the working set of the local updates, prepared halves and allocator slack.

### Deprecated

### Removed

### Fixed

- `DiskStorage` is no longer silently replaced by `MemoryStorage` in the environments that
  algorithms build next to or instead of those they were given: the right-hand side and squared
  environments of finite `linear_solve`, the environments rebuilt when `timestep` or `time_evolve`
  promote a real state to a complex one, and those returned by `changebonds` with `OptimalExpand`,
  `SvdCut`, `RandExpand`, `SketchedExpand` and `VUMPSSvdCut`. For this, the `environments` of a
  `LinearCombination`, and of a `LazySum` with a `WindowMPS`, accept the `storage` keyword.
- `changebonds!` of a finite MPS with a Hamiltonian and environments, using `SvdCut` or
  `RandExpand`, no longer throws a `MethodError`, and neither does `changebonds!` with `RandExpand`
  for a `MultilineMPS`.
- The effective Hamiltonians of a dense MPO pass their `backend` and `allocator` on to `leftenv`
  and `rightenv`.
- Serializing environments with the `Serialization` standard library no longer writes out the
  scratch buffers of `InfiniteEnvironments` or the buffers of `DiskStorage`. A deserialized
  `DiskStorage` starts out empty, and is filled at the next compaction.
- `DiskStorage` environments are now compacted, and thereby moved into their scratch file, after
  every sweep of finite `linear_solve` and of the finite `DMRG`/`DMRG2` approximation, after finite
  `changebonds!` with `OptimalExpand` or `SketchedExpand`, after every finite `GradientGrassmann`
  gradient, and for the environments of a `LinearCombination` (`LazyLincoCache`).
- `IDMRG` and `IDMRG2` compact `DiskStorage` environments after every iteration. A sweep that
  changes a bond space (always the case for `IDMRG2` with growing bonds, and for `IDMRG` when the
  initial state has other bond spaces than the result) replaces environment tensors, which
  previously left them on the heap until the final recalculation.
- Finite `TDVP` and `TDVP2` compact `DiskStorage` environments after every half-sweep instead of
  after every step, so that the first step, and bond growth in `TDVP2`, no longer leave tensors on
  the heap for a whole step.
- The `QuasiparticleAnsatz` takes the storage of the ground state environments for the
  quasiparticle environments it builds for the effective excitation Hamiltonian (finite, infinite
  and statmech): with `DiskStorage` environments, the right and the left quasiparticle environments
  are kept in memory-mapped buffers of their own, refreshed in place at every matrix-vector product
  and compacted, so repeated products neither allocate on the heap nor grow the files. Nothing
  changes, and no file is created, for `MemoryStorage`. `excitations` with `QuasiparticleAnsatz`
  and `FiniteExcited` accept a `storage` keyword, and `EffectiveExcitationHamiltonian` a `storage`.

### Performance

- Finite `DMRG`, `DMRG2`, `TDVP`, `TDVP2` and `BUG` sweeps release the cached halves of the
  effective Hamiltonians as soon as they are outdated, instead of holding on to them until the
  sweep returns, which roughly halves the memory these caches take up.
- `expectation_value` and `variance` of a `FiniteMPS` with a `FiniteMPOHamiltonian`, called without
  environments, only keep the environment that is currently needed, rather than constructing and
  retaining those at all sites. The same holds for `expectation_value` of a `LinearCombination` or
  `LazySum` of such operators.

## [0.14.2](https://github.com/QuantumKitHub/MPSKit.jl/compare/v0.14.1...v0.14.2) - 2026-12-08

### Added

- `DMRG`, `DMRG2`, `IDMRG`, `IDMRG2`, `VUMPS`, `VOMPS`, `DMRGSolve`, `DMRGSolve2` and
  `DynamicalDMRG` take a `miniter` keyword (default `1`): the minimal number of iterations before
  the algorithm may stop on convergence. ([#562](https://github.com/QuantumKitHub/MPSKit.jl/pull/562))
- Makie.jl plotting functions `entanglement_plot` and `transfer_plot`, and their mutating
  counterparts `entanglement_plot!` and `transfer_plot!`, through a new `MPSKitMakieExt` package
  extension that is loaded with any Makie backend (e.g. `using CairoMakie`). ([#428](https://github.com/QuantumKitHub/MPSKit.jl/pull/428))
- `fidelity_susceptibility(state, H₀, Vs, alg, [envs])` accepts the linear solver `alg` for the
  excitations explicitly; the keyword version uses `GMRES(; maxiter, tol)`. ([#566](https://github.com/QuantumKitHub/MPSKit.jl/pull/566))

### Changed

- Quasiparticles on top of infinite MPS (`LeftGaugedQP` and `RightGaugedQP`) are always complex,
  so `excitations` of a real infinite MPS return complex quasiparticles, also at zero momentum. ([#567](https://github.com/QuantumKitHub/MPSKit.jl/pull/567))

### Deprecated

- The Plots.jl recipes `entanglementplot` and `transferplot`, in favor of the Makie.jl based
  `entanglement_plot` and `transfer_plot`. RecipesBase is now a weak dependency, so these are
  only available once Plots.jl is loaded. ([#428](https://github.com/QuantumKitHub/MPSKit.jl/pull/428))

### Fixed

- `approximate` with `VOMPS` no longer throws under a multithreaded scheduler: the AC and C
  projections of a site were assigned from within nested `tforeach` closures, which OhMyThreads
  rejects as boxed captures. They are now computed one after the other within each site, as in the
  other VOMPS and VUMPS local updates; sites still run concurrently. ([#558](https://github.com/QuantumKitHub/MPSKit.jl/pull/558))
- `leading_boundary` with `IDMRG` or `IDMRG2` no longer overwrites the initial state it is given. ([#562](https://github.com/QuantumKitHub/MPSKit.jl/pull/562))
- `complex(::WindowMPS)` no longer throws an `UndefVarError` when the left and right
  environments differ. ([#560](https://github.com/QuantumKitHub/MPSKit.jl/pull/560))
- Constructing an `MPOHamiltonian` from operators with different scalar or storage types (e.g.
  real and complex copies of one operator), from adjoint tensors, or with a single
  `CartesianIndex` as index no longer errors: operators are promoted to a common type first. ([#557](https://github.com/QuantumKitHub/MPSKit.jl/pull/557))
- The first call of `fidelity_susceptibility` no longer takes up to tens of minutes to compile on
  Julia 1.13 (e.g. 19 s instead of 800 s for the transverse-field Ising test), which made the
  test suite time out since [#557](https://github.com/QuantumKitHub/MPSKit.jl/pull/557). ([#566](https://github.com/QuantumKitHub/MPSKit.jl/pull/566))
- `excitations` of a real infinite MPS no longer throws an `InexactError` at nonzero momentum. ([#567](https://github.com/QuantumKitHub/MPSKit.jl/pull/567))

### Performance

- Constructing an `MPOHamiltonian` from local operators compiles considerably faster and
  allocates less, most of all for finite chains on Julia 1.12 (150 s → 10 s for an SU(2)
  Heisenberg chain). The constructors are inferrable for tuples and concretely typed vectors of
  terms. ([#554](https://github.com/QuantumKitHub/MPSKit.jl/pull/554), [#557](https://github.com/QuantumKitHub/MPSKit.jl/pull/557))
- `excitations` for a list of momenta computes the initial quasiparticle (and its null spaces)
  only once, and spells out its output type instead of inferring the entire solve. ([#567](https://github.com/QuantumKitHub/MPSKit.jl/pull/567))

## [0.14.1](https://github.com/QuantumKitHub/MPSKit.jl/compare/v0.14.0...v0.14.1) - 2026-11-02

### Added

- `ClusterExpansion` time-evolution algorithm for `make_time_mpo`, constructing evolution MPOs
  for finite and infinite nearest-neighbor Hamiltonians through a nonperturbative cluster expansion
  that matches exact exponentials on clusters of up to `N` sites. ([#252](https://github.com/QuantumKitHub/MPSKit.jl/pull/252))
- In-place `timestep!` for an `InfiniteMPS` with `TDVP`, which also enables `time_evolve!` on
  infinite states. ([#537](https://github.com/QuantumKitHub/MPSKit.jl/pull/537))
- `changebonds(::InfiniteMPOHamiltonian, ::SvdCut)` compresses infinite Hamiltonians with the
  almost-Schmidt decomposition of [Parker et al.](https://arxiv.org/abs/1909.06341), and
  `left_canonicalize!`/`right_canonicalize!` bring an `InfiniteMPOHamiltonian` into canonical form. ([#539](https://github.com/QuantumKitHub/MPSKit.jl/pull/539))
- `linear_solve`/`linear_solve!` for solving `(a₀ + a₁·A)·x = b` with finite MPS `x` and `b`, using the
  DMRG-style sweeps `DMRGSolve` and `DMRGSolve2`; see [`linear_solve`](@ref) for details. ([#479](https://github.com/QuantumKitHub/MPSKit.jl/pull/479))
- `DynamicalDMRG` gained a `trunc` field for a bond-adaptive `propagator`; see [`DynamicalDMRG`](@ref). ([#479](https://github.com/QuantumKitHub/MPSKit.jl/pull/479))

### Changed

- `left_canonicalize!`/`right_canonicalize!(::FiniteMPOHamiltonian)` now sweep over the whole chain
  instead of a single site, and return the gauge transformations alongside the operator, matching
  the infinite versions. ([#539](https://github.com/QuantumKitHub/MPSKit.jl/pull/539))
- Internal: the finite `DMRG`/`DMRG2` ground-state search and approximation, `DynamicalDMRG`,
  multiline `IDMRG`/`IDMRG2` approximation and `leading_boundary`, and `time_evolve` now run as
  iterators whose iterations are a forward and a backward half-sweep (or a single time step),
  sharing one structure across solvers. Finite `TDVP`, `TDVP2` and `BUG` steps share a single sweep
  over per-site local updates, and infinite `TDVP` steps are split into local update, gauge and
  environment steps on the same step state. Results and logging are unchanged. ([#537](https://github.com/QuantumKitHub/MPSKit.jl/pull/537))
- `time_evolve` with finite `TDVP`, `TDVP2` or `BUG`, or infinite `TDVP`, copies (or promotes to
  complex) the initial state once and then takes every step in place, reusing one step state and
  its allocator across steps, rather than copying the state at every step. A `finalize` callback
  that keeps the state of an earlier step therefore sees it updated by later steps, as with
  `time_evolve!`. ([#537](https://github.com/QuantumKitHub/MPSKit.jl/pull/537))
- `propagator`/`DynamicalDMRG` are now implemented on top of `linear_solve`, which changes the default
  convergence criterion, `tol` and local solver. ([#479](https://github.com/QuantumKitHub/MPSKit.jl/pull/479))
- `VOMPS` computes the `AC` and `C` projections of a site with `tforeach`, so they follow the chosen
  scheduler instead of always spawning tasks. ([#542](https://github.com/QuantumKitHub/MPSKit.jl/pull/542))

### Fixed

- `convert(TensorMap, H)` for single-site `FiniteMPOHamiltonian`s no longer contracts the site tensor with itself. ([#252](https://github.com/QuantumKitHub/MPSKit.jl/pull/252))
- `show` methods for finite MPS/MPOs no longer check unit space condition through `oneunit`, which is not defined for multifusion spaces. ([#538](https://github.com/QuantumKitHub/MPSKit.jl/pull/538))
- The canonical forms of `MPOHamiltonian`s, and therefore `SvdCut` compression, are now correct when
  interactions contain identity components or redundant channels. ([#539](https://github.com/QuantumKitHub/MPSKit.jl/pull/539))
- `InfiniteMPS(C, AR)` no longer throws a `MethodError`, which also fixes infinite `TDVP` with
  `leftorthflag = false`. ([#537](https://github.com/QuantumKitHub/MPSKit.jl/pull/537))
- Real-time infinite `TDVP` from a real `InfiniteMPS` with a real Hamiltonian no longer fails with
  an `InexactError`: the environments are now rebuilt for the complex state, as for finite MPS.
  ([#537](https://github.com/QuantumKitHub/MPSKit.jl/pull/537))
- `TDVP`, `TDVP2` and `BUG` promote a real state to complex for imaginary-time evolution with a
  complex time step, rather than failing. ([#537](https://github.com/QuantumKitHub/MPSKit.jl/pull/537))
- `DynamicalDMRG` with the `Jeckelmann` flavour throws an `ArgumentError` for real `z` instead of
  returning `-Inf`. ([#479](https://github.com/QuantumKitHub/MPSKit.jl/pull/479))

### Performance

- Finite `DMRG`, `DMRG2` and other finite sweeps cache the prepared halves of the effective
  Hamiltonians in `FiniteEnvironments`, reusing them across local updates and for the DMRG Galerkin
  error. ([#546](https://github.com/QuantumKitHub/MPSKit.jl/pull/546))

## [0.14.0](https://github.com/QuantumKitHub/MPSKit.jl/compare/v0.13.13...v0.14.0) - 2026-10-05

### Added

- `WindowMPOHamiltonian`, enabling propagators and dynamical DMRG on `WindowMPS`. ([#417](https://github.com/QuantumKitHub/MPSKit.jl/pull/417), [#447](https://github.com/QuantumKitHub/MPSKit.jl/pull/447))
- `SketchedExpand` for randomized controlled bond expansion in DMRG and TDVP. ([#438](https://github.com/QuantumKitHub/MPSKit.jl/pull/438), [#464](https://github.com/QuantumKitHub/MPSKit.jl/pull/464))
- `DMRG3S` for single-site DMRG with subspace expansion and configurable noise schedules. ([#460](https://github.com/QuantumKitHub/MPSKit.jl/pull/460))
- `leftunit`/`rightunit` for `MultilineMPS` and `MultilineMPO`. ([#453](https://github.com/QuantumKitHub/MPSKit.jl/pull/453))
- Controlled bond expansion for finite single-site `DMRG` and `TDVP` via `alg_expand`, with configurable QR/SVD gauging through `alg_svd`, `alg_orth`, and `trunc`. ([#438](https://github.com/QuantumKitHub/MPSKit.jl/pull/438), [#460](https://github.com/QuantumKitHub/MPSKit.jl/pull/460))
- `changebond`/`changebond!` for expanding a single finite-MPS bond in a chosen sweep direction. ([#438](https://github.com/QuantumKitHub/MPSKit.jl/pull/438))
- A keyword-based `approximate(ψ₀, (O, ψ); tol, maxiter, verbosity, trunc)` convenience method and sequential approximation algorithms composed with `&`. ([#469](https://github.com/QuantumKitHub/MPSKit.jl/pull/469))
- `Adapt` support for `Multiline` and `PeriodicArray` objects, including multiline MPS/MPO networks. ([#406](https://github.com/QuantumKitHub/MPSKit.jl/pull/406))
- Custom `hasconverged` and `shouldstop` callbacks on `GradientGrassmann`. ([#510](https://github.com/QuantumKitHub/MPSKit.jl/pull/510), [#512](https://github.com/QuantumKitHub/MPSKit.jl/pull/512))
- `DynamicTols.adapt_solver` and `AdaptiveKrylov` for adapting eigensolver tolerances and Krylov budgets to local gradients and truncation errors. ([#455](https://github.com/QuantumKitHub/MPSKit.jl/pull/455))
- Addition of `FiniteMPS`/`FiniteMPO` with different scalar types, through a new
  `Base.similar(ψ, ::Type{S})` for `S <: Number` on `FiniteMPS`. ([#484](https://github.com/QuantumKitHub/MPSKit.jl/pull/484))
- `Zipup`, an algorithm for `approximate`/`approximate!` that compresses a finite MPO-MPS product in
  a single sweep, optionally followed by a sweep in the opposite direction that imposes the final
  truncation. The sweep direction is selected by the `left_to_right` keyword. Both
  `approximate((O, ϕ), alg)` and `approximate!(ψ, (O, ϕ), alg)` are supported, where the destination
  `ψ` is a write target rather than an initial guess and may alias `ϕ`; they return `(ψ, info)`. ([#470](https://github.com/QuantumKitHub/MPSKit.jl/pull/470), [#513](https://github.com/QuantumKitHub/MPSKit.jl/pull/513))
- `BUG` time-evolution algorithm: a Basis-Update & Galerkin integrator for finite MPS.
  Unlike `TDVP` it has no backward-in-time substep (stable for imaginary-time evolution),
  and passing a truncating `trunc` enables rank-adaptivity (the bond dimension grows and shrinks
  automatically to track entanglement). ([#468](https://github.com/QuantumKitHub/MPSKit.jl/pull/468))
- A `backend` setting on every algorithm, for its tensor contractions and index manipulations,
  defaulting to `MPSKit.Defaults.backend()`. ([#467](https://github.com/QuantumKitHub/MPSKit.jl/pull/467))
- Local updates now serve their intermediate tensors from a dedicated allocator, selected internally
  by `MPSKit.default_allocator`, instead of leaving them to the garbage collector
  (two-site DMRG: -64% allocations, -57% GC time, -23% wall time).
  Disable with `MPSKit.Defaults.set_buffering!(false)`. ([#467](https://github.com/QuantumKitHub/MPSKit.jl/pull/467))
- Custom `show`/`summary` for `MultilineMPS`/`MultilineMPO`. Each row is now rendered via each row's own display, and row shifting is shown explicitly for `MultilineMPO`. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `*(::MultilineMPO, ::InfiniteMPS)`, which pushes the boundary MPS through every row of the
  network in turn, advancing it by one full period. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `leading_eigenvalue(ψ, O, [environments])`, the eigenvalue of the transfer
  operator `O` for the boundary MPS `ψ`, i.e. the partition function density.
  `expectation_value(::InfiniteMPS, ::InfiniteMPO)` forwards here. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `InfiniteMultilineMPS`/`FiniteMultilineMPS` and `InfiniteMultilineMPO`/`FiniteMultilineMPO`
  aliases for multiline objects with infinite or finite lines. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))

### Changed

- Algorithm logging now uses named initialization, iteration, convergence, and non-convergence
  groups, replacing the deprecated LoggingExtras verbosity APIs. LoggingExtras 1.1 and 1.2 are
  supported alongside 1.0. Canonicalization now logs initialization at verbosity 2 and
  non-convergence warnings at verbosity 1, consistently with the other algorithms.
- `DMRG`/`DMRG2` use Galerkin error for convergence and `AdaptiveKrylov` for adaptive local eigensolvers; truncating runs can converge once the Galerkin error reaches the truncation-error floor. `FiniteExcited` perturbs its default initial guess to avoid starting at an already-converged eigenstate. ([#455](https://github.com/QuantumKitHub/MPSKit.jl/pull/455), [#512](https://github.com/QuantumKitHub/MPSKit.jl/pull/512))
- `JordanMPOTensor` now stores non-identity blocks and scalar identity contributions separately, with revised type parameters and constructors. ([#444](https://github.com/QuantumKitHub/MPSKit.jl/pull/444))
- Dependency compatibility now includes OptimKit 0.5 and VectorInterface 0.7; OptimKit 0.3 is no longer supported. ([#456](https://github.com/QuantumKitHub/MPSKit.jl/pull/456), [#460](https://github.com/QuantumKitHub/MPSKit.jl/pull/460), [#530](https://github.com/QuantumKitHub/MPSKit.jl/pull/530))
- Environment solver settings are forwarded more consistently through VUMPS/VOMPS, lazy sums, and quasiparticle calculations; gauge updates honor the configured orthogonalization algorithm. ([#436](https://github.com/QuantumKitHub/MPSKit.jl/pull/436))
- Hamiltonian matrix constructors accept `AbstractMatrix` entries, and `similar` for MPOs and MPO Hamiltonians also accepts a storage type. ([#406](https://github.com/QuantumKitHub/MPSKit.jl/pull/406))
- Raised minimum TensorKit and TensorOperations versions to 0.17.1 and 5.6.2, respectively. ([#444](https://github.com/QuantumKitHub/MPSKit.jl/pull/444), [#467](https://github.com/QuantumKitHub/MPSKit.jl/pull/467))
- `FiniteMPOHamiltonian`/`InfiniteMPOHamiltonian` constructed from a set of local terms now share
  virtual channels between terms that start out with the same operators, up to a scalar factor,
  and add up terms that are linearly dependent. The resulting Hamiltonian is unchanged, but its
  bond dimension is generally smaller ([#518](https://github.com/QuantumKitHub/MPSKit.jl/pull/518))
- `find_groundstate(!)`, `leading_boundary`, `approximate(!)`, `timestep(!)` and `time_evolve(!)`
  now return diagnostics through `AlgorithmInfo` (normally `(ψ, envs, info)`; `Zipup` returns `(ψ, info)`). The `info` object contains
  diagnostics about the run and convergence. See the updated docs or `AlgorithmInfo`'s
  docstring for more information. `convergence_measure(info)` extracts the algorithm-specific stopping measure. ([#512](https://github.com/QuantumKitHub/MPSKit.jl/pull/512))
- The manual has a new section on [Errors and accuracy](@ref) covering definitions and interpretations
  of the various returned measures. ([#512](https://github.com/QuantumKitHub/MPSKit.jl/pull/512))
- Convergence tolerances are now compared with `<=` everywhere, so an error exactly equal to `tol`
  counts as converged for `DMRG`/`DMRG2` in `approximate`, the `IDMRG`/`IDMRG2` variants of
  `approximate` and `leading_boundary`, and the gauge fixing of `InfiniteMPS`, as it already did for
  the other algorithms. ([#512](https://github.com/QuantumKitHub/MPSKit.jl/pull/512))
- Renormalization during time evolution is now controlled by an explicit `normalize` keyword on
  `timestep`/`time_evolve` (default `false`), decoupled from `imaginary_evolution`. By default the
  norm is preserved, so it retains useful information (the accumulated truncation error in real time,
  or the decaying weight in imaginary time). Previously imaginary-time evolution always renormalized
  every step; **to recover that behavior, pass `normalize = true`** (e.g. for ground-state or
  thermal-state search via imaginary-time evolution). ([#438](https://github.com/QuantumKitHub/MPSKit.jl/pull/438), [#469](https://github.com/QuantumKitHub/MPSKit.jl/pull/469))
- `environments` now follows a single positional contract for every state and operator kind:
  `environments(below, operator, above, alg)`, where `alg` is the environment algorithm
  (slot 4). The operator form requires an explicit `above`. Auxiliary inputs are keyword-only:
  `leftstart`/`rightstart` for finite and window environments, and `lenvs`/`renvs` for window
  and quasiparticle environments.
  The two-argument form `environments(below, above)` (with two states) is reserved for the
  operator-free overlap environments. There is no two-argument `environments(below, operator)`
  shorthand: a two-argument call is always the overlap, since the second argument cannot be
  disambiguated between a ket and an operator (undecidable for density matrices, where states
  and operators share a representation). ([#436](https://github.com/QuantumKitHub/MPSKit.jl/pull/436))
- `transfer_spectrum` now computes the spectrum for all sectors of the transfer space at once,
  returning a `TensorKit.SectorVector` that can be indexed per sector.
  The `sector` keyword is removed; a specific selection of sectors (with per-sector counts) can be
  requested by passing `howmany` as an `AbstractDict`/iterable of `sector => count` pairs.
  The `below` state and the eigensolver algorithm are optional positional arguments, and the
  algorithm can be resolved per sector. The Krylov dimension adapts to the number of values requested
  in each sector, controlled by the new `oversampling` and `oversampling_factor` keywords.
  Accordingly, `marek_gap` and `correlation_length` now return a `TensorKit.SectorDict` of
  per-sector results by default; pass `sector = ...` to obtain a single sector's result as before. ([#452](https://github.com/QuantumKitHub/MPSKit.jl/pull/452))
- All `trscheme` keyword arguments are renamed to `trunc` ([#482](https://github.com/QuantumKitHub/MPSKit.jl/pull/482)).
- `correlator` now throws an `ArgumentError` when the sites are not ordered as `i < j`.
  Previously such a call only logged an `@error` and then continued into a contraction that is
  not the requested correlator. ([#489](https://github.com/QuantumKitHub/MPSKit.jl/pull/489))
- TimerOutputs 1.x is now required. The timing tables printed at `verbosity > 3` use the new
  layout (tree guides, heat bars) and additionally report per-section GC time. ([#495](https://github.com/QuantumKitHub/MPSKit.jl/pull/495))
- `Multiline` (and therefore `MultilineMPS`/`MultilineMPO`) now consistently behaves as a vector
  of the lines it stores: `length`/`size`/`axes`/`eachindex`/`eltype`/`iterate`/`m[i]` all refer
  to the lines, so `size(m) == (length(m),)`. Previously `length` counted `nrows * ncols` and
  `size` returned the `(nrows, ncols)` lattice shape. The `AL`/`AR`/`AC`/`C` views still index
  the lattice as `[row, col]`. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `MultilineMPS` lines may now be any `AbstractMPS` rather than only `InfiniteMPS`, so that for
  example finite multiline networks can be built and inspected. No algorithm supports them yet:
  `leading_boundary` only accepts an `InfiniteMultilineMPS` (and an `InfiniteMultilineMPO`).
  The `AbstractMatrix` constructor that silently built finite-line `MultilineMPO`s was removed. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))

### Deprecated

- `DynamicTols.updatetol(alg, iter, ϵ)`; use `DynamicTols.adapt_solver(alg; iter, g_global = ϵ)` instead. ([#455](https://github.com/QuantumKitHub/MPSKit.jl/pull/455))

### Removed

- The custom `MPSTensor` constructors; construct `TensorMap`s with explicit `TensorMapSpace`s instead. ([#475](https://github.com/QuantumKitHub/MPSKit.jl/pull/475))
- `JordanMPOTensorMap`; use `JordanMPOTensor` instead. ([#444](https://github.com/QuantumKitHub/MPSKit.jl/pull/444))
- Support for TimerOutputs 0.5. ([#495](https://github.com/QuantumKitHub/MPSKit.jl/pull/495))
- `expectation_value` for a `MultilineMPS`/`MultilineMPO` pair entirely, replaced by `leading_eigenvalue`. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `*(::MultilineMPO, ::MultilineMPS)` and `*(::MultilineMPO, ::MultilineMPO)`, as these
  were not meaningful operations. Neither method had ever been callable previously. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))

### Fixed

- `entropy`, `entanglement_spectrum`, and `entanglementplot` now accept the left boundary (`site = 0`) of a finite MPS; the plot uses the selected bond to label its dimension. ([#504](https://github.com/QuantumKitHub/MPSKit.jl/pull/504))
- `GradientGrassmann` preconditioning could cease to be a descent direction on nearly rank-deficient bonds; the regularized inverse is now applied in factored form. ([#532](https://github.com/QuantumKitHub/MPSKit.jl/pull/532))
- `variance` and Hamiltonian arithmetic now support mixed scalar types; finite-state variance is evaluated using the energy-shifted Hamiltonian to reduce cancellation. ([#529](https://github.com/QuantumKitHub/MPSKit.jl/pull/529))
- `canonicalize!` no longer raises a `SpaceMismatch` for partially decoupled Hamiltonian sites. ([#526](https://github.com/QuantumKitHub/MPSKit.jl/pull/526))
- Infinite-MPO quasiparticle environments now use the correct bond indices when virtual spaces vary within the unit cell. ([#492](https://github.com/QuantumKitHub/MPSKit.jl/pull/492))
- `remove_orphans!` now terminates correctly when infinite-MPO virtual channels stop changing. ([#485](https://github.com/QuantumKitHub/MPSKit.jl/pull/485))
- `periodic_boundary_conditions` no longer raises a `SpaceMismatch` for non-self-dual virtual spaces. ([#462](https://github.com/QuantumKitHub/MPSKit.jl/pull/462))
- `FiniteExcited` returns excitations in ascending energy order. ([#443](https://github.com/QuantumKitHub/MPSKit.jl/pull/443))
- Precomputed bond derivatives now allocate contractions consistently with TensorKit multifusion space checks. ([#528](https://github.com/QuantumKitHub/MPSKit.jl/pull/528))
- `time_evolve` logging no longer references an undefined time or passes integer placeholders to floating-point logging methods. ([#469](https://github.com/QuantumKitHub/MPSKit.jl/pull/469), [#515](https://github.com/QuantumKitHub/MPSKit.jl/pull/515))
- MPO multiplication, physical-charge insertion, and Jordan-tensor scalar conversion preserve GPU storage instead of constructing CPU intermediates. ([#406](https://github.com/QuantumKitHub/MPSKit.jl/pull/406), [#444](https://github.com/QuantumKitHub/MPSKit.jl/pull/444))
- `changebonds(::FiniteMPO, ::SvdCut)` truncated long chains down to a zero operator. It now gauges
  in a separate sweep, spreads the operator norm evenly over the sites, and truncates against the
  per-bond reference scale `‖O‖^(2/length(mpo))`. ([#519](https://github.com/QuantumKitHub/MPSKit.jl/pull/519))
- `changebonds(::FiniteMPOHamiltonian, ::SvdCut)` threw a `BoundsError` for Hamiltonians with
  long-range terms. ([#519](https://github.com/QuantumKitHub/MPSKit.jl/pull/519))
- `SvdCut` now warns when a truncation empties a bond, instead of silently returning a zero operator. ([#519](https://github.com/QuantumKitHub/MPSKit.jl/pull/519))
- `checkbounds` on the `AL`/`AR`/`AC`/`C` views of a `Multiline` now delegates the column to the
  matching tensors of a line, and accepts any row due to periodicity.
  `checkbounds(Bool, ::PeriodicArray, I...)` now also accepts any index, matching `getindex`. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `size`/`axes` for a `CView` over a `Multiline` with finite lines were missing. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `transferplot` shifted the angles the wrong way for a nonzero `thetaorigin`, moving eigenvalues
  outside the plotted range. ([#428](https://github.com/QuantumKitHub/MPSKit.jl/pull/428))
- `excitations(::InfiniteMPO, ::QuasiparticleAnsatz, ::InfiniteQP, lenvs, renvs)` referenced `H_eff`  before assigning. ([#489](https://github.com/QuantumKitHub/MPSKit.jl/pull/489))
- `Base.:+`/`-` on `FiniteMPS` returned a wrong state for near-parallel operands carried by
  different tensor networks, e.g. `norm(E₀ * gs - H * gs)` coming out as `2 * norm(gs) * E₀`
  instead of ~0. The lazy gauge sweep in `CView.getindex` re-derived `AL`/`C` entries that were
  already cached, and since different code paths install different factorizations (a truncated SVD
  from DMRG vs. a positive QR from the sweep) the replacement differed by a bond unitary, so `+`
  combined tensors belonging to two different gauges. The same staleness was latent in every
  consumer that reads several gauge tensors across a center move, `dot` included.
  ([#473](https://github.com/QuantumKitHub/MPSKit.jl/issues/473), [#484](https://github.com/QuantumKitHub/MPSKit.jl/pull/484))
- Addition of single-site operands. `FiniteMPS + FiniteMPS` asserted `length > 1`, and
  `FiniteMPO + FiniteMPO` threw a space error, because both split the chain into a left and a
  right block and fuse them at the seam — of which there is none at length 1. Such an operand has
  no internal bond to fuse, so the sum is now simply the sum of the two tensors.
  ([#484](https://github.com/QuantumKitHub/MPSKit.jl/pull/484))
- `convert(TensorMap, ::FiniteMPO)` on a single-site MPO stripped the left virtual leg of `mpo[1]`
  and the right virtual leg of `mpo[end]` and contracted the two — which at length 1 is the *same*
  tensor, so it returned `O * O` on twice the physical space instead of `O`.
  ([#484](https://github.com/QuantumKitHub/MPSKit.jl/pull/484))
- `leading_boundary` with `IDMRG2` didn't update the left edge of the AC tensor, which could result in space mismatches depending on the truncation scheme. This is corrected for in ([#516](https://github.com/QuantumKitHub/MPSKit.jl/pull/516)).
- Fix hardcoding of number of physical spaces in the `changebonds` implementations for
  `FiniteMPS`, enabling its use for systems with composite physical spaces
  ([#514](https://github.com/QuantumKitHub/MPSKit.jl/pull/514))
- Fix density matrix methods with anyonic symmetries through consistency of braid orientation.
  This affected `approximate`, `DMRG2`, and `timestep` on density matrices for anyonic sector types.
  ([#509](https://github.com/QuantumKitHub/MPSKit.jl/pull/509))
- `_mpo_to_mps` threw a `SpaceMismatch` when converting a block/Jordan-structured MPO tensor (e.g.
  from `make_time_mpo`) into an MPS, since it braided the physical leg directly against a
  `SumSpace` virtual leg. It now densifies the tensor first, which the function already did to its
  return value regardless, so this adds no extra cost. ([#509](https://github.com/QuantumKitHub/MPSKit.jl/pull/509))
- `make_time_mpo` with `TaylorCluster` on a Hamiltonian whose virtual bond dimension varies along
  the chain are now correctly handled. ([#511](https://github.com/QuantumKitHub/MPSKit.jl/pull/511))
- The converting constructor of `JordanMPO_AC_Hamiltonian` assigned the "finished" block `E` to
  the "ending" field `B` whenever `B` was absent, raising a `convert` `MethodError` from deep
  inside `AC_hamiltonian`. This is reached when an `MPOHamiltonian` whose scalartype differs from
  the state's has an on-site term on a site where no interaction ends, such as a long-range one.
  ([#493](https://github.com/QuantumKitHub/MPSKit.jl/pull/493))
- Raised the `BlockTensorKit` compat lower bound to 0.3.19, which fixes a silent data-loss bug: with
  `TensorKit` 0.17.2 and `BlockTensorKit` <= 0.3.18, a permuted contraction into a sparse block
  tensor (e.g. an environment sweep near a `FiniteMPS` chain boundary when the operator and state
  have different `scalartype`s) could silently drop data instead of erroring. ([#493](https://github.com/QuantumKitHub/MPSKit.jl/pull/493))
- `approximate` with `IDMRG2` on a `MultilineMPS` with more than one row wrote the right-to-left
  edge update into the wrong row and refreshed the unit cell edge of the first row only, so the
  rows ended up mixed. ([#512](https://github.com/QuantumKitHub/MPSKit.jl/pull/512))
- `leading_boundary` with `GradientGrassmann` ignored the algorithm's `hasconverged` and `shouldstop`
  criteria, always using the optimizer's defaults instead. ([#512](https://github.com/QuantumKitHub/MPSKit.jl/pull/512))
- `isfinite(::MultilineMPO)` threw (`isfinite(typeof(m))` had no matching type-level method for
  `Multiline`). ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `changebonds(::MultilineMPO, ::SvdCut)` threw (`convert(MultilineMPS, ::MultilineMPO)` has no
  method). ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))
- `axes(m::Multiline, i)` threw for `i > 2`, but now returns `Base.OneTo(1)` for every trailing
  dimension, matching Base's own convention. ([#508](https://github.com/QuantumKitHub/MPSKit.jl/pull/508))

### Performance

- `dot` on identical `FiniteMPS` objects uses a norm-based shortcut, also avoiding redundant contractions in expectation values. ([#491](https://github.com/QuantumKitHub/MPSKit.jl/pull/491))
- Improved two-site effective-Hamiltonian contractions for long-range interactions. ([#505](https://github.com/QuantumKitHub/MPSKit.jl/pull/505))
- Extended scratch-allocator use to additional derivative contractions and TDVP bond updates. ([#520](https://github.com/QuantumKitHub/MPSKit.jl/pull/520))
- Reorganised the test suite to reduce CI wall time, as well as added the `--fast` test flag
  to test fewer sector and scalar types. ([#517](https://github.com/QuantumKitHub/MPSKit.jl/pull/517))
- `TDVP2` now performs its two-site split through the shared `gauge2!` (as two-site DMRG already
  did), avoiding unnecessary re-orthogonalisation and complexification where applicable). ([#517](https://github.com/QuantumKitHub/MPSKit.jl/pull/517))

## [0.13.11](https://github.com/QuantumKitHub/MPSKit.jl/compare/v0.13.10...v0.13.11) - 2026-05-04

### Added

- `MultilineMPO` space getters ([#407](https://github.com/QuantumKitHub/MPSKit.jl/pull/407))

### Changed

- Refactored time-evolution MPO construction ([#422](https://github.com/QuantumKitHub/MPSKit.jl/pull/422))
- Updated `TensorKitManifolds` compat to 0.8 ([#421](https://github.com/QuantumKitHub/MPSKit.jl/pull/421))
- Updated MatrixAlgebraKit algorithm specification ([#418](https://github.com/QuantumKitHub/MPSKit.jl/pull/418))
- Preparations for GPU / non-CPU array support ([#375](https://github.com/QuantumKitHub/MPSKit.jl/pull/375), [#392](https://github.com/QuantumKitHub/MPSKit.jl/pull/392))
- Generalized `calc_galerkin` to `AbstractMPS` ([#395](https://github.com/QuantumKitHub/MPSKit.jl/pull/395))
- Removed explicit call to `InfiniteMPS` in VUMPS ([#396](https://github.com/QuantumKitHub/MPSKit.jl/pull/396))
- Generalized `regauge!` to `AbstractVector` ([#393](https://github.com/QuantumKitHub/MPSKit.jl/pull/393))

### Fixed

- Various fixes for compatibility with latest TensorKit versions ([#416](https://github.com/QuantumKitHub/MPSKit.jl/pull/416))
- `changebonds` inconsistencies ([#415](https://github.com/QuantumKitHub/MPSKit.jl/pull/415))
- Small fixes for density operators ([#409](https://github.com/QuantumKitHub/MPSKit.jl/pull/409))
- Tolerance on positivity test ([#398](https://github.com/QuantumKitHub/MPSKit.jl/pull/398))

### Performance

- Benchmarks and AC/AC2 contraction improvements ([#345](https://github.com/QuantumKitHub/MPSKit.jl/pull/345))

## [0.13.10](https://github.com/QuantumKitHub/MPSKit.jl/compare/v0.13.9...v0.13.10) - 2026-02-26

### Added

- `expectation_value` for local MPO tensors
  ([#327](https://github.com/QuantumKitHub/MPSKit.jl/pull/327))
- `Base.copy` for MPS types now performs a deep copy
  ([#387](https://github.com/QuantumKitHub/MPSKit.jl/pull/387))

### Changed

- `entropy` can now also be called directly on a spectrum (singular value vector)
  ([#377](https://github.com/QuantumKitHub/MPSKit.jl/pull/377))
- Updated compat bounds to remove broken package versions

### Fixed

- Fixed `Adapt` extension for GPU support
  ([#389](https://github.com/QuantumKitHub/MPSKit.jl/pull/389))

## [0.13.9](https://github.com/QuantumKitHub/MPSKit.jl/compare/v0.13.8...v0.13.9) - 2026-02-03

### Added

- `LocalPreferences.toml` file to ensure `TensorOperations` properly precompiles on testing
  infrastructure
- `GeometryStyle` and `OperatorStyle` traits for dispatching on finite/infinite geometry and
  operator types ([#352](https://github.com/QuantumKitHub/MPSKit.jl/pull/352), [#354](https://github.com/QuantumKitHub/MPSKit.jl/pull/354))
- `Base.isfinite` methods for MPS types ([#347](https://github.com/QuantumKitHub/MPSKit.jl/pull/347))
- Bose-Hubbard example ([#342](https://github.com/QuantumKitHub/MPSKit.jl/pull/342))
- WindowMPS example update ([#350](https://github.com/QuantumKitHub/MPSKit.jl/pull/350))
- Multifusion category compatibility ([#297](https://github.com/QuantumKitHub/MPSKit.jl/pull/297))

### Fixed

- Dynamic tolerances yielded `NaN` during the initialization stage due to `1 / sqrt(iter)`
  where `iter = 0` ([#335](https://github.com/QuantumKitHub/MPSKit.jl/pull/335))
- `InfiniteMPOHamiltonian` environments with low bond dimension and high Krylov dimension now are properly
  clamped ([#335](https://github.com/QuantumKitHub/MPSKit.jl/pull/335))
- Logical operator precedence in `getproperty` function ([#346](https://github.com/QuantumKitHub/MPSKit.jl/pull/346))
- Typo in `VUMPSSvdCut` ([#361](https://github.com/QuantumKitHub/MPSKit.jl/pull/361))
- Typo in time formatting for logs ([#336](https://github.com/QuantumKitHub/MPSKit.jl/pull/336))
- Domain/codomain of `MPODerivativeOperator` ([#370](https://github.com/QuantumKitHub/MPSKit.jl/pull/370))
- In-place operations handled more carefully ([#337](https://github.com/QuantumKitHub/MPSKit.jl/pull/337))
- Orthogonalization algorithms now use correct methods ([#373](https://github.com/QuantumKitHub/MPSKit.jl/pull/373))

### Changed

- The `changebonds(state, ::RandExpand)` algorithm now no longer has to perform a
  truncated SVD to obtain the desired spaces, and instead sample the space directly
  and then generates a random isometry. This should be slightly more performant, but
  otherwise equivalent ([#335](https://github.com/QuantumKitHub/MPSKit.jl/pull/335))
- `IDMRG` refactored to follow the `IterativeSolver` interface and share code between
  `IDMRG` and `IDMRG2` ([#348](https://github.com/QuantumKitHub/MPSKit.jl/pull/348))
- Bumped compatibility for TensorKit 0.16 and MatrixAlgebraKit 0.6 ([#365](https://github.com/QuantumKitHub/MPSKit.jl/pull/365))
- Removed `_left_orth` and `_right_orth` workarounds in favor of new orthogonalization methods
- Reduced allocation while computing Galerkin error ([#366](https://github.com/QuantumKitHub/MPSKit.jl/pull/366))
- Updated `show` methods to reflect new TensorKit printing ([#341](https://github.com/QuantumKitHub/MPSKit.jl/pull/341))
- More informative errors for finite MPS ([#367](https://github.com/QuantumKitHub/MPSKit.jl/pull/367))
- Minor documentation and docstring improvements ([#363](https://github.com/QuantumKitHub/MPSKit.jl/pull/363), [#372](https://github.com/QuantumKitHub/MPSKit.jl/pull/372), [#371](https://github.com/QuantumKitHub/MPSKit.jl/pull/371))

### Deprecated

### Removed

## [0.13.8](https://github.com/QuantumKitHub/MPSKit.jl/releases/tag/v0.13.8) - 2024-10-31

See full history and previous releases on [GitHub](https://github.com/QuantumKitHub/MPSKit.jl/releases).
