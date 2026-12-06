#=
    an excitation tensor has 4 legs (1,2),(3,4)
    the first and the last are virtual, the second is physical, the third is the utility leg
=#
"""
$(TYPEDEF)

Optimization algorithm for quasi-particle excitations on top of MPS groundstates.

# Constructors

    QuasiparticleAnsatz()
    QuasiparticleAnsatz(; kwargs...)
    QuasiparticleAnsatz(alg)

Create a `QuasiparticleAnsatz` algorithm with the given eigensolver, or by passing the
keyword arguments to [`Arnoldi`](@extref KrylovKit.Arnoldi).

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`excitations`](@ref).

# References

* [Haegeman et al. Phys. Rev. Let. 111 (2013)](@cite haegeman2013)
"""
struct QuasiparticleAnsatz{A, E, B} <: Algorithm
    "algorithm used for the eigenvalue solvers"
    alg::A

    "algorithm used for the quasiparticle environments"
    alg_environments::E

    "backend for tensor contractions and index manipulations"
    backend::B
end
QuasiparticleAnsatz(alg, alg_environments) =
    QuasiparticleAnsatz(alg, alg_environments, Defaults.backend())
function QuasiparticleAnsatz(;
        alg_environments = Defaults.alg_environments(; dynamic_tols = false),
        backend = Defaults.backend(),
        kwargs...
    )
    alg = Defaults.alg_eigsolve(; dynamic_tols = false, kwargs...)
    return QuasiparticleAnsatz(alg, alg_environments, backend)
end

################################################################################
#                           Infinite Excitations                               #
################################################################################

function excitations(H, alg::QuasiparticleAnsatz, ϕ₀::InfiniteQP, lenvs, renvs; num::Int = 1)
    E = effective_excitation_renormalization_energy(H, ϕ₀, lenvs, renvs)
    H_eff = EffectiveExcitationHamiltonian(H, lenvs, renvs, E)
    Es, ϕs, convhist = eigsolve(ϕ₀, num, :SR, alg.alg) do ϕ
        return H_eff(ϕ, alg.alg_environments; alg.backend)
    end
    convhist.converged < num &&
        @warn "excitation failed to converge: normres = $(convhist.normres)"

    return Es, ϕs
end
function excitations(H, alg::QuasiparticleAnsatz, ϕ₀::InfiniteQP, lenvs; num = 1, kwargs...)
    # Infer `renvs` in function body as it depends on `solver`.
    renvs = !istopological(ϕ₀) ? lenvs : environments(ϕ₀.right_gs, H, ϕ₀.right_gs; kwargs...)
    return excitations(H, alg, ϕ₀, lenvs, renvs; num, kwargs...)
end
function excitations(H, alg::QuasiparticleAnsatz, ϕ₀::InfiniteQP; num = 1, kwargs...)
    # Infer `lenvs` in function body as it depends on `solver`.
    lenvs = environments(ϕ₀.left_gs, H, ϕ₀.left_gs; kwargs...)
    return excitations(H, alg, ϕ₀, lenvs; num, kwargs...)
end

"""
    excitations(
            H, algorithm::QuasiparticleAnsatz, momentum::Union{Number, Vector{<:Number}},
            left_ψ::InfiniteMPS, [left_environment],
            [right_ψ::InfiniteMPS], [right_environment];
            kwargs...
        ) -> (energies, states)

Create and optimize infinite quasiparticle states.

# Arguments

- `H::AbstractMPO`: operator for which to find the excitations
- `algorithm::QuasiparticleAnsatz`: optimization algorithm
- `momentum::Union{Number, Vector{<:Number}}`: momentum or list of momenta
- `left_ψ::InfiniteMPS`: left ground state
- `[left_environment]`: left ground state environment
- `[right_ψ::InfiniteMPS]`: right ground state
- `[right_environment]`: right ground state environment

# Keyword Arguments

- `num::Int`: number of excited states to compute
- `solver`: algorithm for the linear solver of the quasiparticle environments
- `sector = leftunit(left_ψ)`: charge of the quasiparticle state
- `parallel = true`: enable multi-threading over different momenta
"""
function excitations(
        H, alg::QuasiparticleAnsatz, momentum::Number, lmps::InfiniteMPS,
        lenvs = environments(lmps, H, lmps), rmps::InfiniteMPS = lmps,
        renvs = lmps === rmps ? lenvs : environments(rmps, H, rmps);
        sector = leftunit(lmps), kwargs...
    )
    ϕ₀ = LeftGaugedQP(rand, lmps, rmps; sector, momentum)
    return excitations(H, alg, ϕ₀, lenvs, renvs; kwargs...)
end
function excitations(
        H, alg::QuasiparticleAnsatz, momenta, lmps,
        lenvs = environments(lmps, H, lmps), rmps = lmps,
        renvs = lmps === rmps ? lenvs : environments(rmps, H, rmps);
        verbosity = Defaults.verbosity, num = 1,
        sector = leftunit(lmps), parallel = true, kwargs...
    )
    # wrapper to evaluate sector as positional argument
    Toutput = let
        function wrapper(H, alg, p, lmps, lenvs, rmps, renvs, sector; kwargs...)
            return excitations(
                H, alg, p, lmps, lenvs, rmps, renvs; sector, kwargs...
            )
        end
        Core.Compiler.return_type(
            wrapper, Tuple{
                typeof(H), typeof(alg), eltype(momenta), typeof(lmps),
                typeof(lenvs), typeof(rmps), typeof(renvs), typeof(sector),
            }
        )
    end

    results = similar(momenta, Toutput)
    scheduler = parallel ? :greedy : :serial
    tmap!(results, momenta; scheduler) do momentum
        E, ϕ = excitations(
            H, alg, momentum, lmps, lenvs, rmps, renvs; num, kwargs...,
            sector
        )
        verbosity ≥ VERBOSE_CONV && @info "Found excitations for momentum = $(momentum)"
        return E, ϕ
    end

    Ep = permutedims(reduce(hcat, map(x -> x[1][1:num], results)))
    Bp = permutedims(reduce(hcat, map(x -> x[2][1:num], results)))

    return Ep, Bp
end

################################################################################
#                           Finite Excitations                                 #
################################################################################

function excitations(
        H, alg::QuasiparticleAnsatz, ϕ₀::FiniteQP,
        lenvs = environments(ϕ₀.left_gs, H, ϕ₀.left_gs),
        renvs = !istopological(ϕ₀) ? lenvs : environments(ϕ₀.right_gs, H, ϕ₀.right_gs);
        num = 1
    )
    E = effective_excitation_renormalization_energy(H, ϕ₀, lenvs, renvs)
    H_eff = EffectiveExcitationHamiltonian(H, lenvs, renvs, E)
    Es, ϕs, convhist = eigsolve(ϕ₀, num, :SR, alg.alg) do ϕ
        return H_eff(ϕ, alg.alg_environments; alg.backend)
    end

    convhist.converged < num &&
        @warn "excitation failed to converge: normres = $(convhist.normres)"

    return Es, ϕs
end

"""
    excitations(
            H, algorithm::QuasiparticleAnsatz, left_ψ::FiniteMPS, [left_environment],
            [right_ψ::FiniteMPS], [right_environment]; kwargs...
        ) -> (energies, states)

Create and optimize finite quasiparticle states.

# Arguments

- `H::AbstractMPO`: operator for which to find the excitations
- `algorithm::QuasiparticleAnsatz`: optimization algorithm
- `left_ψ::FiniteMPS`: left ground state
- `[left_environment]`: left ground state environment
- `[right_ψ::FiniteMPS]`: right ground state
- `[right_environment]`: right ground state environment

# Keyword Arguments

- `num::Int`: number of excited states to compute
- `sector = leftunit(lmps)`: charge of the quasiparticle state
"""
function excitations(
        H, alg::QuasiparticleAnsatz, lmps::FiniteMPS,
        lenvs = environments(lmps, H, lmps), rmps::FiniteMPS = lmps,
        renvs = lmps === rmps ? lenvs : environments(rmps, H, rmps);
        sector = leftunit(lmps), num = 1
    )
    ϕ₀ = LeftGaugedQP(rand, lmps, rmps; sector)
    return excitations(H, alg, ϕ₀, lenvs, renvs; num)
end

################################################################################
#                           Statmech Excitations                               #
################################################################################

function excitations(
        H::MultilineMPO, alg::QuasiparticleAnsatz, ϕ₀::MultilineQP, lenvs, renvs;
        num = 1
    )
    H_effs = map(parent(H), parent(ϕ₀), parent(lenvs), parent(renvs)) do h, ϕ, lenv, renv
        E₀ = effective_excitation_renormalization_energy(h, ϕ, lenv, renv)
        return EffectiveExcitationHamiltonian(h, lenv, renv, E₀)
    end
    H_eff = Multiline(H_effs)

    Es, ϕs, convhist = eigsolve(ϕ₀, num, :LM, alg.alg) do ϕ
        return H_eff(ϕ, alg.alg_environments)
    end
    convhist.converged < num &&
        @warn "excitation failed to converge: normres = $(convhist.normres)"

    return Es, ϕs
end

function excitations(
        H::InfiniteMPO, alg::QuasiparticleAnsatz, ϕ₀::InfiniteQP, lenvs, renvs;
        num = 1
    )
    E = effective_excitation_renormalization_energy(H, ϕ₀, lenvs, renvs)
    H_eff = EffectiveExcitationHamiltonian(H, lenvs, renvs, E)

    Es, ϕs, convhist = eigsolve(ϕ₀, num, :LM, alg.alg) do ϕ
        return H_eff(ϕ, alg.alg_environments)
    end
    convhist.converged < num &&
        @warn "excitation failed to converge: normres = $(convhist.normres)"

    return Es, ϕs
end

function excitations(
        H::MultilineMPO, alg::QuasiparticleAnsatz, ϕ₀::MultilineQP, lenvs;
        kwargs...
    )
    # Infer `renvs` in function body as it depends on `solver`.
    renvs = !istopological(ϕ₀) ? lenvs : environments(ϕ₀.right_gs, H, ϕ₀.right_gs; kwargs...)
    return excitations(H, alg, ϕ₀, lenvs, renvs; kwargs...)
end
function excitations(
        H::MultilineMPO, alg::QuasiparticleAnsatz, ϕ₀::MultilineQP;
        num = 1, kwargs...
    )
    # Infer `lenvs` in function body as it depends on `solver`.
    lenvs = environments(ϕ₀.left_gs, H, ϕ₀.left_gs; kwargs...)
    return excitations(H, alg, ϕ₀, lenvs; num, kwargs...)
end

function excitations(
        H::MPO, alg::QuasiparticleAnsatz, momentum::Real, lmps::InfiniteMPS,
        lenvs = environments(lmps, H, lmps), rmps::InfiniteMPS = lmps,
        renvs = lmps === rmps ? lenvs : environments(rmps, H, rmps);
        kwargs...
    )
    multiline_H = convert(MultilineMPO, H)
    multiline_lmps = convert(MultilineMPS, lmps)
    lenvs′ = Multiline([lenvs])
    if lmps === rmps
        multiline_rmps = multiline_lmps
        renvs′ = lenvs′
    else
        multiline_rmps = convert(MultilineMPS, rmps)
        renvs′ = Multiline([renvs])
    end

    return excitations(
        multiline_H, alg, momentum, multiline_lmps, lenvs′, multiline_rmps, renvs′;
        kwargs...
    )
end

function excitations(
        H::MultilineMPO, alg::QuasiparticleAnsatz, momentum::Real, lmps::MultilineMPS,
        lenvs = environments(lmps, H, lmps), rmps = lmps,
        renvs = lmps === rmps ? lenvs : environments(rmps, H, rmps);
        sector = leftunit(lmps), kwargs...
    )
    ϕ₀ = LeftGaugedQP(randn, lmps, rmps; sector, momentum)
    return excitations(H, alg, ϕ₀, lenvs, renvs; kwargs...)
end

################################################################################
#                                H_eff                                         #
################################################################################

"""
    ExcitationScratch

Memory that an [`EffectiveExcitationHamiltonian`](@ref) keeps between its applications, which
are the matrix-vector products of the excitation eigensolver: the scratch allocators of the two
environment halves and of the local applications (one per site, as the sites are handled
concurrently), and the right quasiparticle environments of the previous application, which are
refreshed rather than allocated anew. The allocators are created on first use, from
the ground state they will serve.
"""
mutable struct ExcitationScratch
    halves::Any
    sites::Any
    envs::Any
    key::Any # the ground states and auxiliary space the cached environments belong to
end
ExcitationScratch() = ExcitationScratch(nothing, nothing, nothing, nothing)

function excitation_scratch!(s::ExcitationScratch, ϕ::QP)
    if isnothing(s.halves) || length(s.sites) != length(ϕ)
        gs = ϕ.left_gs
        s.halves = (default_allocator(gs, SerialScheduler()), default_allocator(gs, SerialScheduler()))
        s.sites = [default_allocator(gs, SerialScheduler()) for _ in 1:length(ϕ)]
    end
    return s
end

# the previous environments are only reused for an excitation of the same structure
function cached_excitation_envs(s::ExcitationScratch, ϕ::QP)
    key = (ϕ.left_gs, ϕ.right_gs, auxiliaryspace(ϕ))
    isnothing(s.key) && return nothing
    (s.key[1] === key[1] && s.key[2] === key[2] && s.key[3] == key[3]) || return nothing
    return s.envs
end
function cache_excitation_envs!(s::ExcitationScratch, ϕ::QP, envs)
    s.key = (ϕ.left_gs, ϕ.right_gs, auxiliaryspace(ϕ))
    s.envs = envs
    return s
end

struct EffectiveExcitationHamiltonian{TO, TGL, TGR, E}
    operator::TO
    lenvs::TGL
    renvs::TGR
    energy::E
    scratch::ExcitationScratch
end
EffectiveExcitationHamiltonian(operator, lenvs, renvs, energy) =
    EffectiveExcitationHamiltonian(operator, lenvs, renvs, energy, ExcitationScratch())
# to allow Multiline checks
Base.length(H::EffectiveExcitationHamiltonian) = length(H.operator)



function (H::EffectiveExcitationHamiltonian)(
        ϕ::QP, alg_environments = DefaultAlgorithm();
        backend::AbstractBackend = DefaultBackend(), scheduler = Defaults.scheduler[]
    )
    scratch = excitation_scratch!(H.scratch, ϕ)
    # a finite chain is swept serially, and fills the caches of the ground state environments
    # before the sites access them concurrently
    if ϕ isa FiniteQP
        leftenv(H.lenvs, length(ϕ), ϕ.left_gs; backend)
        rightenv(H.renvs, 1, ϕ.right_gs; backend)
    end

    # Only the right quasiparticle environments are stored: the sites are visited from left to
    # right, so the left ones can be generated on the way.
    halves = Vector{Any}(undef, 2)
    cached = cached_excitation_envs(scratch, ϕ)
    tforeach(1:2; scheduler = ϕ isa FiniteQP ? SerialScheduler() : scheduler) do half
        halves[half] = if isone(half)
            left_qp_sweep(
                ϕ, H.operator, alg_environments; lenvs = H.lenvs, backend,
                allocator = scratch.halves[1]
            )
        else
            right_qp_environments(
                ϕ, H.operator, alg_environments; lenvs = H.lenvs, renvs = H.renvs, backend,
                allocator = scratch.halves[2], envs = cached
            )
        end
        return nothing
    end
    GBL, step = halves[1]
    qp_envs = halves[2]
    cache_excitation_envs!(scratch, ϕ, qp_envs)

    return _excitation_sweep(
        H.operator, ϕ, H.energy, GBL, step, qp_envs, scheduler;
        backend, allocators = scratch.sites
    )
end

# Apply the effective Hamiltonian from left to right, where `GBL` is the left quasiparticle
# environment of the first site and `step` advances it. Only the sites that are being worked on
# hold on to their `GBL`.
function _excitation_sweep(
        H, ϕ, E, GBL, step, envs, scheduler; backend, allocators
    )
    ϕ′ = similar(ϕ)
    apply(site, GBL) = (
        ϕ′[site] = _effective_excitation_local_apply(
            site, ϕ, H, E[site], GBL, envs; backend, allocator = allocators[site]
        )
    )
    # no more sites than there are threads are in flight, which also bounds how many
    # environments are held on to
    inflight = Base.Semaphore(Threads.nthreads())
    @sync for site in 1:length(ϕ)
        if scheduler isa SerialScheduler
            apply(site, GBL)
        else
            Base.acquire(inflight)
            let GBL = GBL
                Threads.@spawn try
                    apply(site, GBL)
                finally
                    Base.release(inflight)
                end
            end
        end
        site < length(ϕ) && (GBL = step(GBL, site))
    end
    return ϕ′
end
function (H::Multiline{T})(
        ϕ::MultilineQP, alg_environments = DefaultAlgorithm(); kwargs...
    ) where {T <: EffectiveExcitationHamiltonian}
    return Multiline(map((x, y) -> x(y, alg_environments; kwargs...), parent(H), parent(ϕ)))
end

function effective_excitation_hamiltonian(H, ϕ, envs = environments(ϕ, H))
    E₀ = effective_excitation_renormalization_energy(H, ϕ, envs.leftenvs, envs.rightenvs)
    return effective_excitation_hamiltonian(H, ϕ, envs, E₀)
end
function effective_excitation_hamiltonian(
        H, ϕ, qp_envs, E, scheduler = Defaults.scheduler[];
        backend::AbstractBackend = DefaultBackend(), allocators = nothing
    )
    ϕ′ = similar(ϕ)
    # This is the site that fans out, so it is the one that reads the scheduler and derives
    # the allocator from it, unless every site brings its own (persistent) allocator
    shared = isnothing(allocators) ? default_allocator(ϕ.left_gs, scheduler) : nothing
    tforeach(1:length(ϕ); scheduler) do loc
        allocator = isnothing(allocators) ? shared : allocators[loc]
        ϕ′[loc] = _effective_excitation_local_apply(
            loc, ϕ, H, E[loc], qp_envs.leftBenvs[loc], qp_envs; backend, allocator
        )
        return nothing
    end
    return ϕ′
end

function effective_excitation_hamiltonian(
        H::MultilineMPO, ϕ::MultilineQP, envs = environments(ϕ, H)
    )
    E₀ = map(
        effective_excitation_renormalization_energy, parent(H), parent(ϕ),
        parent(envs).leftenvs, parent(envs).rightenvs
    )
    return effective_excitation_hamiltonian(H, ϕ, envs, E₀)
end
function effective_excitation_hamiltonian(H::MultilineMPO, ϕ::MultilineQP, envs, E)
    return Multiline(
        map(effective_excitation_hamiltonian, parent(H), parent(ϕ), parent(envs), E)
    )
end

function _effective_excitation_local_apply(
        site, ϕ, H::MPOHamiltonian, E::Number, GBL, envs;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    B = ϕ[site]
    GL = leftenv(envs.leftenvs, site, ϕ.left_gs; backend, allocator)
    GR = rightenv(envs.rightenvs, site, ϕ.right_gs; backend, allocator)

    # renormalize first -> allocates destination
    B′ = scale(B, -E)

    # B in center
    @plansor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GL[-1 5; 4] * B[4 2; -3 1] * H[site][5 -2; 2 3] * GR[1 3; -4]

    # B to the left
    if site > 1 || ϕ isa InfiniteQP
        AR = ϕ.right_gs.AR[site]
        @plansor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GBL[-1 4; -3 5] * AR[5 2; 1] * H[site][4 -2; 2 3] * GR[1 3; -4]
    end

    # B to the right
    if site < length(ϕ.left_gs) || ϕ isa InfiniteQP
        AL = ϕ.left_gs.AL[site]
        GBR = envs.rightBenvs[site]
        @plansor backend = backend allocator = allocator B′[-1 -2; -3 -4] += GL[-1 2; 1] * AL[1 3; 4] * H[site][2 -2; 3 5] * GBR[4 5; -3 -4]
    end

    return B′
end

function _effective_excitation_local_apply(
        site, ϕ, H::MPO, E::Number, GBL, envs;
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    left_gs = ϕ.left_gs
    right_gs = ϕ.right_gs

    B = ϕ[site]
    GL = leftenv(envs.leftenvs, site, ϕ.left_gs; backend, allocator)
    GR = rightenv(envs.rightenvs, site, ϕ.right_gs; backend, allocator)

    @plansor backend = backend allocator = allocator T[-1 -2; -3 -4] := GL[-1 5; 4] * B[4 2; -3 1] * H[site][5 -2; 2 3] * GR[1 3; -4]

    @plansor backend = backend allocator = allocator T[-1 -2; -3 -4] += GBL[-1 4; -3 5] *
        right_gs.AR[site][5 2; 1] * H[site][4 -2; 2 3] * GR[1 3; -4]

    @plansor backend = backend allocator = allocator T[-1 -2; -3 -4] += GL[-1 2; 1] * left_gs.AL[site][1 3; 4] *
        H[site][2 -2; 3 5] * envs.rightBenvs[site][4 5; -3 -4]

    return scale!(T, inv(E))
end

function effective_excitation_renormalization_energy(H, ϕ, lenvs, renvs)
    ψ_left = ϕ.left_gs
    ψ_right = ϕ.right_gs
    E = Vector{scalartype(ϕ)}(undef, length(ϕ))
    for i in eachindex(E)
        E[i] = contract_mpo_expval(
            ψ_left.AC[i], leftenv(lenvs, i, ψ_left), H[i], rightenv(lenvs, i, ψ_left)
        )
        if istopological(ϕ)
            E[i] += contract_mpo_expval(
                ψ_right.AC[i], leftenv(renvs, i, ψ_right), H[i], rightenv(renvs, i, ψ_right)
            )
            E[i] /= 2
        end
    end
    return E
end
