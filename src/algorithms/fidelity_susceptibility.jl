"""
    fidelity_susceptibility(
        state::Union{FiniteMPS, InfiniteMPS}, H₀::T,
        Vs::AbstractVector{T}, [henvs = environments(state, H₀, state)];
        maxiter = Defaults.maxiter, tol = Defaults.tol
    ) where {T <: MPOHamiltonian}
    fidelity_susceptibility(
        state::Union{FiniteMPS, InfiniteMPS}, H₀::T, Vs::AbstractVector{T},
        alg::KrylovKit.LinearSolver, [henvs = environments(state, H₀, state)]
    ) where {T <: MPOHamiltonian}

Computes the fidelity susceptibility of a the ground state `state` of a base Hamiltonian
`H₀` with respect to a set of perturbing Hamiltonians `Vs`. Each of the perturbing
Hamiltonians can be interpreted as corresponding to a tuning parameter ``aᵢ`` in a 'total'
Hamiltonian ``H = H₀ + ∑ᵢ aᵢ Vᵢ``.

Returns a matrix containing the overlaps of the elementary excitations on top of `state`
corresponding to each of the perturbing Hamiltonians. The linear problems for these
excitations are solved with `alg`, by default `GMRES(; maxiter, tol)`.
"""
function fidelity_susceptibility(
        state::Union{FiniteMPS, InfiniteMPS}, H₀::T,
        Vs::AbstractVector{T}, henvs = environments(state, H₀, state; storage = MemoryStorage());
        maxiter = Defaults.maxiter, tol = Defaults.tol
    ) where {T <: MPOHamiltonian}
    return fidelity_susceptibility(state, H₀, Vs, GMRES(; maxiter, tol), henvs)
end
function fidelity_susceptibility(
        state::Union{FiniteMPS, InfiniteMPS}, H₀::T, Vs::AbstractVector{T},
        alg::KrylovKit.LinearSolver,
        henvs = environments(state, H₀, state; storage = MemoryStorage())
    ) where {T <: MPOHamiltonian}
    # pre-allocate to improve inference timings
    E = TensorOperations.promote_contract(scalartype(state), scalartype(H₀))
    x₀ = similar(LeftGaugedQP(rand, state), E)
    tangent_vecs = similar(Vs, typeof(x₀))

    map!(tangent_vecs, Vs) do V
        # project `V` onto the excitation ansatz
        venvs = environments(state, V, state; storage = MemoryStorage())
        b = similar(x₀)
        for i in 1:length(state)
            b[i] = insertleftunit(AC_projection(i, state, V, state, venvs), 3)
        end

        E₀ = effective_excitation_renormalization_energy(H₀, b, henvs, henvs)
        H_eff = EffectiveExcitationHamiltonian(H₀, henvs, henvs, E₀)
        x, convhist = linsolve(H_eff, b, b, alg)
        convhist.converged == 0 && @warn "failed to converge: normres = $(convhist.normres)"
        return x
    end

    return [dot(a, b) for a in tangent_vecs, b in tangent_vecs]
end
