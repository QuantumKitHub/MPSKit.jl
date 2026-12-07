"""
    entropy(state, [site::Int])
    entropy(spectrum::SectorVector)

Calculate the von Neumann entanglement entropy. The entropy can be computed from either an
MPS state or directly from an entanglement spectrum as obtained from
[`entanglement_spectrum`](@ref).

When called on an MPS with an integer `site`, the entropy is computed for the bipartition that
splits the chain between sites `site` and `site + 1`.
`site = 0` therefore denotes the cut to the left of the first site.
For `InfiniteMPS`, omitting `site` returns a vector of entropies, one for each site.
For `FiniteMPS` and `WindowMPS`, `site` is required.
"""
entropy(state::InfiniteMPS) = map(Base.Fix1(entropy, state), 1:length(state))
function entropy(state::Union{FiniteMPS, WindowMPS, InfiniteMPS}, loc::Int)
    return entropy(entanglement_spectrum(state, loc))
end
function entropy(spectrum::TensorKit.SectorVector{T}) where {T}
    S = zero(T)
    tol = eps(T)
    for (c, b) in pairs(spectrum)
        s = sum(b; init = zero(S)) do x
            x² = x^2
            return x <= tol ? zero(x) : x² * log(x²)
        end
        S += oftype(S, dim(c) * s)
    end
    return -S
end

"""
    infinite_temperature_density_matrix(H::MPOHamiltonian) -> MPO

Return the density matrix of the infinite temperature state for a given Hamiltonian.
This is the identity matrix in the physical space, and the identity in the auxiliary space.
"""
function infinite_temperature_density_matrix(H::MPOHamiltonian)
    V = first(left_virtualspace(H[1]))
    W = map(1:length(H)) do site
        return BraidingTensor{scalartype(H)}(physicalspace(H, site), V)
    end
    return isfinite(H) ? FiniteMPO(W) : InfiniteMPO(W)
end

"""
    calc_galerkin(below, operator, above, envs; kwargs...)
    calc_galerkin(pos, below, operator, above, envs; kwargs...)

Calculate the Galerkin error, which is the error between the solution of the original problem, and the solution of the problem projected on the tangent space.
Concretely, this is the overlap of the current state with the single-site derivative, projected onto the nullspace of the current state:

```math
\\epsilon = \\left|VL ⋅ \\left(VL^{\\dagger} ⋅ \\frac{\\partial \\text{above}}{\\partial AC_{\\text{pos}}}\\right)\\right|
```

# Keyword Arguments

- `backend = DefaultBackend()`: backend for the tensor contractions of the derivative.
- `allocator = DefaultAllocator()`: allocator serving their scratch space. A sweep that already
  holds one should pass it, rather than leaving this contraction to the garbage collector.
- `prepare = false`: build the derivative at `pos` from the prepared halves cached in the
  environments, if they hold them. Preparing costs more than one unprepared application, but an
  effective Hamiltonian at `pos` built afterwards reuses the halves that are still current.
"""
function calc_galerkin(
        pos::Int, below, operator, above, envs; prepare::Bool = false,
        backend::AbstractBackend = DefaultBackend(), allocator = DefaultAllocator()
    )
    AC´ = if prepare && has_halves(envs)
        AC_hamiltonian(pos, below, operator, above, envs; backend, allocator) * above.AC[pos]
    else
        AC_projection(pos, below, operator, above, envs; backend, allocator)
    end
    normalize!(AC´)
    return norm(project_complement!(AC´, below.AL[pos]))
end
function calc_galerkin(pos::CartesianIndex{2}, below, operator, above, envs; kwargs...)
    row, col = Tuple(pos)
    return calc_galerkin(col, below[row + 1], operator[row], above[row], envs[row]; kwargs...)
end
function calc_galerkin(below, operator, above, envs; kwargs...)
    return maximum(eachindex(below)) do pos
        return calc_galerkin(pos, below, operator, above, envs; kwargs...)
    end
end
function calc_galerkin(below::Multiline, operator, above, envs; kwargs...)
    return maximum(CartesianIndices((length(below), width(below)))) do pos
        return calc_galerkin(pos, below, operator, above, envs; kwargs...)
    end
end

"""
    entanglement_spectrum(ψ, site::Int) -> SectorVector{T, sectortype(ψ), AbstractVector{T}}

Compute the entanglement spectrum across the cut that splits the chain between sites `site` and
`site + 1`, i.e. the singular values of the gauge tensor `ψ.C[site]`.
The contributions from specific sectors can be viewed by indexing accordingly, i.e.
`entanglement_spectrum(ψ, site)[sector]`.

`site` runs over `0:length(ψ)`.
For `FiniteMPS`, `0` and `length(ψ)` are the cuts at the left and right edge of the chain.
No default is given for `FiniteMPS`; it is up to the user to specify.
For `WindowMPS` and `InfiniteMPS`, `site` defaults to `0`.
"""
function entanglement_spectrum(st::Union{InfiniteMPS, WindowMPS}, site::Int = 0)
    checkbounds(st, site)
    return LinearAlgebra.svdvals(st.C[site])
end
function entanglement_spectrum(st::FiniteMPS, site::Int)
    checkbounds(st.C, site)
    return LinearAlgebra.svdvals(st.C[site])
end

"""
    variance(state, hamiltonian, [envs = environments(state, hamiltonian, state)])

Compute the variance of the energy of the state with respect to the Hamiltonian.

For a [`FiniteMPS`](@ref), leaving out `envs` is lighter on memory, as only the environment that is
currently needed is kept. This accepts the keywords `backend` and `allocator` for the tensor
contractions.
"""
function variance end

function variance(
        state::InfiniteMPS, H::InfiniteMPOHamiltonian, envs = environments(state, H, state; storage = MemoryStorage())
    )
    e_local = map(1:length(state)) do i
        return contract_mpo_expval(
            state.AC[i], envs.GLs[i], H[i][:, :, :, end], envs.GRs[i][end]
        )
    end
    return real(expectation_value(state, (H - e_local)^2))
end

function variance(state::FiniteMPS, H::FiniteMPOHamiltonian, envs)
    return _variance(state, H, expectation_value(state, H, envs))
end
function variance(
        state::FiniteMPS, H::FiniteMPOHamiltonian;
        backend::AbstractBackend = Defaults.backend(),
        allocator = default_allocator(state, SerialScheduler())
    )
    E = expectation_value(state, H; backend, allocator)
    return _variance(state, H, E; backend, allocator)
end
# `⟨(H - E)²⟩`, for the energy `E` of `state`
function _variance(state::FiniteMPS, H::FiniteMPOHamiltonian, E; kwargs...)
    λs = fill(E / length(H), length(H))
    return real(expectation_value(state, (H - λs)^2; kwargs...))
end

function variance(state::FiniteQP, H::FiniteMPOHamiltonian, args...)
    return variance(convert(FiniteMPS, state), H)
end

function variance(state::InfiniteQP, H::InfiniteMPOHamiltonian, envs = environments(state, H; storage = MemoryStorage()))
    # I remember there being an issue here @gertian?
    istopological(state) &&
        throw(ArgumentError("variance of domain wall excitations is not implemented"))
    gs = state.left_gs

    e_local = map(1:length(state)) do i
        GL = leftenv(envs, i, gs)
        GR = rightenv(envs, i, gs)
        return contract_mpo_expval(gs.AC[i], GL, H[i][:, :, :, end], GR[end])
    end
    lattice = physicalspace(H)
    H_regularized = H - InfiniteMPOHamiltonian(
        lattice, i => e * id(storagetype(eltype(H)), lattice[i]) for (i, e) in enumerate(e_local)
    )

    # I don't remember where the formula came from
    # TODO: this is probably broken
    E_ex = dot(state, effective_excitation_hamiltonian(H, state, envs))

    rescaled_envs = environments(gs, H_regularized, gs; storage = MemoryStorage())
    GL = leftenv(rescaled_envs, 1, gs)
    GR = rightenv(rescaled_envs, 0, gs)
    E_f = @plansor GL[5 3; 1] * gs.C[0][1; 4] * conj(gs.C[0][5; 2]) * GR[4 3; 2]

    H2 = H_regularized^2

    return real(
        dot(state, effective_excitation_hamiltonian(H2, state)) - 2 * (E_f + E_ex) * E_ex + E_ex^2
    )
end

function variance(ψ, H::LazySum, envs = environments(ψ, sum(H), ψ; storage = MemoryStorage()))
    # TODO: avoid throwing error and just compute correct environments
    envs isa MultipleEnvironments &&
        throw(ArgumentError("The environment cannot be Lazy i.e. use environments of sum(H)"))
    return variance(ψ, sum(H), envs)
end
variance(ψ::FiniteMPS, H::LazySum; kwargs...) = variance(ψ, sum(H); kwargs...)

"""
    periodic_boundary_conditions(mpo::AbstractInfiniteMPO, L::Int)

Convert an infinite MPO into a finite MPO of length `L`, by mapping periodic boundary conditions onto an open system.
"""
function periodic_boundary_conditions(mpo::InfiniteMPO{O}, L = length(mpo)) where {O}
    mod(L, length(mpo)) == 0 ||
        throw(ArgumentError("length $L is not a multiple of the infinite unitcell"))
    # allocate output
    output = Vector{O}(undef, L)
    V_wrap = left_virtualspace(mpo, 1)
    ST = storagetype(O)

    util = isometry(storagetype(O), rightunitspace(V_wrap) ← one(V_wrap))
    @plansor cup[-1; -2 -3] := id(ST, V_wrap)[-2; -3] * util[-1]

    local F_right
    for i in 1:L
        # kept as rightunitspace, but might need to change if we consider off-diagonal MPOs
        V_left = i == 1 ? rightunitspace(V_wrap) : fuse(V_wrap' ⊗ left_virtualspace(mpo, i))
        V_right = i == L ? rightunitspace(V_wrap) : fuse(V_wrap' ⊗ right_virtualspace(mpo, i))
        output[i] = similar(
            mpo[i], V_left * physicalspace(mpo, i) ← physicalspace(mpo, i) * V_right
        )
        F_left = i == 1 ? cup : F_right
        F_right = i == L ? cup : isomorphism(ST, V_right ← V_wrap' * right_virtualspace(mpo, i))
        @plansor output[i][-1 -2; -3 -4] = F_left[-1; 1 2] * τ[-3 1; 4 3] *
            mpo[i][2 -2; 3 5] * conj(F_right[-4; 4 5])
    end

    return remove_orphans!(FiniteMPO(output))
end

function _indmap_pbc(chi)
    indmap = Dict{NTuple{3, Int}, Int}()
    chi_ = 0
    for b in reverse(2:chi), c in b:chi
        chi_ += 1
        indmap[1, b, c] = chi_
    end
    for a in 2:chi, b in reverse(a:chi)
        chi_ += 1
        indmap[a, b, chi] = chi_
    end
    return indmap, chi_
end

function periodic_boundary_conditions(H::InfiniteMPOHamiltonian, L = length(H))
    mod(L, length(H)) == 0 ||
        throw(ArgumentError("length $L is not a multiple of the infinite unitcell"))
    # @assert size(H[1], 1) > 2 "Not implemented"
    O = eltype(H)
    A = storagetype(O)
    S = spacetype(O)
    chi = size(H[1], 1)

    # linearize indices:
    indmap, chi_ = _indmap_pbc(chi)

    # compute all fusers
    V_wrap = left_virtualspace(H, 1)
    fusers = PeriodicVector(
        map(1:L) do i
            V_top = left_virtualspace(H, i)
            V_bot = left_virtualspace(H, i)
            return map(Iterators.product(V_top.spaces, V_wrap.spaces, V_bot.spaces)) do (v_top, v_wrap, v_bot)
                return isomorphism(A, fuse(v_top ⊗ v_wrap' ⊗ v_bot), v_top ⊗ v_wrap' ⊗ v_bot)
            end
        end
    )

    # allocate output
    output = Vector{O}(undef, L)
    for site in 1:L
        V_left = if site == 1
            leftunitspace(V_wrap)
        else
            vs = Vector{S}(undef, chi_)
            for (k, v) in indmap
                vs[v] = _firstspace(fusers[site][k...])
            end
            SumSpace(vs)
        end
        V_right = if site == L
            rightunitspace(V_wrap)
        else
            vs = Vector{S}(undef, chi_)
            for (k, v) in indmap
                vs[v] = _firstspace(fusers[site + 1][k...])
            end
            SumSpace(vs)
        end
        output[site] = similar(
            H[site], V_left ⊗ physicalspace(H, site) ← physicalspace(H, site) ⊗ V_right
        )
    end

    # bulk changes
    for site in 2:(L - 1)
        V_left = Vector{S}(undef, chi_)
        V_right = Vector{S}(undef, chi_)

        for (I, h) in nonzero_pairs(H[site])
            j, _, _, k = I.I
            # apply [j, k] above
            l = chi
            for i in max(2, k):min(l, chi)
                F_left = fusers[site][j, i, l]
                F_right = fusers[site + 1][k, i, l]
                j′ = indmap[j, i, l]
                k′ = indmap[k, i, l]
                ((j′ == 1 && k′ == 1) || (j′ == size(output[site], 1) && k′ == size(output[site], 4))) && continue
                @plansor o[-1 -2; -3 -4] := h[1 2; -3 6] * F_left[-1; 1 3 5] *
                    conj(F_right[-4; 6 7 8]) * τ[2 3; 7 4] * τ[4 5; 8 -2]
                output[site][j′, 1, 1, k′] = o
            end

            # apply [j, k] below
            i = 1
            for l in max(2, i):min(chi - 1, j)
                F_left = fusers[site][i, l, j]
                F_right = fusers[site + 1][i, l, k]
                j′ = indmap[i, l, j]
                k′ = indmap[i, l, k]
                ((j′ == 1 && k′ == 1) || (j′ == size(output[site], 1) && k′ == size(output[site], 4))) && continue
                @plansor o[-1 -2; -3 -4] := h[1 -2; 3 6] * F_left[-1; 4 2 1] *
                    conj(F_right[-4; 8 7 6]) * τ[5 2; 7 3] * τ[-3 4; 8 5]
                output[site][j′, 1, 1, k′] = o
            end
        end
    end

    # starter
    for (I, h) in nonzero_pairs(H[1])
        j, _, _, k = I.I
        # apply [j, k] above
        if j == 1
            F_right = fusers[2][k, end, end]
            j′ = indmap[k, chi, chi]
            j′ == 1 && continue
            @plansor o[-1 -2; -3 -4] := h[-1 -2; -3 2] * conj(F_right[-4; 2 3 3])
            output[1][1, 1, 1, j′] = o
        end

        # apply [j, k] below
        if 1 < j < chi
            F_right = fusers[2][1, j, k]
            j′ = indmap[1, j, k]
            j′ == 1 && continue
            @plansor o[-1 -2; -3 -4] := h[4 -2; 3 1] * conj(F_right[-4; 6 2 1]) *
                τ[5 4; 2 3] * τ[-3 -1; 6 5]
            output[1][1, 1, 1, j′] = o
        end
    end

    # ender
    for (I, h) in nonzero_pairs(H[end])
        j, _, _, k = I.I
        if k > 1
            F_left = fusers[end][j, k, chi]
            k′ = indmap[j, k, chi]
            k′ == size(output[end], 1) && continue
            @plansor o[-1 -2; -3 -4] := F_left[-1; 1 2 6] * h[1 3; -3 4] * τ[3 2; 4 5] *
                τ[5 6; -4 -2]
            output[end][k′, 1, 1, 1] = o
        end
    end

    return remove_orphans!(FiniteMPOHamiltonian(output))
end

"""
    open_boundary_conditions(mpo::InfiniteMPO, L::Int) -> FiniteMPO

Convert an infinite MPO into a finite MPO of length `L`, by applying open boundary conditions.
"""
function open_boundary_conditions(mpo::InfiniteMPO{O}, L = length(mpo)) where {O <: SparseBlockTensorMap}
    mod(L, length(mpo)) == 0 ||
        throw(ArgumentError("length $L is not a multiple of the infinite unitcell"))

    # Make a FiniteMPO, filling it up with the tensors of H
    # Only keep top row of the first and last column of the last MPO tensor

    # allocate output
    output = Vector(repeat(copy(parent(mpo)), L ÷ length(mpo)))
    output[1] = output[1][1, :, :, :]
    output[end] = output[end][:, :, :, 1]

    return FiniteMPO(output)
end

"""
    open_boundary_conditions(mpo::InfiniteMPOHamiltonian, L::Int) -> FiniteMPOHamiltonian

Convert an infinite MPO into a finite MPO of length `L`, by applying open boundary conditions.
"""
function open_boundary_conditions(mpo::InfiniteMPOHamiltonian, L = length(mpo))
    mod(L, length(mpo)) == 0 ||
        throw(ArgumentError("length $L is not a multiple of the infinite unitcell"))

    # Make a FiniteMPO, filling it up with the tensors of H
    # Only keep top row of the first and last column of the last MPO tensor

    # allocate output
    output = Vector(repeat(copy(parent(mpo)), L ÷ length(mpo)))
    output[1] = output[1][1, :, :, :]
    output[end] = output[end][:, :, :, end]

    return FiniteMPOHamiltonian(output)
end
