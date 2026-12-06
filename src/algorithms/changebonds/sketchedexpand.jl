"""
$(TYPEDEF)

An algorithm that expands the bond dimension like [`OptimalExpand`](@ref) — selecting the
dominant directions of the projected two-site update orthogonal to the current state — but at
single-site cost using the randomized "shrewd selection" of Controlled Bond Expansion.
A random sketch of the orthogonal complement
is folded into the effective environment, collapsing the large bond before the two-site update is
ever formed, and the dominant directions are read off a small singular value decomposition.

The state-preserving behaviour matches [`OptimalExpand`](@ref).

!!! note
    `trunc` bounds how much is *added* to each bond, not the total bond dimension that is kept:
    it sizes the sketch target `Vk` within the orthogonal complement (see
    [`sketch_space`](@ref)), so `truncrank(k)` aims to grow every bond by `k`, capped by the
    dimension of the local complement. Because that target space is selected from uniformly
    random weights rather than from a spectrum, its per-sector split is drawn at random rather
    than ordered by importance — unlike [`OptimalExpand`](@ref), where the decomposition itself
    picks out the dominant sectors — so only `truncrank` and `truncspace` have a robust meaning
    here. The `trunc` of [`SvdCut`](@ref), and of the drivers [`DMRG`](@ref) and [`TDVP`](@ref),
    has the other meaning: it bounds what is *kept*.

!!! note
    Only defined for `FiniteMPS` (through [`changebond!`](@ref)), so it can be used standalone or
    as the `alg_expand` strategy of [`DMRG`](@ref). The reported `ϵ_2site` is a randomized
    estimate, and the folded application does not exploit `JordanMPO` sparsity.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`changebonds`](@ref) and [`changebonds!`](@ref).

# References

* [Gleis et al. Phys. Rev. Lett. 130, 246402 (2023)](@cite gleis2023)
"""
@kwdef struct SketchedExpand{S, B} <: Algorithm
    "algorithm used to orthonormalize the sketched complement (passed as the `alg` of `left_orth!`/`right_orth!`); `nothing` selects QR without oversampling and an SVD-based decomposition otherwise"
    alg_orth::S = nothing

    "[truncation strategy](@extref MatrixAlgebraKit.TruncationStrategy) selecting how many directions are *added* to each bond, rather than how much of the bond is kept"
    trunc::TruncationStrategy

    "number of extra sketch columns drawn beyond the target rank (range-finder oversampling)"
    oversampling::Int = 0

    "backend for tensor contractions and index manipulations"
    backend::B = Defaults.backend()
end

"""
    sketch_space(V, alg::SketchedExpand) -> Vℓ, Vk

The random-sketch space `Vℓ` drawn from the complement `V`, together with its oversampling-free
target `Vk` (selected by `alg.trunc`). `Vℓ` enlarges `Vk` by `alg.oversampling` extra
directions (capped by `V`); the selection is truncated back to `Vk`.
"""
function sketch_space(V, alg::SketchedExpand)
    Vk = sample_space(V, alg.trunc)
    alg.oversampling == 0 && return Vk, Vk
    Vp = typeof(V)(c => min(dim(V, c), alg.oversampling) for c in sectors(V))
    return infimum(V, Vk ⊕ Vp), Vk
end

# Finite system
# -------------
# Rather than forming the two-site update, a random sketch of the orthogonal complement is folded
# into the effective environment, and the dominant directions are read off a small SVD of the
# sketched gradient. The complement projectors act with the isometric MPS tensors directly, which
# leaves the MPS gauge (and any incrementally-maintained environments) untouched.
function changebond!(
        site::Int, ::Val{:right}, ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs;
        normalize::Bool = true, allocator = default_allocator(ψ, SerialScheduler()),
    )
    left = ψ.AC[site]
    right = ψ.AR[site + 1]
    AL, _, _ = left_gauge(left)        # local left-isometric form
    ARtt = _transpose_tail(right)   # AR is already right-isometric

    # nothing to add when either complement is empty (e.g. edge bonds)
    compL = fuse(codomain(AL)) ⊖ only(domain(AL))
    compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
    (dim(compL) == 0 || dim(compR) == 0) && return ψ

    # random sketch of the left complement, folded into the left environment
    Vℓ, Vk = sketch_space(compL, alg)
    Ω = randisometry(scalartype(left), codomain(AL) ← Vℓ)
    Q, _ = qr_compact!(project_complement!(Ω, AL))
    GL = leftenv(envs, site, ψ; alg.backend, allocator) *
        TransferMatrix(left, H[site], Q; alg.backend, allocator)
    Hac = MPO_AC_Hamiltonian(
        GL, H[site + 1], rightenv(envs, site + 1, ψ; alg.backend, allocator), alg.backend, allocator
    )
    Y = Hac * right

    # orthonormalize the sketched right complement, truncating away the oversampling padding
    B = project_complement_right!(_transpose_tail(Y), ARtt)
    if dim(Vℓ) == dim(Vk)        # no oversampling: a plain QR/LQ suffices
        _, ar_re = right_orth!(B; alg = alg.alg_orth)
    else
        _, ar_re = right_orth!(B; trunc = truncspace(Vk), alg = alg.alg_orth)
    end

    # optimal vectors at site+1
    # embed `left` into the enlarged domain (zero weight in the new directions), leaving the state
    # unchanged
    nal_space = codomain(left) ← (only(domain(left)) ⊕ space(ar_re, 1))
    nal, nc, _ = left_gauge(absorb!(zerovector!(similar(left, nal_space)), left))
    nar = _transpose_front(catcodomain(_transpose_tail(right), ar_re))

    normalize && normalize!(nc)
    ψ.AC[site] = (nal, nc)
    ψ.AC[site + 1] = (nc, nar)
    return ψ
end
function changebond!(
        site::Int, ::Val{:left}, ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs;
        normalize::Bool = true, allocator = default_allocator(ψ, SerialScheduler()),
    )
    left = ψ.AL[site - 1]
    right = ψ.AC[site]
    _, ARtt = right_orth!(_transpose_tail(right; copy = true); trunc = notrunc())  # local right-isometric form

    # nothing to add when either complement is empty (e.g. edge bonds)
    compL = fuse(codomain(left)) ⊖ only(domain(left))
    compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
    (dim(compL) == 0 || dim(compR) == 0) && return ψ

    # random sketch of the right complement, folded into the right environment
    Vℓ, Vk = sketch_space(compR, alg)
    Ω = adjoint(randisometry(scalartype(right), domain(ARtt) ← Vℓ))
    _, Qr_o = lq_compact!(project_complement_right!(Ω, ARtt))
    Qr = _transpose_front(Qr_o)
    GR = TransferMatrix(right, H[site], Qr; alg.backend, allocator) *
        rightenv(envs, site, ψ; alg.backend, allocator)
    Hac = MPO_AC_Hamiltonian(
        leftenv(envs, site - 1, ψ; alg.backend, allocator), H[site - 1], GR, alg.backend, allocator
    )
    Y = Hac * left

    # orthonormalize the sketched left complement, truncating away the oversampling padding
    B = project_complement!(Y, left)
    if dim(Vℓ) == dim(Vk)        # no oversampling: a plain QR/LQ suffices
        Q, _ = left_orth!(B; alg = alg.alg_orth)
    else
        Q, _ = left_orth!(B; trunc = truncspace(Vk), alg = alg.alg_orth)
    end

    # optimal vectors at site-1
    right_tail = _transpose_tail(right)
    # embed `_transpose_tail(right)` into the enlarged codomain (zero weight in the new
    # directions), leaving the state unchanged
    nc_space = (codomain(right_tail)[1] ⊕ _lastspace(Q)') ← domain(right_tail)
    nc, Qr2 = lq_compact!(absorb!(zerovector!(similar(right_tail, nc_space)), right_tail))
    AL_exp = catdomain(left, Q)

    normalize && normalize!(nc)
    ψ.AC[site] = (nc, _transpose_front(Qr2))
    ψ.AC[site - 1] = (AL_exp, nc)
    return ψ
end

changebonds(ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs = environments(ψ, H, ψ)) =
    changebonds!(copy(ψ), H, alg, envs)

function changebonds!(ψ::AbstractFiniteMPS, H, alg::SketchedExpand, envs = environments(ψ, H, ψ))
    for i in 1:(length(ψ) - 1)
        changebond!(i, Val(:right), ψ, H, alg, envs)
    end
    compact_environments!(envs)
    return ψ, envs
end

# Infinite system
# ---------------
function _init_sketched_C0(C_old::MPSBondTensor, V::ElementarySpace)
    C₀ = similar(C_old, V ← V)
    id!(C₀)
    scale!(C₀, eps(real(scalartype(C_old)))^(3 / 4))
    for c in intersect(blocksectors(C₀), blocksectors(C_old))
        b_new = block(C₀, c)
        b_old = block(C_old, c)
        m = min(size(b_new, 1), size(b_old, 1))
        n = min(size(b_new, 2), size(b_old, 2))
        b_new[1:m, 1:n] .= @view b_old[1:m, 1:n]
    end
    return normalize!(C₀)
end

function _regauge_from_sweep!(ψ::InfiniteMPS, A_src::PeriodicVector, order::Symbol, alg_gauge)
    makefullrank!(A_src)
    A = copy.(A_src)
    ψ.AL .= similar.(A)
    ψ.AR .= similar.(A)
    ψ.AC .= similar.(A)
    C₀ = _init_sketched_C0(ψ.C[0], right_virtualspace(A[end]))
    gaugefix!(ψ, A, C₀; order = order, alg_gauge.tol, alg_gauge.maxiter)
    mul!.(ψ.AC, ψ.AL, ψ.C)
    return ψ
end

function _sketch_left_2site(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    AL, _, _ = left_gauge(ψ.AL[i])
    right = ψ.AR[i + 1]
    _, ARtt = right_orth!(_transpose_tail(right; copy = true); trunc = notrunc())
    compL = fuse(codomain(AL)) ⊖ only(domain(AL))
    compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
    V_avail = infimum(compL, compR)
    dim(V_avail) == 0 && return nothing
    Vℓ, Vk = sketch_space(V_avail, alg)
    dim(Vℓ) == 0 && return nothing
    Ω = adjoint(randisometry(scalartype(right), domain(ARtt) ← Vℓ))
    _, Qr_o = lq_compact!(project_complement_right!(Ω, ARtt))
    Qr = _transpose_front(Qr_o)
    GR = TransferMatrix(right, H[i + 1], Qr; alg.backend, allocator) * rightenv(envs, i + 1, ψ)
    Hac = MPO_AC_Hamiltonian(leftenv(envs, i, ψ), H[i], GR, alg.backend, allocator)
    Y = Hac * ψ.AL[i]
    B = project_complement!(Y, AL)
    if dim(Vℓ) == dim(Vk)
        Q_L, _ = left_orth!(B; alg = alg.alg_orth)
    else
        Q_L, _ = left_orth!(B; trunc = truncspace(Vk), alg = alg.alg_orth)
    end
    return Q_L
end

function _sketch_right_2site(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    left = ψ.AL[i - 1]
    AL, _, _ = left_gauge(left)
    _, ARtt = right_orth!(_transpose_tail(ψ.AR[i]; copy = true); trunc = notrunc())
    compL = fuse(codomain(AL)) ⊖ only(domain(AL))
    compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
    V_avail = infimum(compL, compR)
    dim(V_avail) == 0 && return nothing
    Vℓ, Vk = sketch_space(V_avail, alg)
    dim(Vℓ) == 0 && return nothing
    Ω = randisometry(scalartype(left), codomain(AL) ← Vℓ)
    Q, _ = qr_compact!(project_complement!(Ω, AL))
    GL = leftenv(envs, i - 1, ψ) * TransferMatrix(left, H[i - 1], Q; alg.backend, allocator)
    Hac = MPO_AC_Hamiltonian(GL, H[i], rightenv(envs, i, ψ), alg.backend, allocator)
    Y = Hac * ψ.AR[i]
    B = project_complement_right!(_transpose_tail(Y), ARtt)
    if dim(Vℓ) == dim(Vk)
        _, Q_R = right_orth!(B; alg = alg.alg_orth)
    else
        _, Q_R = right_orth!(B; trunc = truncspace(Vk), alg = alg.alg_orth)
    end
    return Q_R
end

function _sketch_left_3s(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    AL, _, _ = left_gauge(ψ.AL[i])
    compL = fuse(codomain(AL)) ⊖ only(domain(AL))
    dim(compL) == 0 && return nothing
    T = promote_type(scalartype(ψ), scalartype(H[i]))
    combiner = _get_combiner(T, right_virtualspace(ψ.AL[i]), right_virtualspace(H[i]))'
    Vpert = only(only(domain(combiner)))
    V_avail = infimum(compL, Vpert)
    dim(V_avail) == 0 && return nothing
    Vℓ, Vk = sketch_space(V_avail, alg)
    dim(Vℓ) == 0 && return nothing
    Ω = randisometry(T, Vpert ← Vℓ)
    mpo_ac = MPO_AC_Hamiltonian(leftenv(envs, i, ψ), H[i], combiner, alg.backend, allocator)
    Y = (mpo_ac * ψ.AL[i]) * Ω
    B = project_complement!(Y, AL)
    if dim(Vℓ) == dim(Vk)
        Q_L, _ = left_orth!(B; alg = alg.alg_orth)
    else
        Q_L, _ = left_orth!(B; trunc = truncspace(Vk), alg = alg.alg_orth)
    end
    return Q_L
end

function _sketch_right_3s(i::Int, ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand, envs, allocator)
    _, ARtt = right_orth!(_transpose_tail(ψ.AR[i]; copy = true); trunc = notrunc())
    compR = fuse(domain(ARtt)) ⊖ only(codomain(ARtt))
    dim(compR) == 0 && return nothing
    T = promote_type(scalartype(ψ), scalartype(H[i]))
    combiner = _get_combiner(T, left_virtualspace(ψ.AR[i]), left_virtualspace(H[i]))
    Vpert = only(only(codomain(combiner)))
    V_avail = infimum(compR, Vpert)
    dim(V_avail) == 0 && return nothing
    Vℓ, Vk = sketch_space(V_avail, alg)
    dim(Vℓ) == 0 && return nothing
    Ω = adjoint(randisometry(T, Vpert ← Vℓ))
    combiner_t = _transpose_front(combiner)
    mpo_ac = MPO_AC_Hamiltonian(combiner_t, H[i], rightenv(envs, i, ψ), alg.backend, allocator)
    Y_full = _transpose_tail(mpo_ac * ψ.AR[i])
    Y = Ω * Y_full
    B = project_complement_right!(Y, ARtt)
    if dim(Vℓ) == dim(Vk)
        _, Q_R = right_orth!(B; alg = alg.alg_orth)
    else
        _, Q_R = right_orth!(B; trunc = truncspace(Vk), alg = alg.alg_orth)
    end
    return Q_R
end

function changebonds(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand,
        envs = environments(ψ, H, ψ; alg.backend); kwargs...
    )
    # the sweeps update the environments, so they work on a copy of those of the caller
    return changebonds!(copy(ψ), H, alg, deepcopy(envs); kwargs...)
end

function changebonds!(
        ψ::InfiniteMPS, H::InfiniteMPOHamiltonian, alg::SketchedExpand,
        envs = environments(ψ, H, ψ; alg.backend);
        style::Symbol = :three_s,
        noisefactor::Real = eps(real(scalartype(ψ)))^(3 / 4),
        alg_gauge = Defaults.alg_gauge(; dynamic_tols = false),
        wrap::Bool = true
    )
    style in (:three_s, :two_site) || throw(ArgumentError("Unknown SketchedExpand style $style (expected :three_s or :two_site)"))
    allocator = default_allocator(ψ, SerialScheduler())
    L = length(ψ)

    for i in 1:L
        Q_L = style === :two_site ? _sketch_left_2site(i, ψ, H, alg, envs, allocator) : _sketch_left_3s(i, ψ, H, alg, envs, allocator)
        if !isnothing(Q_L) && dim(domain(Q_L)) > 0
            ψ.AL[i] = catdomain(ψ.AL[i], Q_L)
            AL_next = ψ.AL[i + 1]
            AL_next′ = similar(AL_next, right_virtualspace(ψ.AL[i]) ⊗ physicalspace(AL_next) ← right_virtualspace(AL_next))
            scale!(randn!(AL_next′), noisefactor)
            ψ.AL[i + 1] = TensorKit.absorb!(AL_next′, AL_next)
        end
        # for a single-site unit cell the wrap-around environment is the one that was just
        # expanded from, which is rebuilt below instead
        if i < L || (wrap && L > 1)
            transfer_leftenv!(envs, ψ, H, ψ, i + 1; alg.backend, allocator)
        end
    end
    if wrap && style === :three_s
        for i in 1:(L - 1)
            isfullrank(ψ.AL[i]; side = :left) && break
            Q_L = _sketch_left_3s(i, ψ, H, alg, envs, allocator)
            if !isnothing(Q_L) && dim(domain(Q_L)) > 0
                ψ.AL[i] = catdomain(ψ.AL[i], Q_L)
                AL_next = ψ.AL[i + 1]
                AL_next′ = similar(AL_next, right_virtualspace(ψ.AL[i]) ⊗ physicalspace(AL_next) ← right_virtualspace(AL_next))
                scale!(randn!(AL_next′), noisefactor)
                ψ.AL[i + 1] = TensorKit.absorb!(AL_next′, AL_next)
            end
            transfer_leftenv!(envs, ψ, H, ψ, i + 1; alg.backend, allocator)
        end
    end
    _regauge_from_sweep!(ψ, ψ.AL, :LR, alg_gauge)
    envs = environments(ψ, H, ψ; alg.backend, storage = environment_storage(envs))

    for i in reverse(1:L)
        Q_R = style === :two_site ? _sketch_right_2site(i, ψ, H, alg, envs, allocator) : _sketch_right_3s(i, ψ, H, alg, envs, allocator)
        if !isnothing(Q_R) && dim(codomain(Q_R)) > 0
            ψ.AR[i] = _transpose_front(catcodomain(_transpose_tail(ψ.AR[i]), Q_R))
            AR_prev = ψ.AR[i - 1]
            AR_prev′ = similar(AR_prev, left_virtualspace(AR_prev) ⊗ physicalspace(AR_prev) ← left_virtualspace(ψ.AR[i]))
            scale!(randn!(AR_prev′), noisefactor)
            ψ.AR[i - 1] = TensorKit.absorb!(AR_prev′, AR_prev)
        end
        if i > 1 || (wrap && L > 1)
            transfer_rightenv!(envs, ψ, H, ψ, i - 1; alg.backend, allocator)
        end
    end
    if wrap && style === :three_s
        for i in reverse(2:L)
            isfullrank(ψ.AR[i]; side = :right) && break
            Q_R = _sketch_right_3s(i, ψ, H, alg, envs, allocator)
            if !isnothing(Q_R) && dim(codomain(Q_R)) > 0
                ψ.AR[i] = _transpose_front(catcodomain(_transpose_tail(ψ.AR[i]), Q_R))
                AR_prev = ψ.AR[i - 1]
                AR_prev′ = similar(AR_prev, left_virtualspace(AR_prev) ⊗ physicalspace(AR_prev) ← left_virtualspace(ψ.AR[i]))
                scale!(randn!(AR_prev′), noisefactor)
                ψ.AR[i - 1] = TensorKit.absorb!(AR_prev′, AR_prev)
            end
            transfer_rightenv!(envs, ψ, H, ψ, i - 1; alg.backend, allocator)
        end
    end
    _regauge_from_sweep!(ψ, ψ.AR, :RL, alg_gauge)
    envs = environments(ψ, H, ψ; alg.backend, storage = environment_storage(envs))

    return ψ, envs
end
