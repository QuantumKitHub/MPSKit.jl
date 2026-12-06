# Two-pass bond expansion of an `InfiniteMPS`
# -------------------------------------------
# Shared by the expansion algorithms that propose new directions site by site while sweeping
# over the unit cell: a left-to-right pass enlarges the `AL` tensors, the state is regauged, and
# a right-to-left pass enlarges the `AR` tensors. The algorithms only differ in
#   * how new directions are proposed (`propose_left(i, envs, work)`, `propose_right(i, envs,
#     work)`, which return an isometry to append to `AL[i]` (`catdomain`) or `AR[i]`
#     (`catcodomain`), or `nothing`), and
#   * which tensors besides the neighbouring `AL`/`AR` have to follow the enlarged bond, kept in
#     `work` (`nothing`, or a vector of tensors of the same spaces as the `AL`/`AR`).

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

# embed `src` in a tensor of space `V`, filling the new entries with noise of size `noisefactor`
function _pad_with_noise(src, V, noisefactor::Real)
    dst = similar(src, V)
    scale!(randn!(dst), noisefactor)
    return TensorKit.absorb!(dst, src)
end

# after `AL[i]` was enlarged: `AL[i + 1]` (and the work tensors) have to follow its new right bond
function _pad_left!(ψ::InfiniteMPS, work, i::Int, noisefactor::Real)
    AL_next = ψ.AL[i + 1]
    V = right_virtualspace(ψ.AL[i]) ⊗ physicalspace(AL_next) ← right_virtualspace(AL_next)
    ψ.AL[i + 1] = _pad_with_noise(AL_next, V, noisefactor)
    if !isnothing(work)
        work[i] = _pad_with_noise(work[i], space(ψ.AL[i]), noisefactor)
        work[i + 1] = _pad_with_noise(work[i + 1], V, noisefactor)
    end
    return ψ
end

# after `AR[i]` was enlarged: `AR[i - 1]` (and the work tensors) have to follow its new left bond
function _pad_right!(ψ::InfiniteMPS, work, i::Int, noisefactor::Real)
    AR_prev = ψ.AR[i - 1]
    V = left_virtualspace(AR_prev) ⊗ physicalspace(AR_prev) ← left_virtualspace(ψ.AR[i])
    ψ.AR[i - 1] = _pad_with_noise(AR_prev, V, noisefactor)
    if !isnothing(work)
        work[i] = _pad_with_noise(work[i], space(ψ.AR[i]), noisefactor)
        work[i - 1] = _pad_with_noise(work[i - 1], V, noisefactor)
    end
    return ψ
end

function _expand_left!(ψ, i, Q, work, noisefactor)
    (isnothing(Q) || dim(domain(Q)) == 0) && return ψ
    ψ.AL[i] = catdomain(ψ.AL[i], Q)
    return _pad_left!(ψ, work, i, noisefactor)
end
function _expand_right!(ψ, i, Q, work, noisefactor)
    (isnothing(Q) || dim(codomain(Q)) == 0) && return ψ
    ψ.AR[i] = _transpose_front(catcodomain(_transpose_tail(ψ.AR[i]), Q))
    return _pad_right!(ψ, work, i, noisefactor)
end

"""
    _two_pass_expand!(ψ, H, envs, propose_left, propose_right; make_work, kwargs...) -> ψ, envs

Expand the bonds of `ψ` in place with a left-to-right and a right-to-left pass. The environments
`envs` are updated along the sweeps, so they should be a copy of those of the caller; the
returned environments are rebuilt after the last regauging, in the storage of `envs`.

`propose_left(i, envs, work)` and `propose_right(i, envs, work)` return the directions to add at
site `i`; `make_work(ψ)` is called at the start of each pass (on the state of that moment) and
returns the `work` tensors that have to be enlarged along with the state (or `nothing`).

With `wrap`, the environment at the unit cell boundary is updated as well (if the unit cell has
more than one site: for a single site that environment is the one just expanded from), and with
`wrap_sweeps` the sweep continues around the unit cell until all tensors have full rank.
"""
function _two_pass_expand!(
        ψ::InfiniteMPS, H, envs, propose_left, propose_right;
        make_work = Returns(nothing), noisefactor::Real, alg_gauge, wrap::Bool,
        wrap_sweeps::Bool = wrap, backend, allocator
    )
    L = length(ψ)

    # left-to-right pass
    work = make_work(ψ)
    for i in 1:L
        _expand_left!(ψ, i, propose_left(i, envs, work), work, noisefactor)
        if i < L || (wrap && L > 1)
            transfer_leftenv!(envs, ψ, H, ψ, i + 1; backend, allocator)
        end
    end
    if wrap_sweeps
        for i in 1:(L - 1)
            isfullrank(ψ.AL[i]; side = :left) && break
            _expand_left!(ψ, i, propose_left(i, envs, work), work, noisefactor)
            transfer_leftenv!(envs, ψ, H, ψ, i + 1; backend, allocator)
        end
    end
    _regauge_from_sweep!(ψ, ψ.AL, :LR, alg_gauge)
    envs = environments(ψ, H, ψ; backend, storage = environment_storage(envs))

    # right-to-left pass
    work = make_work(ψ)
    for i in reverse(1:L)
        _expand_right!(ψ, i, propose_right(i, envs, work), work, noisefactor)
        if i > 1 || (wrap && L > 1)
            transfer_rightenv!(envs, ψ, H, ψ, i - 1; backend, allocator)
        end
    end
    if wrap_sweeps
        for i in reverse(2:L)
            isfullrank(ψ.AR[i]; side = :right) && break
            _expand_right!(ψ, i, propose_right(i, envs, work), work, noisefactor)
            transfer_rightenv!(envs, ψ, H, ψ, i - 1; backend, allocator)
        end
    end
    _regauge_from_sweep!(ψ, ψ.AR, :RL, alg_gauge)
    envs = environments(ψ, H, ψ; backend, storage = environment_storage(envs))

    return ψ, envs
end
