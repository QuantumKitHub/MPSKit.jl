"""
$(TYPEDEF)

Generalization of the Euler approximation of the operator exponential for MPOs.

# Fields

$(TYPEDFIELDS)

# See also

Used as the `algorithm` argument of [`make_time_mpo`](@ref).

# References

* [Zaletel et al. Phys. Rev. B 91 (2015)](@cite zaletel2015)
* [Paeckel et al. Ann. of Phys. 411 (2019)](@cite paeckel2019)
"""
@kwdef struct WII <: Algorithm
    "tolerance of the Arnoldi exponentiation used to build each local block"
    tol::Float64 = Defaults.tol
    "maximal number of iterations of that exponentiation"
    maxiter::Int = Defaults.maxiter
end

Base.@constprop :aggressive function make_time_mpo(
        H::InfiniteMPOHamiltonian, dt::Number, alg::WII;
        imaginary_evolution::Bool = false
    )
    exp_alg = Arnoldi(; alg.tol, alg.maxiter)
    return if imaginary_evolution
        _make_time_mpo(H, -dt, exp_alg)
    else
        _make_time_mpo(H, -im * dt, exp_alg)
    end
end

function _make_time_mpo(H::InfiniteMPOHamiltonian, δ::Number, exp_alg)
    T = δ isa Real ? scalartype(H) : complex(scalartype(H))
    δT = convert(T, δ)
    O = tmap(parent(parent(H)); scheduler = Defaults.scheduler[]) do W
        return _make_time_mpo(W, δT, exp_alg)
    end
    return InfiniteMPO(PeriodicArray(O))
end

function _make_time_mpo(W::JordanMPOTensor, δ::Number, exp_alg)
    T = δ isa Real ? scalartype(W) : complex(scalartype(W))
    return _make_time_mpo_site(W, convert(T, δ), exp_alg)
end

@inline function _split_sqrt(δ::Real)
    s = sqrt(abs(δ))
    return s, copysign(s, δ)
end
@inline function _split_sqrt(δ::Complex)
    s = sqrt(δ)
    return s, s
end

function _make_time_mpo_site(W::JordanMPOTensor, δ::T, exp_alg) where {T <: Number}
    # Allocate output
    Vₗ = left_virtualspace(W)[1:(end - 1)]
    Vᵣ = right_virtualspace(W)[1:(end - 1)]
    P = physicalspace(W)
    O = similar(W, similarstoragetype(storagetype(W), T), Vₗ ⊗ P ← P ⊗ Vᵣ)

    # fill onsite first: treated exactly
    expD = exp!(scale(only(W.D), δ))
    O[1, 1, 1, 1] = insertrightunit(insertleftunit(expD, 1), 3)

    # remaining entries: solve coupled (A, B, C, D) blocks first, then any remaining A, B, or C
    D = W[1, 1, 1, end]
    α, β = _split_sqrt(δ)
    rows = 2:(size(W, 1) - 1)
    cols = 2:(size(W, 4) - 1)
    Cs = [W[1, 1, 1, k] for k in cols]
    c_nzs = [!iszero(C) for C in Cs]
    b_done = falses(length(rows))
    c_done = falses(length(cols))

    for (ij, j) in enumerate(rows)
        B = W[j, 1, 1, end]
        b_nz = !iszero(B)
        for (ik, k) in enumerate(cols)
            A = W[j, 1, 1, k]
            if b_nz && c_nzs[ik]
                yᴬ, yᴮ, yᶜ, _, converged =
                    wii_solve_block!(W, A, B, Cs[ik], D, δ, α, β, exp_alg)
                O[j, 1, 1, k] = yᴬ
                if !b_done[ij]
                    O[j, 1, 1, 1] = yᴮ
                    b_done[ij] = converged
                end
                if !c_done[ik]
                    O[1, 1, 1, k] = yᶜ
                    c_done[ik] = converged
                end
            elseif !iszero(A)
                O[j, 1, 1, k], _ = wii_solve_single!(W, A, D, δ, one(T), exp_alg)
            end
        end
        if b_nz && !b_done[ij]
            O[j, 1, 1, 1], _ = wii_solve_single!(W, B, D, δ, β, exp_alg)
        end
    end
    for (ik, k) in enumerate(cols)
        if c_nzs[ik] && !c_done[ik]
            O[1, 1, 1, k], _ = wii_solve_single!(W, Cs[ik], D, δ, α, exp_alg)
        end
    end

    return O
end

function wii_solve_block!(
        W, A, B, C, D, δ::T, α::T, β::T, exp_alg
    ) where {T <: Number}
    init = (zero(A), zero(B), zero(C), isometry(storagetype(D), space(D)))
    op = WIIStep(A, B, C, D, δ, α, β)
    (yᴬ, yᴮ, yᶜ, yᴰ), convhist = exponentiate(op, one(real(scalartype(W))), init, exp_alg)
    converged = convhist.converged > 0
    converged || @warn "failed to exponentiate $(convhist.normres)"
    return yᴬ, yᴮ, yᶜ, yᴰ, converged
end

function wii_solve_single!(
        W, M, D, δ::T, scale::T, exp_alg
    ) where {T <: Number}
    init = (zero(M), isometry(storagetype(D), space(D)))
    op = WIISingleStep(M, D, δ, scale)
    (yᴹ, yᴰ), convhist = exponentiate(op, one(real(scalartype(W))), init, exp_alg)
    convhist.converged == 0 && @warn "failed to exponentiate $(convhist.normres)"
    return yᴹ, yᴰ
end

# Replaces the `do`-block closure passed to `exponentiate`.
struct WIIStep{HA, HB, HC, HD, T <: Number}
    A::HA  # interior  / propagation block
    B::HB  # right boundary / operator end
    C::HC  # left boundary  / operator start
    D::HD  # onsite / diagonal
    δ::T
    α::T
    β::T
end

function (op::WIIStep)((xᴬ, xᴮ, xᶜ, xᴰ))
    δ, α, β = op.δ, op.α, op.β

    @plansor yᴰ[-1 -2; -3 -4] := δ * xᴰ[-1 1; -3 -4] *
        op.D[2 3; 1 4] * τ[-2 4; 2 3]

    @plansor yᶜ[-1 -2; -3 -4] := δ * xᶜ[-1 1; -3 -4] *
        op.D[2 3; 1 4] * τ[-2 4; 2 3] +
        α * xᴰ[1 2; -3 4] * op.C[-1 -2; 3 -4] * τ[3 4; 1 2]

    @plansor yᴮ[-1 -2; -3 -4] := δ * xᴮ[-1 1; -3 -4] *
        op.D[2 3; 1 4] * τ[-2 4; 2 3] +
        β * xᴰ[1 2; -3 4] * op.B[-1 -2; 3 -4] * τ[3 4; 1 2]

    @plansor yᴬ[-1 -2; -3 -4] := (
        δ * xᴬ[-1 1; -3 -4] * op.D[2 3; 1 4] * τ[-2 4; 2 3] +
            xᴰ[1 2; -3 4] * op.A[-1 -2; 3 -4] * τ[3 4; 1 2]
    ) + (
        β * xᶜ[1 2; -3 -4] * op.B[-1 -2; 3 4] * τ[3 4; 1 2]
    ) + (α * xᴮ[-1 4; -3 3] * op.C[2 -2; 1 -4] * τ[3 4; 1 2])

    return yᴬ, yᴮ, yᶜ, yᴰ
end

struct WIISingleStep{HM, HD, T <: Number}
    M::HM  # B, C, or uncoupled A block
    D::HD  # onsite / diagonal
    δ::T
    scale::T
end

function (op::WIISingleStep)((xᴹ, xᴰ))
    @plansor yᴰ[-1 -2; -3 -4] := op.δ * xᴰ[-1 1; -3 -4] *
        op.D[2 3; 1 4] * τ[-2 4; 2 3]

    @plansor yᴹ[-1 -2; -3 -4] := op.δ * xᴹ[-1 1; -3 -4] *
        op.D[2 3; 1 4] * τ[-2 4; 2 3] +
        op.scale * xᴰ[1 2; -3 4] * op.M[-1 -2; 3 -4] * τ[3 4; 1 2]

    return yᴹ, yᴰ
end

# Hack to treat FiniteMPOhamiltonians as Infinite
Base.@constprop :aggressive function make_time_mpo(
        H::FiniteMPOHamiltonian, dt::Number, alg::WII;
        imaginary_evolution::Bool = false
    )
    H′ = copy(parent(H))

    V_left = left_virtualspace(H[1])
    V_left′ = ⊞(V_left, leftunitspace(V_left), leftunitspace(V_left))
    H′[1] = similar(H[1], V_left′ ⊗ space(H[1], 2) ← domain(H[1]))
    for (I, v) in nonzero_pairs(H[1])
        H′[1][I] = v
    end

    V_right = right_virtualspace(H[end])
    V_right′ = ⊞(rightunitspace(V_right), rightunitspace(V_right), V_right)
    H′[end] = similar(H[end], codomain(H[end]) ← space(H[end], 3)' ⊗ V_right′)
    for (I, v) in nonzero_pairs(H[end])
        H′[end][I[1], 1, 1, end] = v
    end

    H′[1][end, 1, 1, end] = H′[1][1, 1, 1, 1]
    H′[end][1, 1, 1, 1] = H′[end][end, 1, 1, end]

    mpo = make_time_mpo(InfiniteMPOHamiltonian(H′), dt, alg; imaginary_evolution)

    # Impose boundary conditions
    mpo_fin = open_boundary_conditions(mpo, length(H))
    return remove_orphans!(mpo_fin; alg.tol)
end
