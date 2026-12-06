println("
--------------------------------------------
|   InfiniteMPOHamiltonian environments    |
--------------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using MPSKit: transfer_left, transfer_right, transfer_left!, transfer_right!,
    TransferMatrix, isidentitylevel, isemptylevel, regularize, l_LL, r_LL, l_RR, r_RR,
    left_cyclethrough!, right_cyclethrough!, recalculate!, BufferAllocator, ManualAllocator, DefaultAllocator
using MPSKit.KrylovKit: linsolve
using TensorKit
using TensorKit: BraidingTensor
using VectorInterface: zerovector!, One, Zero
using TensorKitTensors.HubbardOperators: e_hopping, ud_num
using TensorKitTensors.SpinOperators: S_exchange

const FU1SU2 = FermionParity ⊠ U1Irrep ⊠ SU2Irrep

# SU(2)-symmetric Hubbard model at half filling, with next-nearest neighbour hopping to have
# identity strings in the bulk of the MPO
function hubbard_hamiltonian(; L = 2, t = 1.0, t2 = 0.3, U = 4.0)
    hop = e_hopping(Float64, U1Irrep, SU2Irrep)
    nud = ud_num(Float64, U1Irrep, SU2Irrep)
    pspaces = fill(space(nud, 1), L)
    H = InfiniteMPOHamiltonian(
        pspaces,
        ((i, i + 1) => -t * hop for i in 1:L)...,
        ((i, i + 2) => -t2 * hop for i in 1:L)...,
        ((i,) => U * nud for i in 1:L)...
    )
    return MPSKit.add_physical_charge(H, fill(FU1SU2(1, 1, 0), L))
end

# all sectors, or only those of one of the two classes `isodd(n + 2s) == class`
function hubbard_virtualspace(d = 1, class = nothing)
    return Vect[FU1SU2](
        (
            FU1SU2(isodd(n), n, s) => d for n in -2:2 for s in (0, 1 // 2, 1)
                if isnothing(class) || isodd(n + Int(2s)) == class
        )...
    )
end

# Every physical sector flips the parity of `n + 2s`, such that the two classes have to alternate
# along the bonds of a two-site unit cell in order to obtain an injective MPS (without which the
# environments are not unique)
function hubbard_virtualspaces(L, d)
    L == 1 && return [hubbard_virtualspace(d)]
    return [hubbard_virtualspace(d, isodd(i)) for i in 1:L]
end

# SU(2) Heisenberg model with additional identity strings of weight ≠ 1, as a bosonic check
function heisenberg_hamiltonian(; L = 2)
    P = Rep[SU₂](1 // 2 => 1)
    SS = S_exchange(ComplexF64, SU2Irrep)
    return InfiniteMPOHamiltonian(
        fill(P, L), ((i, i + 1) => SS for i in 1:L)..., ((i, i + 2) => 0.3 * SS for i in 1:L)...
    )
end

# reference implementation: the original, slicing-based environment updates
function ref_left_cyclethrough!(index, GL, below, H, above = below)
    leftinds = 1:index
    for site in eachindex(GL)
        GL[site + 1][index] = GL[site][leftinds] * TransferMatrix(
            above.AL[site], H[site][leftinds, 1, 1, index], below.AL[site]
        )
    end
    return GL
end
function ref_right_cyclethrough!(index, GR, below, H, above = below)
    for site in reverse(eachindex(GR))
        rightinds = index:length(GR[site])
        GR[site - 1][index] = TransferMatrix(
            above.AR[site], H[site][index, 1, 1, rightinds], below.AR[site]
        ) * GR[site][rightinds]
    end
    return GR
end
function ref_recalculate!(envs, ψ, H, alg)
    L = length(H)
    GLs, GRs = envs.GLs, envs.GRs
    vsize = length(first(GLs))
    (L > 1) && ref_left_cyclethrough!(1, GLs, ψ, H)
    for i in 2:vsize
        prev = copy(GLs[1][i])
        zerovector!(GLs[1][i])
        ref_left_cyclethrough!(i, GLs, ψ, H)
        if isidentitylevel(H, i)
            T = regularize(TransferMatrix(ψ.AL, ψ.AL), l_LL(ψ), r_LL(ψ))
            GLs[1][i], = linsolve(flip(T), GLs[1][i], prev, alg, 1, -1)
            (L > 1) && ref_left_cyclethrough!(i, GLs, ψ, H)
            for site in 1:L
                @plansor GLs[site][i][-1 -2; -3] -= GLs[site][i][1 -2; 2] *
                    r_LL(ψ, site - 1)[2; 1] * l_LL(ψ, site)[-1; -3]
            end
        else
            if !isemptylevel(H, i)
                T = TransferMatrix(ψ.AL, map(h -> h[i, 1, 1, i], H[:]), ψ.AL)
                GLs[1][i], = linsolve(flip(T), GLs[1][i], prev, alg, 1, -1)
            end
            (L > 1) && ref_left_cyclethrough!(i, GLs, ψ, H)
        end
    end
    (L > 1) && ref_right_cyclethrough!(vsize, GRs, ψ, H)
    for i in (vsize - 1):-1:1
        prev = copy(GRs[end][i])
        zerovector!(GRs[end][i])
        ref_right_cyclethrough!(i, GRs, ψ, H)
        if isidentitylevel(H, i)
            T = regularize(TransferMatrix(ψ.AR, ψ.AR), l_RR(ψ), r_RR(ψ))
            GRs[end][i], = linsolve(T, GRs[end][i], prev, alg, 1, -1)
            (L > 1) && ref_right_cyclethrough!(i, GRs, ψ, H)
            for site in 1:L
                @plansor GRs[site][i][-1 -2; -3] -= GRs[site][i][1 -2; 2] *
                    l_RR(ψ, site + 1)[2; 1] * r_RR(ψ, site)[-1; -3]
            end
        else
            if !isemptylevel(H, i)
                T = TransferMatrix(ψ.AR, map(h -> h[i, 1, 1, i], H[:]), ψ.AR)
                GRs[end][i], = linsolve(T, GRs[end][i], prev, alg, 1, -1)
            end
            (L > 1) && ref_right_cyclethrough!(i, GRs, ψ, H)
        end
    end
    return envs
end

function env_distance(A, B)
    return maximum(eachindex(A)) do site
        maximum(j -> norm(A[site][j] - B[site][j]) / max(1, norm(B[site][j])), eachindex(A[site]))
    end
end

@testset "in-place transfers (fermionic)" begin
    V = hubbard_virtualspace(1)
    P = physicalspace(hubbard_hamiltonian(), 1)
    W = Vect[FU1SU2](FU1SU2(1, 1, 1 // 2) => 1, FU1SU2(0, 0, 0) => 1)
    A = randn(ComplexF64, V ⊗ P ← V)
    Ab = randn(ComplexF64, V ⊗ P ← V)
    O = randn(ComplexF64, W ⊗ P ← P ⊗ W)
    τ = BraidingTensor{ComplexF64}(P, W) # W ⊗ P ← P ⊗ W
    α, β = 0.7 - 0.2im, 1.3 + 0.4im

    xL = randn(ComplexF64, V ⊗ W' ← V)
    xR = randn(ComplexF64, V ⊗ W ← V)
    for (middle, ref) in ((O, O), (τ, TensorMap(τ)), (nothing, nothing))
        yL = transfer_left(xL, ref, A, Ab)
        y = randn(ComplexF64, space(yL))
        y0 = copy(y)
        @test transfer_left!(y, xL, middle, A, Ab, α, β) ≈ β * y0 + α * yL
        @test transfer_left!(y, xL, middle, A, Ab, 1, 0) ≈ yL
        @test space(yL) == MPSKit._transfer_left_space(space(xL), middle, A, Ab)

        yR = transfer_right(xR, ref, A, Ab)
        y = randn(ComplexF64, space(yR))
        y0 = copy(y)
        @test transfer_right!(y, xR, middle, A, Ab, α, β) ≈ β * y0 + α * yR
        @test transfer_right!(y, xR, middle, A, Ab, 1, 0) ≈ yR
        # `β = 0` never reads the destination
        fill!(y.data, NaN)
        @test transfer_right!(y, xR, middle, A, Ab, One(), Zero()) ≈ yR
        y = similar(yL)
        fill!(y.data, NaN)
        @test transfer_left!(y, xL, middle, A, Ab, One(), Zero()) ≈ yL
        @test space(yR) == MPSKit._transfer_right_space(space(xR), middle, A, Ab)
    end

    # bond tensors
    v = randn(ComplexF64, V ← V)
    for (f, f!, sp) in (
            (transfer_left, transfer_left!, MPSKit._transfer_left_space),
            (transfer_right, transfer_right!, MPSKit._transfer_right_space),
        )
        yref = f(v, A, Ab)
        y = randn(ComplexF64, space(yref))
        y0 = copy(y)
        @test f!(y, v, nothing, A, Ab, α, β) ≈ β * y0 + α * yref
        @test space(yref) == sp(space(v), nothing, A, Ab)
    end

    # product transfer matrices with buffered intermediates
    As = [randn(ComplexF64, V ⊗ P ← V) for _ in 1:3]
    Os = [O, τ, O]
    for allocator in (BufferAllocator(), ManualAllocator())
        for middle in (Os, nothing)
            T = TransferMatrix(As, middle, As)
            Tb = TransferMatrix(As, middle, As; allocator)
            @test Tb * xR ≈ T * xR
            @test xL * Tb ≈ xL * T
        end
        T = TransferMatrix(As, As)
        Tb = TransferMatrix(As, As; allocator)
        @test Tb * v ≈ T * v
        @test v * Tb ≈ v * T
    end
end

# turn some of the entries between the two interior levels into scaled identities, such that
# both the cycle-throughs and the linear problems encounter scalars ≠ 1
function add_scaled_identities!(H)
    for site in 1:length(H)
        H[site][CartesianIndex(2, 1, 1, 2)] = 0.4
        H[site][CartesianIndex(3, 1, 1, 3)] = 0.3
    end
    H[1][CartesianIndex(2, 1, 1, 3)] = 0.5
    return H
end

function test_environments(H, ψ)
    envs = environments(ψ, H, ψ)
    alg = MPSKit.environment_alg(ψ, H, ψ; tol = 1.0e-12)

    # single cycle-throughs, which involve no iterative solvers
    for allocator in (DefaultAllocator(), BufferAllocator()), i in 1:length(first(envs.GLs))
        GA, GB = deepcopy(envs.GLs), deepcopy(envs.GLs)
        left_cyclethrough!(i, GA, ψ, H; allocator)
        ref_left_cyclethrough!(i, GB, ψ, H)
        @test env_distance(GA, GB) < 1.0e-12
        RA, RB = deepcopy(envs.GRs), deepcopy(envs.GRs)
        right_cyclethrough!(i, RA, ψ, H; allocator)
        ref_right_cyclethrough!(i, RB, ψ, H)
        @test env_distance(RA, RB) < 1.0e-12
    end

    # full recalculation
    envs_new = recalculate!(deepcopy(envs), ψ, H, ψ, alg)
    envs_ref = ref_recalculate!(deepcopy(envs), ψ, H, alg)
    @test env_distance(envs_new.GLs, envs_ref.GLs) < 1.0e-8
    @test env_distance(envs_new.GRs, envs_ref.GRs) < 1.0e-8
    @test expectation_value(ψ, H, envs_new) ≈ expectation_value(ψ, H, envs_ref)
    return nothing
end

@testset "InfiniteMPOHamiltonian environments (fermionic Hubbard, L = $L, scaled = $scaled)" for L in (1, 2),
        scaled in (false, true)

    H = hubbard_hamiltonian(; L)
    scaled && add_scaled_identities!(H)
    Vs = hubbard_virtualspaces(L, 2)
    ψ = InfiniteMPS([physicalspace(H, i) for i in 1:L], Vs)
    test_environments(H, ψ)
end

@testset "InfiniteMPOHamiltonian environments (SU(2) Heisenberg, L = $L)" for L in (1, 2)
    H = heisenberg_hamiltonian(; L)
    for site in 1:L
        H[site][CartesianIndex(2, 1, 1, 2)] = 0.4
    end
    Vint = Rep[SU₂](0 => 3, 1 => 3, 2 => 1)
    Vhalf = Rep[SU₂](1 // 2 => 3, 3 // 2 => 2)
    Vs = L == 1 ? [Vint ⊕ Vhalf] : [Vint, Vhalf]
    ψ = InfiniteMPS([physicalspace(H, i) for i in 1:L], Vs)
    test_environments(H, ψ)
end
