# Planar stuff
# ----------------------------
module TestSetup

# imports
using MPSKit
using MPSKit: JordanMPOTensor
using TensorKit
using TensorKit: PlanarTrivial, ℙ, BraidingTensor
using BlockTensorKit
using LinearAlgebra: Diagonal
using Combinatorics: permutations
using TensorKitTensors.SpinOperators: S_x, S_y, S_z, S_x_S_x, S_y_S_y, S_z_S_z, S_exchange, S_plus_S_min, S_min_S_plus
using TensorKitTensors.FermionOperators: f_plus_f_min, f_min_f_plus, f_plus_f_plus, f_min_f_min, f_num, f_hopping
using Random: shuffle
using Test: @test, @test_throws

# exports
export S_x, S_y, S_z
export S_x_S_x, S_y_S_y, S_z_S_z
export f_plus_f_min, f_min_f_plus, f_num, f_hopping
export force_planar
export symm_mul_mpo
export transverse_field_ising, heisenberg_XXX, bilinear_biquadratic_model, XY_model, kitaev_model
export long_range_ising, long_range_ising_infinite, three_site_ising, long_range_heisenberg
export classical_ising_tensors, classical_ising, sixvertex
export bad_initial_state
export SCHEDULERS, with_scheduler
export PSPACES_TRIPLE, VSPACES_TRIPLE
export MPS_TEST_SPACES
export perm_mpo, product_mps
export test_miniter

# using TensorOperations

# Threading
# ---------
# The scheduler decides which allocator serves the scratch space of a local update - a buffer when a
# single task owns it, a shared manual allocator otherwise - so an algorithm that spawns should give
# the same answer under either. `MPSKit.Defaults.scheduler` is a `Ref` rather than a `ScopedValue`,
# hence the explicit save/restore; it is process-global, so the `finally` matters.
const SCHEDULERS = ("serial" => MPSKit.SerialScheduler(), "dynamic" => MPSKit.DynamicScheduler())

function with_scheduler(f, scheduler)
    old = MPSKit.Defaults.scheduler[]
    try
        MPSKit.Defaults.scheduler[] = scheduler
        return f()
    finally
        MPSKit.Defaults.scheduler[] = old
    end
end

# Representative sector-type triple (no symmetry / abelian / non-abelian) shared by tests
# that sweep over sector types, so the (large) generic testset body they wrap is only
# compiled once per sectortype across the whole suite instead of once per call site.
const PSPACES_TRIPLE = (ℙ^4, Rep[U₁](0 => 2), Rep[SU₂](1 => 1))
const VSPACES_TRIPLE = (ℙ^10, Rep[U₁]((0 => 20)), Rep[SU₂](1 // 2 => 10, 3 // 2 => 5, 5 // 2 => 1))

# (virtual space, physical space, scalar type) pairs shared by the MPS-state tests.
const MPS_TEST_SPACES = (
    (ℙ^10, ℙ^2, ComplexF64),
    (Rep[U₁](1 => 3), Rep[U₁](0 => 1), ComplexF64),
)

force_planar(x::Number) = x

force_planar(c::Sector) = PlanarTrivial() ⊠ c

# convert spaces
force_planar(V::Union{CartesianSpace, ComplexSpace}) = ℙ^dim(V)
function force_planar(V::GradedSpace)
    return Vect[PlanarTrivial ⊠ sectortype(V)](force_planar(c) => dim(V, c) for c in sectors(V))
end
force_planar(V::SumSpace) = SumSpace(map(force_planar, V.spaces))
force_planar(V::ProductSpace) = ProductSpace(map(force_planar, V.spaces))
force_planar(V::HomSpace) = force_planar(codomain(V)) ← force_planar(domain(V))

# convert tensors
function force_planar(tsrc::AbstractTensorMap)
    V′ = force_planar(space(tsrc))
    tdst = similar(tsrc, V′)
    for (c, b) in blocks(tsrc)
        c′ = force_planar(c)
        copyto!(block(tdst, c′), b)
    end
    return tdst
end
function force_planar(tsrc::TensorMap)
    return TensorMap{eltype(tsrc)}(copy(tsrc.data), force_planar(space(tsrc)))
end
function force_planar(x::BraidingTensor)
    return BraidingTensor{scalartype(x)}(force_planar(space(x)))
end
function force_planar(x::BlockTensorMap)
    data = map(force_planar, x.data)
    return BlockTensorMap{eltype(data)}(data, force_planar(space(x)))
end
function force_planar(x::SparseBlockTensorMap)
    data = Dict(I => force_planar(v) for (I, v) in pairs(x.data))
    return SparseBlockTensorMap{valtype(data)}(data, force_planar(space(x)))
end
function force_planar(W::JordanMPOTensor)
    return JordanMPOTensor(force_planar(W.tensors), copy(W.scalars))
end
force_planar(mpo::MPOHamiltonian) = MPOHamiltonian(map(force_planar, parent(mpo)))
force_planar(mpo::MPO) = MPO(map(force_planar, parent(mpo)))

# sum of all permutations: {Os...}
function symm_mul_mpo(Os::MPSKit.MPOTensor...)
    N! = factorial(length(Os))
    return sum(permutations(Os)) do os
        return foldl(MPSKit.fuse_mul_mpo, os)
    end / N!
end

# Toy models
# ----------------------------

function transverse_field_ising(
        T::Type{<:Number} = ComplexF64, sym::Type{<:Sector} = Trivial;
        g = 1.0, L = Inf
    )
    X = S_x(T, sym; spin = 1 // 2) * 2
    ZZ = S_z_S_z(T, sym; spin = 1 // 2) * 4

    if L == Inf
        lattice = PeriodicArray([space(X, 1)])
        H₁ = InfiniteMPOHamiltonian(lattice, i => -g * X for i in 1:1)
        H₂ = InfiniteMPOHamiltonian(lattice, (i, i + 1) => -ZZ for i in 1:1)
    else
        lattice = fill(space(X, 1), L)
        H₁ = FiniteMPOHamiltonian(lattice, i => -g * X for i in 1:L)
        H₂ = FiniteMPOHamiltonian(lattice, (i, i + 1) => -ZZ for i in 1:(L - 1))
    end
    return H₁ + H₂
end

function heisenberg_XXX(
        T::Type{<:Number} = ComplexF64, sym::Type{<:Sector} = Trivial;
        spin = 1, L = Inf
    )
    h = S_exchange(ComplexF64, sym; spin)

    if L == Inf
        lattice = PeriodicArray([space(h, 1)])
        return InfiniteMPOHamiltonian(lattice, (i, i + 1) => h for i in 1:1)
    else
        lattice = fill(space(h, 1), L)
        return FiniteMPOHamiltonian(lattice, (i, i + 1) => h for i in 1:(L - 1))
    end
end

function XY_model(
        T::Type{<:Number} = ComplexF64, sym::Type{<:Sector} = Trivial;
        g = 1 / 2, L = Inf
    )
    spin = 1 // 2
    h = S_plus_S_min(T, sym; spin) + S_min_S_plus(T, sym; spin)
    Z = S_z(T, sym; spin)

    if L == Inf
        lattice = PeriodicArray([space(h, 1)])
        H = InfiniteMPOHamiltonian(lattice, (i, i + 1) => -h for i in 1:1)
        iszero(g) && return H
        return H + g * InfiniteMPOHamiltonian(lattice, (i,) => -Z for i in 1:1)
    else
        lattice = fill(space(h, 1), L)
        H = FiniteMPOHamiltonian(lattice, (i, i + 1) => -h for i in 1:(L - 1))
        iszero(g) && return H
        return H + g * FiniteMPOHamiltonian(lattice, (i,) => -Z for i in 1:L)
    end
end

function bilinear_biquadratic_model(
        T::Type{<:Number} = ComplexF64, sym::Type{<:Sector} = Trivial;
        θ = atan(1 / 3), L = Inf
    )
    h1 = S_exchange(T, sym; spin = 1)
    h2 = h1^2
    h = cos(θ) * h1 + sin(θ) * h2
    if L == Inf
        lattice = PeriodicArray([space(h2, 1)])
        return InfiniteMPOHamiltonian(lattice, (i, i + 1) => h for i in 1:1)
    else
        lattice = fill(space(h2, 1), L)
        return FiniteMPOHamiltonian(lattice, (i, i + 1) => h for i in 1:(L - 1))
    end
end

function kitaev_model(
        T::Type{<:Number} = ComplexF64, sym::Type{<:Sector} = Trivial;
        t = 1.0, mu = 1.0, Delta = 1.0, L = Inf
    )
    TB = scale!(f_hopping(T, sym), -t / 2)                               # tight-binding term
    SC = scale!(f_min_f_min(T, sym) - f_plus_f_plus(T, sym), Delta / 2)  # superconducting term
    CP = scale!(f_num(T, sym), -mu)                                      # chemical potential term

    if L == Inf
        lattice = PeriodicArray([space(TB, 1)])
        return InfiniteMPOHamiltonian(lattice, (1, 2) => TB + SC, (1,) => CP)
    else
        lattice = fill(space(TB, 1), L)
        onsite_terms = ((i,) => CP for i in 1:L)
        twosite_terms = ((i, i + 1) => TB + SC for i in 1:(L - 1))
        terms = Iterators.flatten((twosite_terms, onsite_terms))
        return FiniteMPOHamiltonian(lattice, terms)
    end
end

function long_range_ising(
        T::Type{<:Number} = Float64, sym::Type{<:Sector} = Trivial; g = 4.0, L = 4
    )
    X = S_x(T, sym; spin = 1 // 2) * 2
    ZZ = S_z_S_z(T, sym; spin = 1 // 2) * 4
    lattice = fill(space(X, 1), L)
    return FiniteMPOHamiltonian(lattice, ((i,) => -g * X for i in 1:L)..., (1, L) => -ZZ)
end
function long_range_ising_infinite(
        T::Type{<:Number} = Float64, sym::Type{<:Sector} = Trivial; g = 4.0, L = 3
    )
    X = S_x(T, sym; spin = 1 // 2) * 2
    ZZ = S_z_S_z(T, sym; spin = 1 // 2) * 4
    lattice = PeriodicArray(fill(space(X, 1), L))
    return InfiniteMPOHamiltonian(lattice, ((i,) => -g * X for i in 1:L)..., (1, L) => -ZZ)
end

# three-site terms give non-trivial A·A, C·A and A·B channels in the two-site derivatives
function three_site_ising(T::Type{<:Number} = ComplexF64; g = 2.0, L = 6)
    X = S_x(T, Trivial; spin = 1 // 2)
    return transverse_field_ising(T; g, L) + FiniteMPOHamiltonian(
        fill(space(X, 1), L), (1, 2, 5) => X ⊗ X ⊗ X, (2, 3, 6) => X ⊗ X ⊗ X, (1, 4) => X ⊗ X, (3, 6) => X ⊗ X
    )
end

# a Heisenberg chain with longer-range exchanges, which give the SU(2) MPO non-trivial continuing channels
function long_range_heisenberg(T::Type{<:Number} = ComplexF64, sym::Type{<:Sector} = SU2Irrep; L = 6)
    H = heisenberg_XXX(T, sym; spin = 1 // 2, L)
    h = S_exchange(T, sym; spin = 1 // 2)
    return H + FiniteMPOHamiltonian(fill(space(h, 1), L), (1, 3) => h, (2, 5) => h)
end

function ising_bond_tensor(β)
    J = 1.0
    K = β * J

    # Boltzmann weights
    t = ComplexF64[exp(K) exp(-K); exp(-K) exp(K)]
    r = eigen(t)
    nt = r.vectors * sqrt(Diagonal(r.values)) * r.vectors
    return nt
end

function classical_ising_tensors(beta)
    nt = ising_bond_tensor(beta)
    J = 1.0

    # local partition function tensor
    δbulk = zeros(ComplexF64, (2, 2, 2, 2))
    δbulk[1, 1, 1, 1] = 1
    δbulk[2, 2, 2, 2] = 1
    @tensor obulk[-1 -2; -3 -4] := δbulk[1 2; 3 4] * nt[-1; 1] * nt[-2; 2] * nt[-3; 3] *
        nt[-4; 4]

    # magnetization tensor
    M = copy(δbulk)
    M[2, 2, 2, 2] *= -1
    @tensor m[-1 -2; -3 -4] := M[1 2; 3 4] * nt[-1; 1] * nt[-2; 2] * nt[-3; 3] * nt[-4; 4]

    # bond interaction tensor and energy-per-site tensor
    e = ComplexF64[-J J; J -J] .* nt
    @tensor e_hor[-1 -2; -3 -4] :=
        δbulk[1 2; 3 4] * nt[-1; 1] * nt[-2; 2] * nt[-3; 3] * e[-4; 4]
    @tensor e_vert[-1 -2; -3 -4] :=
        δbulk[1 2; 3 4] * nt[-1; 1] * nt[-2; 2] * e[-3; 3] * nt[-4; 4]
    e = e_hor + e_vert

    # fixed tensor map space for all three
    TMS = ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2

    return TensorMap(obulk, TMS), TensorMap(m, TMS), TensorMap(e, TMS)
end

function classical_ising(; β = log(1 + sqrt(2)) / 2, L = Inf)
    Obulk, _, _ = classical_ising_tensors(β)

    L == Inf && return InfiniteMPO([Obulk])

    nt = ising_bond_tensor(β)
    δleft = zeros(ComplexF64, (1, 2, 2, 2))
    δleft[1, 1, 1, 1] = 1
    δleft[1, 2, 2, 2] = 1
    @tensor oleft[-1 -2; -3 -4] := δleft[-1 1; 2 3] * nt[-2; 1] * nt[-3; 2] * nt[-4; 3]
    Oleft = TensorMap(oleft, ℂ^1 * ℂ^2, ℂ^2 * ℂ^2)

    δright = zeros(ComplexF64, (2, 2, 2, 1))
    δright[1, 1, 1, 1] = 1
    δright[2, 2, 2, 1] = 1
    @tensor oright[-1 -2; -3 -4] := δright[1 2; 3 -4] * nt[-1; 1] * nt[-2; 2] * nt[-3; 3]
    Oright = TensorMap(oright, ℂ^2 * ℂ^2, ℂ^2 * ℂ^1)

    return FiniteMPO([Oleft, fill(Obulk, L - 2)..., Oright])
end

function sixvertex(; a = 1.0, b = 1.0, c = 1.0)
    d = ComplexF64[
        a 0 0 0
        0 c b 0
        0 b c 0
        0 0 0 a
    ]
    return InfiniteMPO([TensorMap(d, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)])
end

# Functions for testing DMRG3S
function distinct_bitstrings(n::Int, n_up::Int, n_states::Int)
    trivial_state = vcat(ones(Int, n_up), zeros(Int, n - n_up))
    results = Set{Vector{Int}}()
    while length(results) < n_states
        push!(results, shuffle(trivial_state))
    end
    return collect(results)
end

function bad_initial_state(H, L; T = ComplexF64, n_states = 20, n_fixed = 3)
    physd = U1Space(-1 // 2 => 1, 1 // 2 => 1)
    n_free = L - n_fixed
    n_up = (n_free - n_fixed) ÷ 2  # 7 of 17 up, so the fixed +3/2 tail nets to Sz_total = 0

    configs = distinct_bitstrings(n_free, n_up, n_states)

    return sum(configs) do bits
        charges = [b == 1 ? 1 // 2 : -1 // 2 for b in bits]
        append!(charges, fill(1 // 2, n_fixed))  # the 3 fixed, all-up sites

        q = cumsum(charges)
        @assert q[end] == 0 "configuration doesn't land in the Sz_total = 0 sector"
        Vs = [U1Space(qi => 1) for qi in q[1:(end - 1)]]  # L-1 internal bonds only;

        return normalize!(FiniteMPS(T, fill(physd, L), Vs))
    end
end

# function for testing miniter field in iterative solvers
function test_miniter(solve, x₀, alg; miniter = 5)
    x, = solve(x₀, alg)

    # restart from a converged result, with miniter = 1 by default
    _, _, info = solve(x, alg)
    @test info.converged
    @test info.numiter == 1

    _, _, info = solve(x, MPSKit.setproperties(alg; miniter))
    @test info.converged
    @test info.numiter == miniter

    @test_throws ArgumentError solve(x, MPSKit.setproperties(alg; miniter = 3, maxiter = 2))
    return nothing
end

# functions for multiline tests
# bond-dim-1 permutation MPO with O|p⟩ = |π[p]⟩
function perm_mpo(perm)
    d = length(perm)
    P, V = ℂ^d, ℂ^1
    t = zeros(ComplexF64, 1, d, d, 1)
    for pin in 1:d
        t[1, perm[pin], pin, 1] = 1.0
    end
    return InfiniteMPO([TensorMap(t, V ⊗ P ← P ⊗ V)])
end
function product_mps(k)
    d = 3
    P, V = ℂ^d, ℂ^1
    a = zeros(ComplexF64, 1, d, 1)
    a[1, k, 1] = 1.0
    return InfiniteMPS([TensorMap(a, V ⊗ P ← V)])
end

end
