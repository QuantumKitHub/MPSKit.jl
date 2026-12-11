println("
-----------------------------
|   Changebonds tests       |
-----------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using TensorKit
using TensorKit: ℙ
using Random
using TensorKitTensors.HubbardOperators: e_hopping, ud_num
using TensorKitTensors.SpinOperators: S_exchange

spacelist = if fast_tests
    [(ℙ^4, ℙ^3)]
else
    [(ℙ^4, ℙ^3), (Rep[SU₂](1 => 1), Rep[SU₂](0 => 2, 1 => 2, 2 => 1))]
end
maxbond(ψ) = maximum(i -> dim(left_virtualspace(ψ, i)), 2:length(ψ))

@testset "MPO $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    H0 = InfiniteMPOHamiltonian(PeriodicVector(fill(pspace, 1)), (1, 2) => nn)
    Δt = 0.1
    expH = make_time_mpo(H0, Δt, WII())

    O = MPSKit.DenseMPO(expH)
    Op = periodic_boundary_conditions(O, 10)
    Op′ = changebonds(Op, SvdCut(; trunc = truncrank(5)))

    @test dim(space(Op′[5], 1)) < dim(space(Op[5], 1))
end

@testset "InfiniteMPS $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    H0 = InfiniteMPOHamiltonian(PeriodicVector(fill(pspace, 1)), (1, 2) => nn)

    # test rand_expand
    for unit_cell_size in 2:3
        H = repeat(H0, unit_cell_size)
        state = InfiniteMPS(fill(pspace, unit_cell_size), fill(Dspace, unit_cell_size))

        state_re = changebonds(
            state, RandExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
        )
        @test dot(state, state_re) ≈ 1 atol = 1.0e-8
    end
    # test optimal_expand
    for unit_cell_size in 2:3
        H = repeat(H0, unit_cell_size)
        state = InfiniteMPS(fill(pspace, unit_cell_size), fill(Dspace, unit_cell_size))

        state_oe, _ = changebonds(
            state, H, OptimalExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
        )
        @test dot(state, state_oe) ≈ 1 atol = 1.0e-8
    end
    # test VUMPSSvdCut
    for unit_cell_size in [1, 2, 3, 4]
        H = repeat(H0, unit_cell_size)
        state = InfiniteMPS(fill(pspace, unit_cell_size), fill(Dspace, unit_cell_size))

        state_vs, _ = changebonds(state, H, VUMPSSvdCut(; trunc = notrunc()))
        @test dim(left_virtualspace(state, 1)) < dim(left_virtualspace(state_vs, 1))

        state_vs_tr = changebonds(state_vs, SvdCut(; trunc = truncrank(dim(Dspace))))
        @test dim(right_virtualspace(state_vs_tr, 1)) < dim(right_virtualspace(state_vs, 1))
    end
end

@testset "FiniteMPS $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    #random nn interaction
    L = 10
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    H = FiniteMPOHamiltonian(fill(pspace, L), (i, i + 1) => nn for i in 1:(L - 1))

    state = FiniteMPS(L, pspace, Dspace)

    state_re = changebonds(
        state, RandExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
    )
    @test maxbond(state_re) > maxbond(state)
    @test dot(state, state_re) ≈ 1 atol = 1.0e-8

    state_oe, _ = changebonds(
        state, H, OptimalExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
    )
    @test maxbond(state_oe) > maxbond(state)
    @test dot(state, state_oe) ≈ 1 atol = 1.0e-8

    state_se, _ = changebonds(
        state, H,
        SketchedExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)), oversampling = 4)
    )
    @test maxbond(state_se) > maxbond(state)
    @test dot(state, state_se) ≈ 1 atol = 1.0e-8

    state_tr = changebonds(state_oe, SvdCut(; trunc = truncrank(dim(Dspace))))
    @test dim(left_virtualspace(state_tr, 5)) < dim(left_virtualspace(state_oe, 5))
end

# Regression: CBE expanders must not crash on bonds with no expansion content. A charged
# single-particle fermionic (fℤ₂-graded) state carries only one parity sector on the bonds away
# from the particle, so the projected two-site update `adjoint(NL) * AC2 * adjoint(NR)` is
# *structurally exactly zero* there. `OptimalExpand`/`RandExpand` used to `normalize!` that zero
# tensor, producing NaNs that crashed the SVD (`ArgumentError: invalid argument #4 to LAPACK
# call`); they must instead skip such bonds, leaving the state unchanged.
@testset "CBE zero-content bonds (graded)" begin
    L = 6
    H = kitaev_model(ComplexF64, Trivial; t = 1.0, mu = 0, Delta = 0, L = L)
    P = physicalspace(H)[1]
    S = typeof(P)
    Vtriv = unitspace(P)
    Vodd = S(c => dim(P, c) for c in sectors(P) if !isone(c))
    # single particle created on the last site: interior bonds carry only the even sector, so
    # the expansion content on them is exactly zero
    state = FiniteMPS(
        [isometry(ComplexF64, (k <= L ? Vtriv : Vodd) ⊗ P, (k < L ? Vtriv : Vodd)) for k in 1:L]
    )

    state_oe, _ = changebonds(state, H, OptimalExpand(; trunc = truncrank(2)))
    @test abs(dot(state, state_oe)) ≈ 1 atol = 1.0e-8

    state_re = changebonds(state, RandExpand(; trunc = truncrank(2)))
    @test abs(dot(state, state_re)) ≈ 1 atol = 1.0e-8
end

@testset "SketchedExpand U(1) rank-deficient blocks and isometricity" begin
    Random.seed!(4321)
    L = 6
    H_heis = heisenberg_XXX(ComplexF64, U1Irrep; spin = 1 // 2, L)
    P = physicalspace(H_heis, 1)
    h_ex = S_exchange(ComplexF64, U1Irrep; spin = 1 // 2)
    # Decoupled Hamiltonian leaves interior bonds with zero expansion content
    H_dec = FiniteMPOHamiltonian(fill(P, L), (1, 2) => h_ex, (5, 6) => h_ex)

    # Multi-sector U(1) state with unequal left/right complements and a product-like state
    Vs_multi = [
        U1Space(-1 // 2 => 1, 1 // 2 => 1),
        U1Space(-1 => 1, 0 => 1, 1 => 1),
        U1Space(-1 // 2 => 1, 1 // 2 => 1),
        U1Space(-1 => 1, 0 => 1, 1 => 1),
        U1Space(-1 // 2 => 1, 1 // 2 => 1),
    ]
    ψ_multi = FiniteMPS(rand, ComplexF64, fill(P, L), Vs_multi)
    Vs_neel = [U1Space((isodd(i) ? 1 // 2 : 0) => 1) for i in 1:(L - 1)]
    ψ_neel = FiniteMPS(ComplexF64, fill(P, L), Vs_neel)

    function check_isometric(ψ)
        for i in 1:length(ψ)
            AL = ψ.AL[i]
            @test AL' * AL ≈ id(only(domain(AL))) atol = 1.0e-12
            ARt = MPSKit._transpose_tail(ψ.AR[i])
            @test ARt * ARt' ≈ id(only(codomain(ARt))) atol = 1.0e-12
        end
    end

    for (ψ, H) in ((ψ_multi, H_dec), (ψ_multi, H_heis), (ψ_neel, H_heis)), oversampling in (0, 4)
        alg = SketchedExpand(; trunc = truncrank(4), oversampling)
        ψ_r, = changebonds(ψ, H, alg)
        @test norm(ψ_r) ≈ 1
        @test abs(dot(ψ, ψ_r)) ≈ 1 atol = 1.0e-8
        check_isometric(ψ_r)

        # Also exercise the :left changebond! sweep directly
        ψ_l = copy(ψ)
        envs_l = environments(ψ_l, H, ψ_l; storage = MPSKit.MemoryStorage())
        for site in length(ψ_l):-1:2
            MPSKit.changebond!(site, Val(:left), ψ_l, H, alg, envs_l)
        end
        @test norm(ψ_l) ≈ 1
        @test abs(dot(ψ, ψ_l)) ≈ 1 atol = 1.0e-8
        check_isometric(ψ_l)

        # And CBE-TDVP which alternates right/left expansion sweeps
        ψ_t, = timestep(ψ, H, 0.0, 0.05, TDVP(; alg_expand = alg, trunc = truncrank(8)))
        @test norm(ψ_t) ≈ 1
        check_isometric(ψ_t)
    end
end

# density-matrix-style MPS: each site carries two physical legs (ket ⊗ bra). The operator-free
# bond-change algorithms (`RandExpand` expansion, `SvdCut` truncation) must handle the extra
# physical leg. Operator-based expanders (`OptimalExpand`/`SketchedExpand`) make use of a
# one-sided MPO application on the first physical leg.
density_matrix_spacelist = if fast_tests
    [(ℙ^2 ⊗ (ℙ^2)', ℙ^6)]
else
    [
        (ℙ^2 ⊗ (ℙ^2)', ℙ^6),
        (Rep[SU₂](1 // 2 => 1) ⊗ Rep[SU₂](1 // 2 => 1)', Rep[SU₂](0 => 4, 1 => 3)),
    ]
end

@testset "Density-matrix FiniteMPS $(spacetype(pcomp))" for (pcomp, Dspace) in density_matrix_spacelist
    Random.seed!(2468)
    L = 8

    ψ = FiniteMPS(rand, ComplexF64, fill(pcomp, L), Dspace)
    @test numind(ψ.AC[L ÷ 2]) == 4    # two physical legs + two virtual legs

    # RandExpand grows the bond while preserving the state (norm-preserving expansion)
    ψ_re = changebonds(ψ, RandExpand(; trunc = truncrank(dim(Dspace) * 2)))
    @test numind(ψ_re.AC[L ÷ 2]) == 4
    @test abs(dot(ψ, ψ_re)) ≈ 1 atol = 1.0e-8
    @test maxbond(ψ_re) > maxbond(ψ)

    # SvdCut truncates the enlarged bond back down, leaving a normalized state
    ψ_tr = changebonds(ψ_re, SvdCut(; trunc = truncrank(dim(Dspace))))
    @test maxbond(ψ_tr) < maxbond(ψ_re)
    @test abs(dot(ψ, ψ_tr)) ≈ 1 atol = 1.0e-8

    # use random time-evolution MPO to test operator-based expanders
    pspace = pcomp[1]
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    H = FiniteMPOHamiltonian(fill(pspace, L), (i, i + 1) => nn for i in 1:(L - 1))
    beta = 0.1
    O = make_time_mpo(H, beta, TaylorCluster(; N = 2); imaginary_evolution = true)

    ψ_oe, _ = changebonds(
        ψ, O, OptimalExpand(; trunc = truncrank(dim(Dspace) * 2))
    )
    @test maxbond(ψ_oe) > maxbond(ψ)
    @test dot(ψ, ψ_oe) ≈ 1 atol = 1.0e-8

    ψ_se, _ = changebonds(
        ψ, O,
        SketchedExpand(; trunc = truncrank(dim(Dspace) * 2), oversampling = 4)
    )
    @test maxbond(ψ_se) > maxbond(ψ)
    @test dot(ψ, ψ_se) ≈ 1 atol = 1.0e-8
end

@testset "MultilineMPS $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    o = rand(ComplexF64, pspace * pspace, pspace * pspace)
    mpo = MultilineMPO(o)

    t = rand(ComplexF64, Dspace * pspace, Dspace)
    state = MultilineMPS(fill(t, 1, 1))

    state_re = changebonds(
        state, RandExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
    )
    @test dot(state, state_re) ≈ 1 atol = 1.0e-8

    state_oe, _ = changebonds(
        state, mpo, OptimalExpand(; trunc = truncrank(dim(Dspace) * dim(Dspace)))
    )
    @test dot(state, state_oe) ≈ 1 atol = 1.0e-8

    state_tr = changebonds(state_oe, SvdCut(; trunc = truncrank(dim(Dspace))))

    @test dim(left_virtualspace(state_tr, 1, 1)) < dim(left_virtualspace(state_oe, 1, 1))
end

# Regression: the `FiniteMPO` `SvdCut` sweep used to absorb `S * Vᴴ` into the next site without
# renormalizing, so the carried gauge tensor grew by `sqrt(dim(P))` per site. Once its singular
# values passed `sqrt(floatmax)`, `TensorKit`'s block-wise norm overflowed and a relative `trunc`
# discarded *every* singular value, silently returning a zero operator.
@testset "SvdCut scale overflow (long FiniteMPO)" begin
    Random.seed!(1234)
    pspace = ℙ^16
    L = 300    # (sqrt(dim(P)))^L must exceed sqrt(floatmax) to trigger the old overflow
    h = rand(ComplexF64, pspace, pspace)
    h += h'
    nn = h ⊗ h    # keep the term low-rank so that the dense MPO stays small at this length
    H = FiniteMPOHamiltonian(fill(pspace, L), (i, i + 1) => nn for i in 1:(L - 1))

    O = MPSKit.DenseMPO(H)
    O′ = changebonds(O, SvdCut(; trunc = trunctol(; rtol = 1.0e-12)))

    @test all(i -> dim(left_virtualspace(O′, i)) > 0, 1:L)
    @test maxbond(O′) == maxbond(O)

    ψ = FiniteMPS(rand, ComplexF64, L, pspace, ℙ^4)
    @test expectation_value(ψ, O′) ≈ expectation_value(ψ, O) rtol = 1.0e-12
end

# Regression: `changebonds(::FiniteMPOHamiltonian, ::SvdCut)` threw a `BoundsError` for any
# Hamiltonian with long-range terms — a star geometry leaves entirely zero rows/columns in the
# Jordan `B`/`C` blocks, and adding such a `SparseBlockTensorMap` into a dense `BlockTensorMap`
# tripped over the structurally absent entries.
@testset "SvdCut on long-range FiniteMPOHamiltonian" begin
    Random.seed!(4321)
    pspace = ℙ^2
    L = 8
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    # every site couples to a single centre site, so all channels are proportional and compressible
    centre = L ÷ 2
    H = FiniteMPOHamiltonian(
        fill(pspace, L), (min(i, centre), max(i, centre)) => nn for i in 1:L if i != centre
    )

    H′ = changebonds(H, SvdCut(; trunc = trunctol(; rtol = 1.0e-12)))
    @test maxbond(H′) < maxbond(H)

    ψ = FiniteMPS(rand, ComplexF64, L, pspace, ℙ^4)
    @test expectation_value(ψ, H′) ≈ expectation_value(ψ, H) rtol = 1.0e-10

    # operators with a non-zero trace lost precision geometrically with distance in v0.14.0 (#550)
    pspace = ℂ^4
    L = 30
    n = TensorMap(ComplexF64[1 0 0 0; 0 0 0 0; 0 0 1 0; 0 0 0 0], pspace ← pspace)
    H = FiniteMPOHamiltonian(fill(pspace, L), (5, 25) => n ⊗ n)

    H′ = changebonds(H, SvdCut(; trunc = trunctol(; rtol = 0.0)))
    ψ = FiniteMPS(rand, ComplexF64, L, pspace, ℂ^8)
    @test expectation_value(ψ, H′) ≈ expectation_value(ψ, H) rtol = 1.0e-10
end

@testset "SvdCut on InfiniteMPOHamiltonian $(spacetype(pspace))" for (pspace, Dspace) in spacelist
    Random.seed!(2468)
    nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
    nn += nn'
    L = 3
    lattice = PeriodicVector(fill(pspace, L))
    H0 = InfiniteMPOHamiltonian(lattice, (i, i + 1) => nn for i in 1:L) +
        InfiniteMPOHamiltonian(lattice, (i, i + 2) => 0.5^i * nn for i in 1:L)
    # adding the terms twice duplicates every interaction channel
    H = H0 + 2 * H0
    ψ = InfiniteMPS(rand, ComplexF64, fill(pspace, L), fill(Dspace, L))

    H′ = changebonds(H, SvdCut(; trunc = trunctol(; atol = 1.0e-12)))
    @test all(i -> dim(right_virtualspace(H′[i])) ≤ dim(right_virtualspace(H0[i])), 1:L)
    @test expectation_value(ψ, H′) ≈ expectation_value(ψ, H) rtol = 1.0e-10

    # exponentially decaying interactions, written out as explicit terms
    Z = rand(ComplexF64, pspace, pspace)
    Z += Z'
    H_exp = InfiniteMPOHamiltonian(PeriodicVector([pspace]), (1, 1 + r) => 0.5^r * (Z ⊗ Z) for r in 1:20)
    H_exp′ = changebonds(H_exp, SvdCut(; trunc = trunctol(; rtol = 1.0e-5)))
    @test dim(right_virtualspace(H_exp′[1])) < dim(right_virtualspace(H_exp[1]))
    ψ1 = InfiniteMPS(rand, ComplexF64, [pspace], [Dspace])
    @test expectation_value(ψ1, H_exp′) ≈ expectation_value(ψ1, H_exp) rtol = 1.0e-4

    # purely on-site terms have no channels to compress
    H_onsite = InfiniteMPOHamiltonian(PeriodicVector([pspace]), (1,) => Z)
    @test expectation_value(ψ1, changebonds(H_onsite, SvdCut(; trunc = truncrank(0)))) ≈
        expectation_value(ψ1, H_onsite)
end

# Regression: RandExpand used to be able to introduce a NaN entanglement entropy.
@testset "RandExpand does not introduce NaN entropy" begin
    ψ = InfiniteMPS([ℂ^2], [ℂ^5])
    ψ = changebonds(ψ, RandExpand(; trunc = truncrank(2)))
    @test !isnan(sum(entropy(ψ)))
    @test !isnan(sum(entropy(ψ, 2)))
end

# Regression: changebonds on an InfiniteMPS with a >1 unit cell and per-site distinct bond
# dimensions used to error.
@testset "changebonds with non-uniform unit cells" begin
    ψ = InfiniteMPS([ℂ^2, ℂ^2, ℂ^2], [ℂ^2, ℂ^3, ℂ^4])
    H = repeat(transverse_field_ising(), 3)
    ψ1, envs = changebonds(ψ, H, OptimalExpand(; trunc = truncrank(2)))
    @test ψ1 isa InfiniteMPS
    @test norm(ψ1) ≈ 1

    ψ2 = changebonds(ψ, RandExpand(; trunc = truncrank(2)))
    @test ψ2 isa InfiniteMPS
    @test norm(ψ2) ≈ 1

    ψ3, = changebonds(ψ, H, SketchedExpand(; trunc = truncrank(2)); style = :three_s)
    @test ψ3 isa InfiniteMPS
    @test norm(ψ3) ≈ 1
    @test all(i -> MPSKit.isfullrank(ψ3.AL[i]) && MPSKit.isfullrank(ψ3.AR[i]), 1:3)
end

@testset "finite changebonds! with environments: $name, $kind" for (name, alg) in [
            "SvdCut" => SvdCut(; trunc = truncrank(3)),
            "RandExpand" => RandExpand(; trunc = truncrank(2)),
        ], kind in (:single, :lazysum, :linearcombination)
    L = 6
    H₁ = transverse_field_ising(; g = 1.5, L)
    H₂ = transverse_field_ising(; g = 0.5, L)
    H = kind === :single ? H₁ : kind === :lazysum ? LazySum([H₁, H₂]) :
        MPSKit.LinearCombination((H₁, H₂), (1.0, 0.5))
    ψ = FiniteMPS(rand, ComplexF64, L, ℂ^2, ℂ^6)
    envs = environments(ψ, H, ψ)
    subenvs(e) = kind === :single ? (e,) : e.envs
    # fill the caches, such that there is something to invalidate
    foreach(e -> (leftenv(e, L, ψ); rightenv(e, 1, ψ)), subenvs(envs))

    ψ′, envs′ = changebonds!(ψ, H, alg, envs)
    @test ψ′ === ψ
    @test envs′ === envs
    for (e, fresh) in zip(subenvs(envs), subenvs(environments(ψ, H, ψ))), i in 1:L
        @test leftenv(e, i, ψ) ≈ leftenv(fresh, i, ψ)
        @test rightenv(e, i, ψ) ≈ rightenv(fresh, i, ψ)
    end

    # the out-of-place form builds new environments
    ϕ, ϕenvs = changebonds(ψ, H, alg, envs)
    @test ϕenvs !== envs
end

@testset "MultilineMPS changebonds! with RandExpand" begin
    O = convert(MultilineMPO, classical_ising())
    ψ = convert(MultilineMPS, InfiniteMPS([ℂ^2], [ℂ^4]))
    envs = environments(ψ, O, ψ)
    ψ′, envs′ = changebonds!(ψ, O, RandExpand(; trunc = truncrank(2)), envs)
    @test envs′ === envs
    @test dim(left_virtualspace(ψ′[1], 1)) > 4
    @test leading_eigenvalue(ψ′, O, envs′) ≈ leading_eigenvalue(ψ′, O)
end

# SVD3SExpand
# -----------
# Hamiltonians with next-nearest neighbour terms (so the MPO has a nontrivial virtual space with
# identity strings), for a trivial symmetry, bosonic SU(2) (spin 1) and fermionic SU(2) (Hubbard at half
# filling, in which every physical sector flips the class `isodd(n + 2s)`, so that the two classes
# alternate along the bonds of a two-site unit cell).
const FU1SU2 = FermionParity ⊠ U1Irrep ⊠ SU2Irrep

function svd3s_case(name, T, L)
    return if name == "trivial"
        nn = rand(T, ℂ^2 ⊗ ℂ^2, ℂ^2 ⊗ ℂ^2)
        nn += nn'
        H = InfiniteMPOHamiltonian(
            fill(ℂ^2, L), ((i, i + 1) => nn for i in 1:L)..., ((i, i + 2) => 0.3 * nn for i in 1:L)...
        )
        H, InfiniteMPS(fill(ℂ^2, L), fill(ℂ^2, L))
    elseif name == "SU(2)"
        P = Rep[SU₂](1 => 1)
        SS = S_exchange(T, SU2Irrep; spin = 1)
        H = InfiniteMPOHamiltonian(
            fill(P, L), ((i, i + 1) => SS for i in 1:L)..., ((i, i + 2) => 0.3 * SS for i in 1:L)...
        )
        V = Rep[SU₂](0 => 2, 1 => 2, 2 => 1)
        H, InfiniteMPS(fill(P, L), fill(V, L))
    else
        hop = e_hopping(T, U1Irrep, SU2Irrep)
        nud = ud_num(T, U1Irrep, SU2Irrep)
        P = space(nud, 1)
        H = InfiniteMPOHamiltonian(
            fill(P, L),
            ((i, i + 1) => -hop for i in 1:L)..., ((i, i + 2) => -0.3 * hop for i in 1:L)...,
            ((i,) => 4 * nud for i in 1:L)...
        )
        H = MPSKit.add_physical_charge(H, fill(FU1SU2(1, 1, 0), L))
        class(i) = L == 1 ? nothing : isodd(i)
        Vs = [
            Vect[FU1SU2](
                    (
                        FU1SU2(isodd(n), n, s) => 1 for n in -1:1 for s in (0, 1 // 2)
                            if isnothing(class(i)) || isodd(n + Int(2s)) == class(i)
                    )...
                ) for i in 1:L
        ]
        H, InfiniteMPS(collect(physicalspace(H)), Vs)
    end
end

@testset "SVD3SExpand $name, $T, unit cell $L, wrap $wrap" for name in ("trivial", "SU(2)", "fermionic SU(2)"),
        T in (Float64, ComplexF64), L in (1, 2), wrap in (true, false)
    Random.seed!(2468)
    H, ψ = svd3s_case(name, T, L)
    envs = environments(ψ, H, ψ)
    E = sum(expectation_value(ψ, H, envs))
    alg = SVD3SExpand(; add_rank = 3, oversampling = 2, wrap)
    ψ′, envs′ = changebonds(ψ, H, alg, envs)

    # the bond dimension grows, but stays within what the physical spaces allow
    @test all(i -> left_virtualspace(ψ, i) ≾ left_virtualspace(ψ′, i), 1:L)
    @test any(i -> dim(left_virtualspace(ψ′, i)) > dim(left_virtualspace(ψ, i)), 1:L)
    @test all(i -> MPSKit.isfullrank(ψ′.AL[i]) && MPSKit.isfullrank(ψ′.AR[i]), 1:L)
    @test all(
        i -> dim(left_virtualspace(ψ′, i)) ≤ dim(left_virtualspace(ψ, i)) + 2 * alg.add_rank, 1:L
    )
    @test scalartype(ψ′) == scalartype(ψ)
    @test norm(ψ′) ≈ 1

    # the state is only changed by the noise padding, and the returned environments are valid
    E′ = sum(expectation_value(ψ′, H, envs′))
    @test real(E′) ≈ real(E) atol = 1.0e-5
    @test E′ ≈ sum(expectation_value(ψ′, H)) atol = 1.0e-8

    # the environments of the caller are left alone
    @test sum(expectation_value(ψ, H, envs)) ≈ E
end

@testset "SVD3SExpand is reproducible from the global RNG" begin
    H, ψ = svd3s_case("SU(2)", ComplexF64, 2)
    alg = SVD3SExpand(; add_rank = 2, oversampling = 1)
    Random.seed!(1)
    ψ₁, = changebonds(ψ, H, alg)
    Random.seed!(1)
    ψ₂, = changebonds(ψ, H, alg)
    @test dot(ψ₁, ψ₂) ≈ 1
    @test all(i -> left_virtualspace(ψ₁, i) == left_virtualspace(ψ₂, i), 1:2)
end

@testset "SVD3SExpand limits the number of added directions" begin
    H, ψ = svd3s_case("trivial", Float64, 1)
    # one direction per pass at most, from a sketch that is narrower than the complement
    for alg in (
            SVD3SExpand(; add_rank = 1, oversampling = 0),
            SVD3SExpand(; add_rank = 1, sketch_per_sector = 1),
        )
        ψ′, = changebonds(ψ, H, alg)
        @test dim(left_virtualspace(ψ, 1)) < dim(left_virtualspace(ψ′, 1)) ≤ dim(left_virtualspace(ψ, 1)) + 2
    end
    # a very large rank only adds what the complement holds
    ψ′, = changebonds(ψ, H, SVD3SExpand(; add_rank = 100))
    @test MPSKit.isfullrank(ψ′.AL[1]) && MPSKit.isfullrank(ψ′.AR[1])
end

@testset "SVD3SExpand, then VUMPS: $name" for name in ("trivial", "SU(2)", "fermionic SU(2)")
    Random.seed!(1357)
    L = 2
    H, ψ = svd3s_case(name, ComplexF64, L)
    vumps = VUMPS(; tol = 1.0e-8, maxiter = 200, verbosity = 0)
    ψ₀, envs₀, = find_groundstate(ψ, H, vumps)
    E₀ = sum(expectation_value(ψ₀, H, envs₀))
    energy(ψ) = real(sum(expectation_value(ψ, H)))

    results = map(
        [
            "SVD3SExpand" => SVD3SExpand(; add_rank = 4, oversampling = 2),
            "SketchedExpand" => SketchedExpand(; trunc = truncrank(4), oversampling = 2),
            "OptimalExpand" => OptimalExpand(; trunc = truncrank(4)),
        ]
    ) do (_, alg)
        ψ′, envs′ = changebonds(ψ₀, H, alg, envs₀)
        # the expanded state is not worse than the starting point, beyond the noise
        @test energy(ψ′) ≤ real(E₀) + 1.0e-5
        ψ″, = find_groundstate(ψ′, H, vumps, envs′)
        @test energy(ψ″) ≤ real(E₀) + 1.0e-8
        return energy(ψ″)
    end
    # VUMPS after SVD3SExpand ends up at an energy that is as good as after the other expanders.
    # The algorithms do not add the same directions (so not the same dimension either), and the
    # bond dimension is small, so the energies agree only to the accuracy that this allows.
    @test results[1] ≤ results[2] + 2.0e-3
    @test results[1] ≤ results[3] + 2.0e-3
end

@testset "SVD3SExpand keeps the storage of the environments: unit cell $L" for L in (1, 2)
    H, ψ = svd3s_case("trivial", Float64, L)
    envs = environments(ψ, H, ψ; storage = MPSKit.DiskStorage())
    E = sum(expectation_value(ψ, H, envs))
    ψ′, envs′ = changebonds(ψ, H, SVD3SExpand(; add_rank = 2), envs)
    @test envs′.storage isa MPSKit.DiskStorage
    @test envs′.storage !== envs.storage
    @test sum(expectation_value(ψ, H, envs)) ≈ E
    @test real(sum(expectation_value(ψ′, H, envs′))) ≈ real(sum(expectation_value(ψ′, H))) atol = 1.0e-8

    # in place, with the environments of the output
    ψ″, envs″ = changebonds!(copy(ψ), H, SVD3SExpand(; add_rank = 2), deepcopy(envs))
    @test envs″.storage isa MPSKit.DiskStorage
end

@testset "SVD3SExpand sketch is rescaled per sector" begin
    Vpert = U1Space(0 => 40, 1 => 8)
    Ω = MPSKit.range_sketch(Float64, Vpert, Vpert, SVD3SExpand(; sketch_per_sector = 4))
    # columns have norm sqrt(dim(Vpert, c) / width) in every sector: singular values of Y * Ω
    # are then comparable between sectors
    for (c, b) in blocks(Ω)
        @test b' * b ≈ (dim(Vpert, c) / 4) * one(b' * b)
    end
end
