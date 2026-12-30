println("
------------------------------------
|   Periodic boundary conditions    |
------------------------------------
")

using .TestSetup
using Test, TestExtras
using MPSKit
using TensorKit
using TensorKit: ℙ

@testset "periodic boundary conditions" begin
    Hs = [transverse_field_ising(), heisenberg_XXX(), classical_ising(), sixvertex()]
    for N in 2:6
        for H in Hs
            TH = convert(TensorMap, periodic_boundary_conditions(H, N))
            @test TH ≈
                permute(TH, ((vcat(N, 1:(N - 1))...,), (vcat(2N, (N + 1):(2N - 1))...,)))
        end
    end

    # non-self-dual virtual space
    fast_tests || let V = U1Space(0 => 1, 1 => 1), P = U1Space(0 => 1, 1 => 1)
        mpo = InfiniteMPO([randn(ComplexF64, V ⊗ P ← P ⊗ V)])
        for N in 2:4
            TH = convert(TensorMap, periodic_boundary_conditions(mpo, N))
            @test TH ≈
                permute(TH, ((vcat(N, 1:(N - 1))...,), (vcat(2N, (N + 1):(2N - 1))...,)))
        end
    end

    # fermionic tests
    h = f_hopping(Float64, Trivial)
    H = InfiniteMPOHamiltonian([space(h, 1)], (1, 2) => h)
    for N in 3:5
        H_periodic = periodic_boundary_conditions(H, N)
        terms = [(i, i + 1) => h for i in 1:(N - 1)]
        push!(terms, (1, N) => permute(h, ((2, 1), (4, 3))))
        H_periodic2 = FiniteMPOHamiltonian(physicalspace(H_periodic), terms)
        @test H_periodic ≈ H_periodic2
    end

    # anyonic and fermionic tests
    # for fermions, preserve periodic boundary conditions
    # the sites of a term at the right end of the chain are braided to the left end, passing
    # under all other sites, or over them with `inverse_braiding`
    function ring_reference(h, V, N, r; inverse_braiding = false)
        T = scalartype(h)
        terms = [ntuple(t -> i + t - 1, r) => h for i in 1:(N - r + 1)]
        H = convert(TensorMap, FiniteMPOHamiltonian(fill(V, N), terms))
        Vs = reduce(⊗, fill(V, N))
        for m in 1:(r - 1) # number of sites of the term at the right end of the chain
            p = ((ntuple(i -> i + m, N - m)..., ntuple(identity, m)...), ntuple(i -> N + i, N))
            moved = inverse_braiding ? ntuple(i -> 3N + i, m) : ntuple(i -> i - N, m)
            levels = (moved..., ntuple(identity, N - m)..., ntuple(i -> 2N + i, N)...)
            B = braid(id(T, Vs), p, levels)
            H += B * (h ⊗ id(T, reduce(⊗, fill(V, N - r)))) * B'
        end
        return H
    end
    spaces = [Vect[FibonacciAnyon](:I => 1, :τ => 1), Vect[FermionParity](0 => 1, 1 => 1)]
    for V in spaces, r in 2:3
        h = randn(ComplexF64, V^r ← V^r)
        h += h'
        H = InfiniteMPOHamiltonian([V], ntuple(identity, r) => h)
        for N in (r + 1):(r + 2), inverse_braiding in (false, true)
            TH = convert(TensorMap, periodic_boundary_conditions(H, N; inverse_braiding))
            @test TH ≈ ring_reference(h, V, N, r; inverse_braiding)
            @test TH ≈ TH'
        end
    end
end
