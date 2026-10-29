using ..TestSetup
using Test, TestExtras
using MPSKit
using TensorKit
using TensorKit: ℙ
using Random
using Adapt

export groundstate_approximate

verbosity_conv = 1

# fixtures for the `Zipup` testsets
function zipup_spacelist(fast)
    return if fast
        [(ℙ^4, ℙ^3, 4)]
    else
        [(ℙ^4, ℙ^3, 4), (Rep[SU₂](1 => 1), Rep[SU₂](0 => 2, 1 => 2, 2 => 1), 8)]
    end
end

function _random_mpo_mps(AT, pspace, Dspace, L; elt = ComplexF64)
    Random.seed!(1357)
    Wspace = Dspace
    Vspaces = [unitspace(Wspace); fill(Wspace, L - 1); unitspace(Wspace)]
    O = adapt(
        AT, FiniteMPO(
            [rand(ComplexF64, Vspaces[i] ⊗ pspace ← pspace ⊗ Vspaces[i + 1]) for i in 1:L]
        )
    )
    ψ = adapt(AT, FiniteMPS(rand, elt, L, pspace, Dspace))
    return O, ψ
end

function groundstate_approximate(AT; fast = false)
    return @testset "approximate ($AT)" verbose = true begin
        zipup_spaces = zipup_spacelist(fast)
        verbosity = verbosity_conv
        @testset "mpo * infinite ≈ infinite" begin
            ψ = adapt(AT, InfiniteMPS([ℙ^2, ℙ^2], [ℙ^10, ℙ^10]))
            ψ0 = adapt(AT, InfiniteMPS([ℙ^2, ℙ^2], [ℙ^12, ℙ^12]))

            H = adapt(AT, force_planar(repeat(transverse_field_ising(; g = 4), 2)))

            dt = 1.0e-3
            sW1 = make_time_mpo(H, dt, TaylorCluster(; N = 3, compression = true, extension = true))
            sW2 = make_time_mpo(H, dt, WII())
            W1 = MPSKit.DenseMPO(sW1)
            W2 = MPSKit.DenseMPO(sW2)

            # VOMPS runs its sites concurrently under a non-serial scheduler, sharing the allocator
            # between them; both branches are run explicitly. Two chunks force the concurrent branch
            # even on a single thread, where the default chunk count falls back to running serially.
            ψ1, _ = with_scheduler(MPSKit.DynamicScheduler(; nchunks = 2)) do
                return approximate(ψ0, (sW1, ψ), VOMPS(; verbosity))
            end
            ψ2, _ = with_scheduler(MPSKit.SerialScheduler()) do
                return approximate(ψ0, (W2, ψ), VOMPS(; verbosity))
            end

            ψ3, _ = approximate(ψ0, (W1, ψ), IDMRG(; verbosity))
            ψ4, _, info4 = approximate(ψ0, (sW2, ψ), IDMRG2(; trunc = truncrank(12), verbosity))
            ψ5, _, info5 = timestep(ψ, H, 0.0, dt, TDVP())
            ψ6 = changebonds(W1 * ψ, SvdCut(; trunc = truncrank(12)))

            @test info4.truncation_errors isa AbstractVector
            @test length(info4.truncation_errors) == length(ψ0)
            @test !haskey(info5, :truncation_errors) # infinite one-site TDVP never truncates

            @test abs(dot(ψ1, ψ5)) ≈ 1.0 atol = dt
            @test abs(dot(ψ3, ψ5)) ≈ 1.0 atol = dt
            @test abs(dot(ψ6, ψ5)) ≈ 1.0 atol = dt
            @test abs(dot(ψ2, ψ4)) ≈ 1.0 atol = dt

            nW1 = changebonds(W1, SvdCut(; trunc = trunctol(; atol = dt))) # this should be a trivial mpo now
            @test dim(space(nW1[1], 1)) == 1

            # restarting from the converged state takes exactly `miniter` iterations
            @testset "miniter $(nameof(typeof(alg)))" for (ϕ, O, alg) in (
                    (ψ1, sW1, VOMPS(; tol = 1.0e-2, miniter = 3, verbosity = 0)),
                    (ψ3, W1, IDMRG(; tol = 1.0e-2, miniter = 3, verbosity = 0)),
                    (ψ4, sW2, IDMRG2(; tol = 1.0e-2, miniter = 3, verbosity = 0, trunc = truncrank(12))),
                )
                _, _, info = with_scheduler(MPSKit.DynamicScheduler(; nchunks = 2)) do
                    return approximate(ϕ, (O, ψ), alg)
                end
                @test info.numiter == 3
                @test_throws ArgumentError MPSKit.setproperties(alg; maxiter = 2)
            end
        end

        # every row of a multiline problem has to land in its own row of the result, including at the
        # unit cell edge, which used to write the last row's update into the wrong row
        @testset "multiline IDMRG2 rows" begin
            Random.seed!(42)
            dt = 1.0e-2
            Wa = adapt(AT, make_time_mpo(force_planar(repeat(transverse_field_ising(; g = 4), 2)), dt, WII()))
            Wb = adapt(AT, make_time_mpo(force_planar(repeat(transverse_field_ising(; g = 0.5), 2)), dt, WII()))
            ϕa, ϕb = (adapt(AT, InfiniteMPS([ℙ^2, ℙ^2], [ℙ^8, ℙ^8])) for _ in 1:2)
            ψ0a, ψ0b = (adapt(AT, InfiniteMPS([ℙ^2, ℙ^2], [ℙ^10, ℙ^10])) for _ in 1:2)
            alg = IDMRG2(; trunc = truncrank(10), verbosity, maxiter = 50)

            multi, = approximate(
                MultilineMPS([ψ0a, ψ0b]), (MultilineMPO([Wa, Wb]), MultilineMPS([ϕa, ϕb])), alg
            )
            ref_a, = approximate(ψ0a, (Wa, ϕa), alg)
            ref_b, = approximate(ψ0b, (Wb, ϕb), alg)

            # row `r + 1` of the result approximates `O[r] * ϕ[r]`
            @test abs(dot(multi[2], ref_a)) ≈ 1 atol = 1.0e-8
            @test abs(dot(multi[1], ref_b)) ≈ 1 atol = 1.0e-8
        end

        finite_algs = [DMRG(; verbosity), DMRG2(; verbosity, trunc = truncrank(10))]
        @testset "finitemps1 ≈ finitemps2" for alg in finite_algs
            a = adapt(AT, FiniteMPS(10, ℂ^2, ℂ^10))
            b = adapt(AT, FiniteMPS(10, ℂ^2, ℂ^20))

            before = abs(dot(a, b))

            a = first(approximate(a, b, alg))

            after = abs(dot(a, b))

            @test before < after
        end

        @testset "sparse_mpo * finitemps1 ≈ finitemps2" for alg in finite_algs
            L = 10
            ψ₁ = adapt(AT, FiniteMPS(L, ℂ^2, ℂ^30))
            ψ₂ = adapt(AT, FiniteMPS(L, ℂ^2, ℂ^25))

            H = adapt(AT, transverse_field_ising(; g = 4.0, L))
            τ = 1.0e-3

            expH = make_time_mpo(H, τ, WI)
            ψ₂, = approximate(ψ₂, (expH, ψ₁), alg)
            normalize!(ψ₂)
            ψ₂′, = timestep(ψ₁, H, 0.0, τ, TDVP())
            @test abs(dot(ψ₁, ψ₁)) ≈ abs(dot(ψ₂, ψ₂′)) atol = 0.001
        end

        @testset "dense_mpo * finitemps1 ≈ finitemps2" for alg in finite_algs
            L = 10
            ψ₁ = adapt(AT, FiniteMPS(L, ℂ^2, ℂ^20))
            ψ₂ = adapt(AT, FiniteMPS(L, ℂ^2, ℂ^10))

            O = adapt(AT, classical_ising(; L))
            ψ₂, = approximate(ψ₂, (O, ψ₁), alg)

            @test norm(O * ψ₁ - ψ₂) ≈ 0 atol = 0.001

            # restarting from the converged state takes exactly `miniter` sweeps
            _, _, info = approximate(
                ψ₂, (O, ψ₁), MPSKit.setproperties(alg; tol = 1.0e-2, miniter = 3, verbosity = 0)
            )
            @test info.numiter == 3
            @test_throws ArgumentError MPSKit.setproperties(alg; maxiter = 2, miniter = 3)
        end

        @testset "MPOHamiltonian * finitemps1 ≈ finitemps2" for alg in finite_algs
            L = 6
            Random.seed!(5)
            H = adapt(AT, long_range_ising(Float64; g = 2.0, L))
            ϕ = adapt(AT, FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^2))
            ψ, = approximate(adapt(AT, FiniteMPS(randn, ComplexF64, L, ℂ^2, ℂ^8)), (H, ϕ), alg)
            Hϕ = FiniteMPO(H) * ϕ
            @test abs(dot(ψ, Hϕ)) ≈ norm(ψ) * norm(Hϕ) rtol = 1.0e-8
        end

        @testset "Finite MPO-MPS zip-up $(spacetype(pspace))" for (pspace, Dspace, _) in zipup_spaces
            L = 6

            # dense MPO
            O, ψ = _random_mpo_mps(AT, pspace, Dspace, L)
            O_copy = copy(O)
            ψ_copy = copy(ψ)

            trunc = trunctol(; atol = 1.0e-10)
            ref = changebonds(O * ψ, SvdCut(; trunc); normalize = false)

            # both sweep directions, with and without the zip-down pass
            for left_to_right in (true, false), trunc′ in (trunc, (notrunc(), trunc))
                got, info = approximate((O, ψ), Zipup(; trunc = trunc′, left_to_right))
                @test norm(ref - got) / norm(ref) < 1.0e-10
                @test length(info.truncation_errors) == length(ψ) - 1
                @test maximum(info.truncation_errors) < 1.0e-10
                @test !haskey(info, :converged) && isnothing(convergence_measure(info))
            end

            @test norm(ψ - ψ_copy) < 1.0e-12
            @test all(i -> norm(O[i] - O_copy[i]) < 1.0e-12, 1:length(O))

            # sparse MPO
            nn = rand(ComplexF64, pspace * pspace, pspace * pspace)
            nn += nn'
            H = adapt(AT, FiniteMPOHamiltonian(fill(pspace, L), (i, i + 1) => nn for i in 1:(L - 1)))
            τ = 1.0e-3
            expH = make_time_mpo(H, τ, WI)

            # reference via TDVP
            ref_s, = timestep(ψ, H, 0.0, τ, TDVP())
            normalize!(ref_s)

            # both sweep directions, with and without the zip-down pass
            for left_to_right in (true, false), trunc′ in (trunc, (notrunc(), trunc))
                got_s, info = approximate((expH, ψ), Zipup(; trunc = trunc′, left_to_right))
                normalize!(got_s)
                @test norm(ref_s - got_s) < 0.002
                @test norm(ψ - got_s) > 0.002
                @test maximum(info.truncation_errors) < 1.0e-10
            end
        end

        @testset "Paeckel two-stage zip-up $(spacetype(pspace)), left_to_right = $left_to_right" for
            (pspace, Dspace, Dcut) in zipup_spaces, left_to_right in (true, false)
            O, ψ = _random_mpo_mps(AT, pspace, Dspace, 6)
            rtol = 1.0e-8
            final_trunc = truncrank(Dcut) & truncerror(; rtol)
            zipup_trunc = truncrank(2Dcut) & truncerror(; rtol = rtol / 10)

            ref_tr = changebonds(O * ψ, SvdCut(; trunc = final_trunc); normalize = false)
            got_one_sweep, info_one_sweep = approximate((O, ψ), Zipup(; trunc = final_trunc, left_to_right))
            got_two_sweep, _ = approximate(
                (O, ψ), Zipup(; trunc = (zipup_trunc, final_trunc), left_to_right)
            )
            @test maximum(info_one_sweep.truncation_errors) > 0

            err_one_sweep = norm(ref_tr - got_one_sweep) / norm(ref_tr)
            err_two_sweep = norm(ref_tr - got_two_sweep) / norm(ref_tr)
            @test err_two_sweep < err_one_sweep / 2
            @test maximum(i -> dim(left_virtualspace(got_one_sweep, i)), 2:length(got_one_sweep)) <= Dcut
            @test maximum(i -> dim(left_virtualspace(got_two_sweep, i)), 2:length(got_two_sweep)) <= Dcut
        end

        @testset "In-place zip-up $(spacetype(pspace)), left_to_right = $left_to_right" for
            (pspace, Dspace, Dcut) in zipup_spaces, left_to_right in (true, false)
            O, ψ = _random_mpo_mps(AT, pspace, Dspace, 6)
            alg = Zipup(; trunc = (truncrank(2Dcut), truncrank(Dcut)), left_to_right)
            ref, info_ref = approximate((O, ψ), alg)

            # empty destination
            dst = similar(ψ, ComplexF64)
            got, info = approximate!(dst, (O, ψ), alg)
            @test got === dst
            @test norm(ref - got) / norm(ref) < 1.0e-12
            @test info.truncation_errors ≈ info_ref.truncation_errors

            # a destination with unrelated contents is overwritten entirely
            dst = adapt(AT, FiniteMPS(rand, ComplexF64, length(ψ), pspace, unitspace(Dspace) ⊕ Dspace ⊕ Dspace))
            got, info = approximate!(dst, (O, ψ), alg)
            @test norm(ref - got) / norm(ref) < 1.0e-12
            @test info.truncation_errors ≈ info_ref.truncation_errors

            # the input may serve as its own destination
            got, info = approximate!(ψ, (O, ψ), alg)
            @test got === ψ
            @test norm(ref - got) / norm(ref) < 1.0e-12
            @test info.truncation_errors ≈ info_ref.truncation_errors
        end

        @testset "Zip-up with non-trivial boundary spaces $(spacetype(pspace))" for (pspace, Dspace, _) in zipup_spaces
            Random.seed!(1357)
            L = 4
            Vspaces = fill(Dspace, L + 1)
            O = adapt(
                AT, FiniteMPO(
                    [rand(ComplexF64, Vspaces[i] ⊗ pspace ← pspace ⊗ Vspaces[i + 1]) for i in 1:L]
                )
            )
            ψ = adapt(AT, FiniteMPS(rand, ComplexF64, L, pspace, Dspace; left = Dspace, right = Dspace))

            trunc = trunctol(; atol = 1.0e-12)
            got, _ = approximate((O, ψ), Zipup(; trunc))
            got_two_sweep, _ = approximate((O, ψ), Zipup(; trunc = (notrunc(), trunc)))

            # the boundary virtual spaces of the product are the fused ones, in both variants
            for ψ′ in (got, got_two_sweep)
                @test left_virtualspace(ψ′, 1) == fuse(left_virtualspace(ψ, 1) ⊗ left_virtualspace(O, 1))
                @test right_virtualspace(ψ′, L) == fuse(right_virtualspace(ψ, L) ⊗ right_virtualspace(O, L))
            end
            @test norm(got - got_two_sweep) / norm(got) < 1.0e-10
            @test norm(got) ≈ norm(O * ψ)
        end

        @testset "Zip-up with non-square MPO $(spacetype(pspace))" for (pspace, Dspace, _) in zipup_spaces
            Random.seed!(1357)
            L = 4
            pspace′ = pspace ⊕ unitspace(pspace) # output physical space, different from the input one
            Vspaces = [unitspace(Dspace); fill(Dspace, L - 1); unitspace(Dspace)]
            O = adapt(
                AT, FiniteMPO(
                    [rand(ComplexF64, Vspaces[i] ⊗ pspace′ ← pspace ⊗ Vspaces[i + 1]) for i in 1:L]
                )
            )
            ψ = adapt(AT, FiniteMPS(rand, ComplexF64, L, pspace, Dspace))

            trunc = trunctol(; atol = 1.0e-12)
            ref = O * ψ
            got, _ = approximate((O, ψ), Zipup(; trunc))
            got_two_sweep, _ = approximate((O, ψ), Zipup(; trunc = (notrunc(), trunc)))

            @test all(i -> physicalspace(got, i) == pspace′, 1:L)
            @test norm(ref - got) / norm(ref) < 1.0e-10
            @test norm(ref - got_two_sweep) / norm(ref) < 1.0e-10

            # the reverse product is not defined
            @test_throws SpaceMismatch approximate((O, got), Zipup(; trunc))
        end

        @testset "Zip-up scalar type promotion $(spacetype(pspace))" for (pspace, Dspace, _) in zipup_spaces
            O, ψ = _random_mpo_mps(AT, pspace, Dspace, 6; elt = Float64)
            alg = Zipup(; trunc = trunctol(; atol = 1.0e-10))

            got, _ = approximate((O, ψ), alg)
            @test scalartype(got) === ComplexF64
            ref = changebonds(O * ψ, SvdCut(; trunc = trunctol(; atol = 1.0e-10)); normalize = false)
            @test norm(ref - got) / norm(ref) < 1.0e-10

            # a real destination cannot hold the complex result
            @test_throws ArgumentError approximate!(ψ, (O, ψ), alg)
        end
    end
end
