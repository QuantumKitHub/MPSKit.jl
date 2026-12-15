```@meta
EditURL = "../../../../../examples/statmech/ising-strange-correlator/main.jl"
```

[![](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/QuantumKitHub/MPSKit.jl/gh-pages?filepath=dev/examples/statmech/ising-strange-correlator/main.ipynb)
[![](https://img.shields.io/badge/show-nbviewer-579ACA.svg)](https://nbviewer.jupyter.org/github/QuantumKitHub/MPSKit.jl/blob/gh-pages/dev/examples/statmech/ising-strange-correlator/main.ipynb)
[![](https://img.shields.io/badge/download-project-orange)](https://minhaskamal.github.io/DownGit/#/home?url=https://github.com/QuantumKitHub/MPSKit.jl/examples/tree/gh-pages/dev/examples/statmech/ising-strange-correlator)

# The Ising strange correlator

The overlap of a topologically ordered quantum state with a product state defines a classical partition function, called a *strange correlator* [vanhove2018](@cite).
Starting from the Ising string net, the result is a two-dimensional lattice model at the critical point of the Ising universality class.
The transfer matrix of that model inherits the symmetries of the string net, which here is the full Ising fusion category with simple objects ``1``, ``\psi`` and ``\sigma``.
TensorKit implements this category as `IsingAnyon`, so MPSKit can work with that symmetry directly.

Compared to the [hard hexagon model](../hard-hexagon/index.md), which is built in the same way from the Fibonacci category, two new ingredients appear:

- the fusion rules force a two-site unit cell, and we need to use `MultilineMPO` and `MultilineMPS` as the action of the transfer matrix permutes the virtual spaces of the boundary MPS.
- the symmetry sectors resolve the conformal spectrum. Unlike the [Ising CFT example](../../groundstates/ising-cft/index.md), which finds all conformal towers mixed together, each sector here contains only some of them.

This page first computes the boundary MPS of the transfer matrix and extracts the central charge from its finite entanglement scaling.
It then diagonalises the transfer matrix on a ring, where the anyonic symmetry sectors pick out twisted boundary conditions of the conformal field theory.
Finally, it closes the ring around an anyon flux instead, which gives the untwisted spectrum.

````julia
using MPSKit, TensorKit, CairoMakie
using MPSKit: Arnoldi
using LinearAlgebra: eigvals
````

## The local tensor

Every leg of the tensor network carries the anyon ``\sigma``, and two ``\sigma`` lines fuse as ``\sigma \otimes \sigma = 1 \oplus \psi``.
A four-leg tensor ``O : \sigma \otimes \sigma \leftarrow \sigma \otimes \sigma`` that respects the symmetry is therefore fixed by its weight in the ``1`` channel and its weight in the ``\psi`` channel.
In the language of Ising spins, these are the Boltzmann weights of a pair of neighbouring spins that are aligned or anti-aligned, so their ratio is ``e^{2K}``.
The critical coupling, ``\sinh 2K_c = 1``, gives ``e^{2K_c} = 1 + \sqrt{2}``.

````julia
P = Vect[IsingAnyon](:σ => 1)
O = ones(ComplexF64, P ⊗ P ← P ⊗ P)
block(O, IsingAnyon(:I)) .*= 1 + sqrt(2)
O
````

````
1.4142135623730951×1.4142135623730951←1.4142135623730951×1.4142135623730951 TensorMap{ComplexF64, Vect[IsingAnyon], 2, 2, Vector{ComplexF64}}:
 codomain: (Vect[IsingAnyon](:σ => 1) ⊗ Vect[IsingAnyon](:σ => 1))
 domain: (Vect[IsingAnyon](:σ => 1) ⊗ Vect[IsingAnyon](:σ => 1))
 blocks: 
 * IsingAnyon(:I) => 1×1 reshape(view(::Vector{ComplexF64}, 1:1), 1, 1) with eltype ComplexF64:
 2.414213562373095 + 0.0im

 * IsingAnyon(:ψ) => 1×1 reshape(view(::Vector{ComplexF64}, 2:2), 1, 1) with eltype ComplexF64:
 1.0 + 0.0im
````

## A two-site unit cell and a two-row `MultilineMPS`

The boundary MPS has the same ``\sigma`` physical legs.
Absorbing a ``\sigma`` into a virtual space shifts the charges from ``\{1, \psi\}`` to ``\sigma`` and back, since ``(1 \oplus \psi) \otimes \sigma = 2\sigma``.
The virtual spaces of the MPS must therefore alternate between a space ``V_{1\psi}`` and a space ``V_\sigma``, thus requiring a two-site unit cell.

The transfer matrix carries a ``\sigma`` on its own virtual legs as well.
Applying one row of it to an MPS fuses one more ``\sigma`` into every virtual space, so the pattern ``V_{1\psi}, V_\sigma`` becomes ``V_\sigma, V_{1\psi}``.
A boundary MPS of this form can therefore only return to itself after two rows.
The fixed point is still a single MPS, namely the one that returns to itself after those two rows.
This two-row period is described by a [`MultilineMPO`](@ref) with two identical rows, and the boundary by a [`MultilineMPS`](@ref) with one line per row.

````julia
T = InfiniteMPO([O, O])
mpo = MultilineMPO([T, T])

function virtual_spaces(D::Integer) # split D over sectors according to their quantum dimensions
    V_1ψ = Vect[IsingAnyon](:I => D ÷ 2, :ψ => D ÷ 2)
    V_σ = Vect[IsingAnyon](:σ => round(Int, D / sqrt(2)))
    return V_1ψ, V_σ
end

V_1ψ, V_σ = virtual_spaces(12)
ψ₀ = MultilineMPS([InfiniteMPS([P, P], [V_1ψ, V_σ]), InfiniteMPS([P, P], [V_σ, V_1ψ])])

alg = VUMPS(; tol = 1.0e-8, maxiter = 300, verbosity = 0)
ψ, envs, = leading_boundary(ψ₀, mpo, alg);
````

## Central charge from finite entanglement scaling

The procedure is the same as for the [hard hexagon model](../hard-hexagon/index.md), except that the boundary is now a two-line `MultilineMPS` with a two-site unit cell.
That gives four bonds to measure, one ``V_{1\psi}`` bond and one ``V_\sigma`` bond in each line.
Each one gets its own fit, and their slopes should agree.

Instead of adding a fixed number of states per step, as in the hard hexagon example, we expand with `notrunc()`, which adds every new state the fusion rules allow.
For these virtual spaces, that multiplies the bond dimension by about ``\sqrt{2}`` per step.

````julia
function entanglement_scaling(ψ, envs, mpo, alg; nsteps, trunc)
    S = zeros(nsteps, 2, 2)
    D = zeros(nsteps, 2, 2)
    ξ = zeros(nsteps, 2)
    for step in 1:nsteps
        if step > 1
            ψ, envs = changebonds(ψ, mpo, OptimalExpand(; trunc), envs)
            ψ, envs, = leading_boundary(ψ, mpo, alg, envs)
        end
        for (i, line) in enumerate(ψ)
            S[step, i, :] .= real.(entropy(line))
            D[step, i, :] .= [dim(right_virtualspace(line, j)) for j in 1:2]
            ξ[step, i] = maximum(values(correlation_length(line)))
        end
    end
    return S, D, ξ, ψ, envs
end

Ss, Ds, ξs, ψ, envs = entanglement_scaling(ψ, envs, mpo, alg; nsteps = 5, trunc = notrunc());
````

Fitting a straight line through the points of each bond gives the central charge, which should be ``c = 1/2`` for the Ising CFT.

````julia
fits = [[log.(ξs[:, i]) ones(size(ξs, 1))] \ Ss[:, i, j] for i in 1:2, j in 1:2]
cs = [6 * first(fit) for fit in fits]
````

````
2×2 Matrix{Float64}:
 0.501898  0.500287
 0.500287  0.501898
````

In the figure, the ``V_{1\psi}`` bonds are blue and the ``V_\sigma`` bonds orange, with circles for line 1 and crosses for line 2, and the numbers next to the points of line 1 are the bond dimensions.

````julia
fig = Figure()
ax = Axis(fig[1, 1]; xlabel = "log ξ", ylabel = "entanglement entropy S")
for i in 1:2, j in 1:2
    x, y = log.(ξs[:, i]), Ss[:, i, j]
    color = iseven(i + j) ? :steelblue : :darkorange
    marker = i == 1 ? :circle : :xcross
    scatter!(ax, x, y; color, marker)
    lines!(ax, x, x .* cs[i, j] / 6 .+ last(fits[i, j]); color)
end
for j in 1:2
    text!(
        ax, log.(ξs[:, 1]), Ss[:, 1, j]; text = string.(round.(Int, Ds[:, 1, j])), fontsize = 12,
        align = j == 1 ? (:right, :bottom) : (:left, :top), offset = j == 1 ? (-4, 4) : (4, -4)
    )
end
fig
````

![](figure-1.png)

## The transfer matrix on a ring

The finite-size spectrum of the transfer matrix contains the conformal data directly.
On a ring of ``L`` sites, a conformal field theory predicts the eigenvalues

```math
|\lambda_n| = \exp\left[f L - \frac{2\pi v}{L}\left(\Delta_n - \frac{c}{12}\right)\right],
```

with ``f`` the free energy per site, ``v`` the velocity and ``\Delta_n`` the scaling dimension of the ``n``-th state.
This is because ``T`` acts as ``e^{f L} e^{-H}`` for an effective Hamiltonian whose low-lying spectrum on a ring of ``L`` sites is that of the CFT, ``H = \frac{2\pi v}{L}\left(L_0 + \bar{L}_0 - \frac{c}{12}\right)``, and the eigenvalues of ``L_0 + \bar{L}_0`` are the scaling dimensions.
The conformal spin ``s_n`` of a state follows from its momentum under a translation by one site, which has eigenvalue ``\pm e^{2\pi i s_n / L}``.

The two-site unit cell above was only needed for the boundary MPS.
The local tensor `O` is translation invariant by itself, so this can be used directly to form a row of the transfer matrix as an MPO.
A one-site `InfiniteMPO` can thus be closed into a ring of any length with `periodic_boundary_conditions`, and diagonalised with `exact_diagonalization`.

````julia
braided(t, L) = periodic_boundary_conditions(InfiniteMPO([t]), L)
````

````
braided (generic function with 1 method)
````

### Symmetry sectors as twisted boundary conditions

The towers ``(h, \bar{h})`` in the spectrum of ``T`` can be read off from the partition function on a torus of ``M`` rows, ``Z = \mathrm{Tr}\, T^M = \sum \chi_h \bar{\chi}_{\bar{h}}``, where the character ``\chi_h`` counts the states in the tower of a field with weight ``h``.
The Ising CFT has topological lines, which we label like the anyons of the string net: the line ``\psi`` is the ``\mathbb{Z}_2`` spin flip, and the line ``\sigma`` is the Kramers-Wannier duality.
A line inserted along the time direction cuts every time slice, so it twists the boundary conditions of the ring, and different towers appear.
We write ``Z_a`` for the partition function with the line ``a`` along the time direction, so that ``Z_1`` has periodic boundary conditions and contains each of the three primary fields once:

```math
\begin{aligned}
Z_1 &= |\chi_0|^2 + |\chi_{1/2}|^2 + |\chi_{1/16}|^2, \\
Z_\psi &= \chi_{1/2} \bar{\chi}_0 + \chi_0 \bar{\chi}_{1/2} + |\chi_{1/16}|^2, \\
Z_\sigma &= \chi_{1/16} (\bar{\chi}_0 + \bar{\chi}_{1/2}) + (\chi_0 + \chi_{1/2}) \bar{\chi}_{1/16}.
\end{aligned}
```

Because `O` respects the anyonic symmetry, the transfer matrix of the ring is block diagonal in the total charge ``c`` of its ``L`` physical legs.
`exact_diagonalization` diagonalises one block ``T_c`` at a time, selected with the `sector` keyword.
As explained in the [Ising CFT example](../../groundstates/ising-cft/index.md), this is itself an MPS calculation.
The charge ``c`` sits on an extra virtual leg at the left end of that MPS.
A row of the transfer matrix only acts on the physical legs, so it leaves this leg untouched, so the resulting MPS has the same charge.
`periodic_boundary_conditions` closes each row by routing its virtual ``\sigma`` line back through the chain, over the incoming physical legs:

```@raw html
<img src="./braided_ring.svg" alt="ring closed through the chain" class="color-invertible" width="75%"/>
```

In the partition function of one block, ``\mathrm{Tr}\, T_c^M``, this leg closes into the line ``c`` along the time direction, which twists the boundary conditions as above.
Which charges are possible depends on whether ``L`` is even or odd.
``L`` copies of ``\sigma`` fuse to ``1`` or ``\psi`` when ``L`` is even, and only to ``\sigma`` when ``L`` is odd.
In other words, for odd ``L``, the ring can only close up to the Kramers-Wannier duality.
For even ``L``, each of the two sectors moreover keeps a single eigenvalue of the ``\mathbb{Z}_2`` symmetry:

- ``L`` even, charge ``1``: no twist (or equivalently a twist by the identity), ``\mathrm{Tr}\, T_1^M = |\chi_0|^2 + |\chi_{1/2}|^2``, the ``\mathbb{Z}_2``-even half of ``Z_1``.
  The towers of the identity ``(0, 0)`` and energy operator ``\varepsilon = (\frac12, \frac12)`` appear since they are the ``\mathbb{Z}_2``-symmetric fields.
- ``L`` even, charge ``\psi``: the ``\mathbb{Z}_2`` twist, ``\mathrm{Tr}\, T_\psi^M = \chi_{1/2} \bar{\chi}_0 + \chi_0 \bar{\chi}_{1/2}``, half of ``Z_\psi``.
  These are the free fermions ``\psi = (\frac12, 0)`` and ``\bar{\psi} = (0, \frac12)``; the other ``\mathbb{Z}_2`` eigenvalue would hold the disorder field ``\mu = (\frac{1}{16}, \frac{1}{16})``.
- ``L`` odd, charge ``\sigma``, the only one allowed: the Kramers-Wannier twist, ``\mathrm{Tr}\, T_\sigma^M = \chi_{1/16} (\bar{\chi}_0 + \bar{\chi}_{1/2})``.
  These are the towers ``(\frac{1}{16}, 0)`` and ``(\frac{1}{16}, \frac12)``, one chirality of ``Z_\sigma``; the other half follows below.

The spin field ``(\frac{1}{16}, \frac{1}{16})`` is missing.
It would need an anyon flux ``\sigma`` around the ring, which this way of closing the ring does not provide.
The last section closes the ring in a different way to recover it.

We will look at one ring per sector, together with the scaling dimensions of the primary fields and their first descendants that each one should contain.

````julia
runs = Any[
    ("L = 24, charge 1", 24, IsingAnyon(:I), braided, [0, 1, 2, 3, 4]),
    ("L = 24, charge ψ", 24, IsingAnyon(:ψ), braided, [1, 3, 5, 7] ./ 2),
    ("L = 23, charge σ", 23, IsingAnyon(:σ), braided, [1, 9, 17, 25, 33, 41, 49] ./ 16),
];
````

### Conformal spins

The conformal spins follow from the translation operator, as in the [Ising CFT example](../../groundstates/ising-cft/index.md): a tensor that just passes the ``\sigma`` line through is closed into a ring and diagonalised inside each degenerate eigenspace of the transfer matrix.
A few things differ here:

- the translation operator has to be closed in the same way as the transfer matrix.
- the transfer matrix is not Hermitian, so the eigenvectors within a degenerate space are not orthonormal, and we solve the generalised eigenvalue problem with their overlap matrix.
- the degenerate spaces are found from the eigenvalues instead of by hand. The eigensolver can miss part of a degenerate space at the edge of the requested spectrum, which shows up as translation eigenvalues with ``|\mu| < 1``. We leave those states out.
- the translation eigenvalue is ``\pm e^{2\pi i s/L}``, with the sign of the transfer-matrix eigenvalue ``\lambda``, so we multiply by ``\mathrm{sign}(\lambda)`` before reading off the spin. Otherwise, states with ``\lambda < 0`` would get a spin shifted by ``L/2``.

````julia
Id = id(ComplexF64, P)
@planar shift[w s; n e] := Id[w; n] * Id[s; e]

function degenerate_groups(λs; rtol = 1.0e-8)
    groups = Vector{Int}[]
    for i in eachindex(λs)
        any(group -> i in group, groups) && continue
        push!(groups, findall(λ -> abs(λ - λs[i]) < rtol * abs(λs[1]), λs))
    end
    return groups
end

function ring_spectrum(close_ring, L; sector = IsingAnyon(:I), num = 12)
    transfer = close_ring(O, L)
    translation = close_ring(shift, L)
    alg = Arnoldi(; krylovdim = 60, tol = 1.0e-12, eager = true)
    λs, states = exact_diagonalization(transfer; sector, num, alg)

    spins = fill(NaN, length(λs))
    for group in degenerate_groups(λs)
        overlaps = [dot(states[a], states[b]) for a in group, b in group]
        elements = [dot(states[a], translation, states[b]) for a in group, b in group]
        μs = eigvals(overlaps \ elements) # each μ equals sign(λ) e^{2πi s/L}
        all(μ -> abs(abs(μ) - 1) < 1.0e-6, μs) || continue # skip incomplete degenerate spaces
        spins[group] .= L / 2π .* angle.(sign(real(λs[first(group)])) .* μs)
    end
    found = .!isnan.(spins)
    return λs[found], spins[found]
end
````

````
ring_spectrum (generic function with 1 method)
````

### Normalising the spectrum

All three parameters in the finite-size formula come from the calculation itself.
The free energy per site follows from [`leading_eigenvalue`](@ref), the central charge from the entanglement scaling above, and the velocity from requiring that the stress tensor has ``\Delta = 2``.
In the [Ising CFT example](../../groundstates/ising-cft/index.md), ``v = 2`` follows from the speed of the excitations set by the couplings in the Hamiltonian.
A transfer matrix instead measures time in rows, so for this isotropic model with ``K_x = K_y = K_c``, where a row and a site have the same length, ``v`` should come out as ``1``.
The stress tensor has sizeable finite-size corrections, so we compute ``v_L`` on a few rings and extrapolate with ``v_L = v + a/L^2 + b/L^4``.

````julia
f = log(abs(leading_eigenvalue(ψ, mpo, envs))) / 4 # should be 0.73224769755
c = sum(cs) / length(cs) # should be 1/2

Δ_T, s_T = 2, 2 # the stress tensor has (h, h̄) = (2, 0)
function velocity(L)
    λs, spins = ring_spectrum(braided, L)
    iT = findfirst(s -> abs(abs(s) - s_T) < 1.0e-6, spins)
    return L / 2π * log(abs(λs[1] / λs[iT])) / Δ_T
end
Ls = [16, 20, 24]
vLs = velocity.(Ls)
v = first([ones(length(Ls)) 1 ./ Ls .^ 2 1 ./ Ls .^ 4] \ vLs) # should be 1

scaling_dimensions(λs, L) = L / (2π * v) .* (f * L .- log.(abs.(λs))) .+ c / 12

f, vLs, v
````

````
(0.7322476963364483, [1.0491827461111904, 1.0304406968209143, 1.0207717609987261], 1.0001372338771843)
````

The closing line crosses every physical leg, and for anyons it matters whether we over- or underbraid these.
The keyword `inverse_braiding = true` uses the inverse braiding, the mirror image of the default.
It gives the same ``|\lambda_n|`` with opposite spins, so that the Kramers-Wannier twist then shows the mirrored towers ``(0, \frac{1}{16})`` and ``(\frac12, \frac{1}{16})``, the other half of ``Z_\sigma``.

````julia
mirrored(t, L) = periodic_boundary_conditions(InfiniteMPO([t]), L; inverse_braiding = true)
push!(runs, ("L = 23, charge σ, inverse braiding", 23, IsingAnyon(:σ), mirrored, [1, 9, 17, 25, 33, 41, 49] ./ 16));
````

````julia
# tick labels as fractions, e.g. 1/16
fraction(x) = (r = rationalize(float(x)); isone(denominator(r)) ? string(numerator(r)) : "$(numerator(r))/$(denominator(r))")

fig = Figure(; size = (900, 700))
for (k, (title, L, sector, close_ring, theoretical)) in enumerate(runs)
    λs, spins = ring_spectrum(close_ring, L; sector)
    ax = Axis(
        fig[fldmod1(k, 2)...]; title, xlabel = "conformal spin s", ylabel = "scaling dimension Δ",
        yticks = (theoretical, fraction.(theoretical))
    )
    hlines!(ax, theoretical; color = :gray, linestyle = :dash, linewidth = 0.8)
    scatter!(ax, spins, scaling_dimensions(λs, L))
end
fig
````

![](figure-2.png)

## The ring around an anyon flux

A ring of anyons has a degree of freedom that an open chain does not have.
In the open chain, the ``\sigma`` lines of a state fuse one after another into a line that ends at the edge, carrying the total charge.
On a ring there is no edge, so that line closes onto itself and runs once around the ring, like a flux through its hole (a).
This flux can be ``1``, ``\psi`` or ``\sigma``, and the states with all three fluxes together describe the periodic Ising model.
The closure through the chain has no room for this line, and each of its even-``L`` sectors above only reached one ``\mathbb{Z}_2`` eigenvalue.
With the flux, both eigenvalues are there, and with them the spin field, which is odd under the spin flip.

To store such a state, we cut the ring open across the flux line (a), which leaves the flux on two extra sites at the ends of the chain, both carrying the same label.
A row of the transfer matrix brings its own virtual ``\sigma`` line to the cut, and closing the ring means fusing that line into the flux, in the same way at both ends (b).
A flux can absorb a ``\sigma`` in four ways, ``1 \to \sigma``, ``\psi \to \sigma``, ``\sigma \to 1`` and ``\sigma \to \psi``, so the closed row is a sum of four ordinary `FiniteMPO`s of length ``L + 2``, one for each way, and no braiding is involved.

```@raw html
<img src="./flux_ring.svg" alt="ring closed around a flux" class="color-invertible" width="90%"/>
```

````julia
function annulus(t, L)
    W = Vect[IsingAnyon](:I => 1, :ψ => 1, :σ => 1) # the 3 possible fluxes
    V = space(t, 1) # one copy of σ in this case
    WV = fuse(W ⊗ V)
    U = unitary(ComplexF64, WV ← W ⊗ V)
    terms = map([(a′, m) for a′ in sectors(WV) for m in 1:dim(WV, a′)]) do (a′, m)
        P_m = zeros(ComplexF64, W ← WV)
        block(P_m, a′)[1, m] = 1 # pick copy m of a′ and put it back into W one by one
        K = P_m * U # fuse the old flux and the line into a′ through channel m alone
        left_end = insertleftunit(K, 1)
        right_end = insertrightunit(transpose(K', ((2, 3), (1,))), 3)
        return FiniteMPO([left_end; fill(t, L); right_end])
    end
    return sum(terms)
end
````

````
annulus (generic function with 1 method)
````

The translation operator is closed in the same way, so `ring_spectrum` works unchanged, with the trivial total charge.

````julia
L = 24
λs, spins = ring_spectrum(annulus, L; num = 24)

levels = [0, 1, 8, 9, 16, 17, 24] ./ 8
fig = Figure()
ax = Axis(
    fig[1, 1]; title = "L = $L, around a flux", xlabel = "conformal spin s", ylabel = "scaling dimension Δ",
    yticks = (levels, fraction.(levels))
)
hlines!(ax, levels; color = :gray, linestyle = :dash, linewidth = 0.8)
positive = real.(λs) .> 0
scatter!(ax, spins[positive], scaling_dimensions(λs[positive], L); marker = :circle, label = "λ > 0")
scatter!(ax, spins[.!positive], scaling_dimensions(λs[.!positive], L); marker = :xcross, label = "λ < 0")
axislegend(ax; position = :rb)
fig
````

![](figure-3.png)

Compared to the closure through the chain, the flux gives:

- the spin field ``(\frac{1}{16}, \frac{1}{16})`` at ``\Delta = \frac18``, with its descendants.
- with it, the complete spectrum of the periodic Ising CFT, ``1``, ``\sigma`` and ``\varepsilon``, in a single calculation.
  The levels of the identity and ``\varepsilon`` coincide with the charge ``1`` spectrum above.

It also loses something:

- Every state has trivial total charge, so ``1``, ``\sigma`` and ``\varepsilon`` can only be told apart by their scaling dimension and spin.
  The twisted sectors do not appear at all and still need the closure through the chain.
- Each row fuses one more ``\sigma`` into the flux, so it maps a flux ``1`` or ``\psi`` to ``\sigma`` and back.
  Every eigenvalue therefore comes with its opposite, and each level appears twice, once with ``\lambda > 0`` and once with ``\lambda < 0``.
- The bond dimension of the closed transfer matrix grows with the number of terms in the sum, and because of the doubling, reaching the same scaling dimension takes about twice as many eigenvalues.

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

