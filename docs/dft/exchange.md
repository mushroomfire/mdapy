# Exchange interactions

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#exchange-interactions)</p>

`exchange` computes the exchange interactions J of a ferromagnet with one magnetic atom in
the cell. A [spin-lattice model](../simulation/spin-lattice.md) or a [Monte Carlo
simulation](../simulation/spin-monte-carlo.md) of the magnet takes them as input:
`SpinHamiltonian(result, cutoff)`. `exchange` also returns the stiffness of the spin waves and the Curie temperature
in two approximations, the mean field and the random phase approximation. For antiferromagnets
and other magnets with several magnetic atoms in the cell, use [`pair_exchange`](pair-exchange.md).

To find J, `exchange` turns the moments into flat [spin spirals](spin-spirals.md) and
computes their energies on a mesh of wave vectors through Γ. The interactions J are those
of the classical Heisenberg model that has the same energies, one for each star, that is,
for each set of neighbors that symmetry makes equivalent. Each spiral costs one
self-consistent calculation of the primitive cell:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.properties.magnetism import exchange
from mdapy.visualization import plot

# bcc iron in its primitive cell of one atom
a = 2.84  # Å
cell = a / 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
iron = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])
dft = DFT(1200.0, kpoints=(16, 16, 16), smearing="gaussian", sigma=0.1,
          tolerance=1e-8, magmoms={"Fe": 2.2}, pseudopotentials="pseudo-dojo")  # fmt: skip
result = exchange(iron, dft, mesh=8, log="exchange.log")

print(result.shells.head(4))  # J of the first four stars, meV
print(result.stiffness[0, 0], "meV Å²")
print(result.curie_mean_field, result.curie_rpa, "K")

# the spin waves along Γ-H-N-Γ-P
path = np.array(
    [[0, 0, 0], [-0.5, 0.5, 0.5], [0, 0, 0.5], [0, 0, 0], [0.25, 0.25, 0.25]]
)
steps = np.linspace(0.0, 1.0, 41)[:, None]
q = np.concatenate([p + steps * (r - p) for p, r in zip(path[:-1], path[1:])])
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.magnons(q))
    ax.set_xticks(41 * np.arange(5) - [0, 0, 0, 0, 1], ["Γ", "H", "N", "Γ", "P"])
    ax.set_ylabel("spin-wave energy (meV)")
    plot.save(fig, "images/exchange-iron", formats=("png",))
```

![Spin waves of iron](images/exchange-iron.png)

*Spin waves of bcc iron with PBE, from flat spirals on a mesh of 8 × 8 × 8 wave vectors.
The exchange interactions interpolate between the points of the mesh. Towards H the
moments of the spirals shrink (see [Moments that change size](#moments-that-change-size)),
so the energies there belong to the spirals and not to spin waves that could be measured.*

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | System | | the primitive cell, with one magnetic atom |
| `calculator` | DFT | | the calculator of the ferromagnet, with `magmoms` as numbers or vectors and without `spin_spiral` |
| `mesh` | int32 or (3,) int32 | | number of wave vectors of the spirals along each reciprocal lattice vector; the mesh contains Γ |
| `stiffness` | bool | True | also compute spirals of small **q**, for the spin-wave stiffness |
| `log` | str, path or stream | None | where to write one line per spiral, the ferromagnet first, with its wave vector, energy, moment and steps; each line is flushed |

## Choosing the settings

**k-points.** The mesh of k-points must be an even multiple of the mesh of spirals along
each vector, such as 16 for a mesh of 8. Then half of every spiral's wave vector is a
k-point, and each spiral samples the same states as the ferromagnet. The energies of
spirals are only millielectronvolts per atom, so they need meshes as dense as a magnetic
anisotropy does.

**Tolerance.** Because the energies are small differences, give the calculator a
`tolerance` of 1e-8 eV.

**Stiffness.** The stiffness D needs more than J and the Curie temperatures do:

- a higher `encut`, because D is too large when the cutoff is not converged. Raise `encut`
  until D no longer changes; [How it was checked](verification.md#exchange-interactions)
  has the numbers for iron;
- more k-points. D of iron is 216 meV Å² with 16³ k-points, 200 with 24³ and 201 with 32³,
  while J and the Curie temperatures change by 2 % at most. `stiffness_error` is only the
  error of the fit and does not include the error of the k-points.

**Pseudopotential of iron.** The norm-conserving iron of PseudoDojo has too large a
moment. Because D is divided by the moment, it comes out 5 to 8 % lower than with PAW. The
energy of a spiral of eight planes of atoms [hardly
changes](verification.md#iron-with-other-pseudopotentials-and-with-elk). Shorter spirals,
which determine J of the nearest neighbors and the Curie temperatures, were not compared.

## How the spirals are computed

`exchange` first computes the ferromagnet, as spinors with the moment in the plane normal
to z. The spirals turn the moments in the same plane, each starting with the size given in
`magmoms`. The ferromagnet and the spirals therefore have the same kind of bands and the
same exchange and correlation. All of them use no symmetry, a start from free atoms and
one density cutoff, which is the `ecutrho` you set or else the one that the longest wave
vector needs. The other settings are those of your calculator, which `exchange` leaves
unchanged.

Only spirals that the operations of the crystal do not relate are computed. For bcc, these
are 29 of the 512 of an 8 × 8 × 8 mesh, and one of the 29 is the ferromagnet at Γ.

**Spirals of the stiffness.** With `stiffness`, `exchange` adds six spirals of small **q**
along each direction that the operations of the crystal do not relate, which are [100] and
[110] in a cubic crystal. They reach up to 0.15 of the shortest reciprocal lattice vector
and give the stiffness along that direction. The tensor D is the symmetric tensor that
fits all directions and their images best. In a cubic crystal D is a single number, so
[100] and [110] should give the same stiffness. Any difference between them enters
`stiffness_error`.

**Plane waves.** The two spins of a spiral have the wave vectors **k** − **q**/2 and
**k** + **q**/2.

- For the spirals of the mesh, **q**/2 is a k-point. Each spin then has the plane waves
  within the cutoff at its own wave vector. Over the whole mesh these are the plane waves
  of the ferromagnet, and the spiral agrees exactly with its
  [supercell](verification.md#spin-spirals).
- For the spirals of the stiffness, **q**/2 is not a k-point. With the same choice, the
  energy would jump whenever a plane wave crosses the cutoff. Both spins therefore take
  the plane waves of **k** itself. The spiral then has the k-points and plane waves of the
  ferromagnet, and its energy grows smoothly from that of the ferromagnet.

## Results

`exchange` returns an `Exchange`, whose arrays are read-only:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `spirals` | polars.DataFrame | | one row per spiral computed: `q1`, `q2`, `q3` (fractions), `qx`, `qy`, `qz` (1/Å), `energy` (meV per magnetic atom, against the ferromagnet), `moment` (Bohr magneton, the size of the moment in the sphere of the magnetic atom), `weight` (the fraction of the mesh in its star, 0 off the mesh) and `iterations` |
| `shells` | polars.DataFrame | | one row per star of neighbors, nearest first: `n1`, `n2`, `n3` (int32, one vector of the star in lattice coordinates), `x`, `y`, `z` (Å), `distance` (Å), `count` (int32), `J` (meV), `pair_energy` (2 J, meV) and `inside` (bool, see [below](#the-range-of-j)) |
| `stiffness` | (3, 3) float64 or None | meV Å² | the spin-wave stiffness D: a spin wave of small **q** costs **q** · D **q** |
| `stiffness_error` | float64 or None | meV Å² | the largest change of D along a direction when the range or the order of the fit changes, or the largest difference between the tensor and D along a direction, whichever is larger |
| `curie_mean_field` | float64 | K | the Curie temperature in the mean field approximation |
| `curie_rpa` | float64 or None | K | the Curie temperature in the random phase approximation; None, with a warning, when a spiral of the mesh, or the energy interpolated between them, lies at or below the ferromagnet |
| `moment` | float64 | Bohr magneton | the magnetization of the ferromagnet per magnetic atom |
| `moment_change` | float64 | | the largest change of the moment of the magnetic atom over the spirals of the mesh, as a fraction of its moment in the ferromagnet |
| `mesh` | (3,) int32 | | the mesh of spirals |
| `cell` | (3, 3) float64 | Å | the rows of the cell |
| `vectors` | (V, 3) int32 | | every lattice vector of the stars, in lattice coordinates |
| `couplings` | (V,) float64 | meV | J for each of `vectors` |

Two methods evaluate the result at any wave vector, given in fractions of the reciprocal
lattice vectors:

- `energy(q)` returns the energy of a flat spiral in meV per magnetic atom. It is exact at
  the points of the mesh and interpolated by the exchange interactions between them.
- `magnons(q)` returns the energy of the spin wave, 4 `energy(q)` / `moment`, in meV. To see how
  the moments move in it, make [a movie of the spin
  wave](../analysis/visualization/vibrations-and-moments.md#spin-waves). For an anisotropy, a field
  or the intensity of neutrons, pass the result to [`spin_waves`](../properties/spin-waves.md).

### The range of J

J comes from the energies of the mesh by a Fourier sum. A mesh with N wave vectors along a
vector can only tell apart interactions within a supercell of N cells. Interactions beyond
it are folded onto those inside: the J of a star is the sum of J over its images in the
supercells. A star on the boundary of the Wigner–Seitz cell of the supercell shares its J
equally among its images and has `inside` False.

In metals J falls off slowly and changes sign, so the J of the farther stars depend on the
mesh. Compare two meshes, such as 6 and 8, before you use the third star or beyond.

Folding keeps the sum of all J, except for those between an atom and its own images in the
supercells, which drop out. The sum that remains is the mean of the energies of the mesh
and gives the Curie temperature of the mean field. That temperature therefore changes
little with the mesh: iron has 1588 K on 4 × 4 × 4 and 1583 K on 8 × 8 × 8 spirals. The
stiffness comes from its own spirals and not from the sum of J R², which does not converge
in metals.

### Moments that change size

The size of the moments is not held in a spiral, and it changes. In iron with PBE, the
moment in the sphere falls from 2.3 Bohr magnetons in the ferromagnet to 1.8 at N and 1.3
at H. The J of `exchange` describe the energies of flat spirals whose moments relax in
size. [Rosengaard and Johansson (1997)](../reference/references.md#rosengaard1997) also
took theirs from spirals computed with DFT. The J of `exchange` are not the ones for small
rotations of the moments of the ferromagnet. Those come from
[`pair_exchange`](pair-exchange.md#why-exchange-gives-other-numbers) or from the Green function method of
[Pajda et al. (2001)](../reference/references.md#pajda2001). `moment_change` tells how large
the change is, and `exchange` warns above 10 %.

## Energies of single spirals

`spiral_energies(system, calculator, q)` is the function that `exchange` calls. It returns
the energies of flat spirals of any wave vectors relative to the ferromagnet, with **q**
in fractions of the reciprocal lattice vectors. Its cell may contain several magnetic
atoms, each turned by 2π **q** · **x** at its position **x**. The [plane
waves](#how-the-spirals-are-computed) are chosen as above, depending on whether **q**/2 is
a k-point.

The result is a `SpiralEnergies` with

- `waves`, and `cartesian` in 1/Å;
- `energies`, in meV per magnetic atom;
- `moments`, the size of each atom's moment in each spiral, and `ferromagnet`, the sizes
  in the ferromagnet, in Bohr magnetons;
- `magnetization`, the magnetization of the ferromagnet per magnetic atom;
- `magnetic`, a bool per atom that tells which atoms were given a moment;
- `iterations`.

## Errors

`exchange` and `spiral_energies` raise `InvalidParameter` in these cases:

- the calculator is not `DFT`, or has no `magmoms`;
- the calculator has a setting that spirals do not support: spin-orbit coupling, DFT+U,
  `"r2scan"`, `"hse"`, ultrasoft or PAW pseudopotentials, mixed precision,
  `total_magnetization`, or constrained or relaxed moments;
- the wave vectors of `spiral_energies` do not have the shape (Q, 3).

`exchange` also raises `InvalidParameter` in these cases:

- the cell has no magnetic atom, or more than one;
- the mesh is not one or three positive integers, or all three are 1;
- the k-points are not an even multiple of the mesh.

Both functions raise `CalculationFailed` when a spiral does not converge.

`exchange` warns when a spiral lies below the ferromagnet. The ferromagnet is then not the
ground state, and the random phase approximation gives no Curie temperature. It also warns
when only the interpolated energy between the spirals of the mesh falls below the
ferromagnet. Try a finer mesh then.

## Definition

The model is the classical Heisenberg model for the unit vectors **e** of the moments. Every
pair is counted twice, the size of the moments is included in J, and J > 0 is ferromagnetic
([Pajda et al. (2001)](../reference/references.md#pajda2001)):

$$
H = -\sum_{i \neq j} J_{ij}\, \mathbf e_i \cdot \mathbf e_j .
$$

One pair therefore has the coupling 2J. A flat spiral of wave vector **q** costs, per
magnetic atom,

$$
\Delta E(\mathbf q) = J(0) - J(\mathbf q), \qquad
J(\mathbf q) = \sum_{\mathbf R \neq 0} J(\mathbf R) \cos(\mathbf q \cdot \mathbf R),
$$

and on a mesh of $N_q$ wave vectors, the interactions are

$$
J(\mathbf R) = -\frac{1}{N_q} \sum_{\mathbf q} \Delta E(\mathbf q) \cos(\mathbf q \cdot \mathbf R),
\quad \mathbf R \neq 0 .
$$

A spin wave has the energy $\hbar\omega(\mathbf q) = 4\,\Delta E(\mathbf q) / m$, where
$m$ is the moment in Bohr magnetons ([Halilov et al.
(1998)](../reference/references.md#halilov1998)). At small **q** this is
$\hbar\omega = \mathbf q \cdot D\, \mathbf q$. To obtain D along a direction,
$D q^2 + b q^4 + c q^6$ is fitted to the spin-wave energies of the six spirals along it.
The Curie temperatures are those of classical spins:

$$
k_B T_C^{\mathrm{MFA}} = \frac{2}{3} \bigl\langle \Delta E(\mathbf q) \bigr\rangle, \qquad
k_B T_C^{\mathrm{RPA}} = \frac{2}{3} \Bigl\langle \frac{1}{\Delta E(\mathbf q)} \Bigr\rangle^{-1},
$$

with means over the Brillouin zone. The first mean is taken over the spirals of the mesh.
For the second, ΔE is interpolated onto meshes of 32, 64 and 128 wave vectors along each
vector, without Γ, and extrapolated to the infinite mesh.

`exchange` does not support several magnetic atoms per cell, conical spirals, or moments
held at a fixed size, and it adds no corrections to the Curie temperature beyond the
random phase approximation. The [Dzyaloshinskii–Moriya interaction](dmi.md), which
spin-orbit coupling causes, has its own page.
