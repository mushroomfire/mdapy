# Bands and densities of states

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

Bands show which energies the electrons of a crystal can have at each wave vector, and the
density of states counts how many states there are at each energy. MDAPY computes both
from a single self-consistent calculation. You run it once with
[`electronic_structure(system, dft)`](electronic-structure.md), which returns an
`ElectronicStructure`, called `structure` below. Its method `energies` computes the bands
at any wave vector, `band_structure` along a path through the Brillouin zone, and `dos`
the density of states. This example plots the last two for silicon:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
structure = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
structure.energies([0.5, 0.5, 0.5])  # eV relative to the Fermi level, at X
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # states per eV of the cell, 14 × 14 × 14 wave vectors

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.electronic_bands(bands, ax=left)
    plot.electronic_dos(dos, ax=right)
    plot.save(fig, "images/electronic-silicon", formats=("png",))
```

![Electronic structure of silicon](images/electronic-silicon.png)

*The bands of silicon along Γ–X–U|K–Γ–L–W–X, computed with PBE, and the density of states
beside them.*

[Electronic structure](electronic-structure.md) shows the same for aluminium, for iron,
and the bands of tungsten with spin-orbit coupling.

## Band structures

`path` works as for the [phonons](../properties/phonons.md). You can set it in three ways:

- `"auto"` finds the standard path of any crystal from its symmetry, with
  [seekpath](https://seekpath.readthedocs.io).
- `"sc"`, `"fcc"`, `"bcc"` or `"hexagonal"` is the standard path of that lattice. The
  crystal must have the orientation that `build_crystal` gives it, but the cell may be
  primitive or not.
- A list of sections is a path of your own, such as
  `[[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))], ...]`, with each wave vector in units of the
  reciprocal vectors of your cell.

Be careful when you copy a path of your own from a table, because the numbers depend on
the cell. In the primitive cell of an fcc lattice from `primitive_cell`, X is (0.5, 0.5,
0.5) and not the (0.5, 0, 0.5) of textbooks, whose primitive vectors are different.
`points` is the number of wave vectors on each line, including both ends.

| Attribute | Type | Meaning |
|---|---|---|
| `k` | (P, 3) float64 | the wave vectors |
| `distances` | (P,) float64 | the distance along the path in 1/Å |
| `energies` | (S, P, B) float64 | the energies in eV relative to `fermi`, ascending at each wave vector |
| `fermi` | float64 | the Fermi level in eV; `energies + fermi` are the eigenvalues |
| `labels` | tuple of (float64, str) | the distance and the label of each special point; where the path jumps, both labels are joined, as in `"U\|K"` |

## Densities of states

`dos` computes the energies on a mesh of wave vectors through Γ and turns them into a
density of states. It uses the linear tetrahedron method, or, if you set `sigma`, a
Gaussian of that width in eV for each state.

**The mesh.** `mesh` is the number of wave vectors along each reciprocal lattice vector.
The default is the smallest mesh with at most 0.15 1/Å (2π included) between neighbours.
It depends on the lengths of the reciprocal vectors and therefore on the cell you choose.
The primitive cell of silicon with vectors at 60° to each other gets 14 × 14 × 14, while
the one from `primitive_cell` above, with angles of 90° and 120°, gets 16 × 14 × 14. A
mesh that the symmetry maps onto itself, like the first, needs the fewest wave vectors.

**Symmetry.** If symmetry operations of the self-consistent field relate several wave
vectors, MDAPY solves only one of them. The same is true for k and −k, which have the same
energies even without any symmetry of the crystal. Noncollinear moments, and any moments
with spin-orbit coupling, are the exception, because they break time reversal. MDAPY then
uses the magnetic group, in which an operation relates k to R^T k, or, combined with time
reversal, to −R^T k. Without symmetry it solves both k and −k.

**The energies.** `energies` sets where the density is computed. The default is 1001
energies, from 0.5 eV (plus 3 `sigma`) below the lowest band up to the lowest energy of
the highest band. Above that, states of higher bands would be missing.

| Attribute | Type | Meaning |
|---|---|---|
| `energies` | (F,) float64 | energies in eV relative to `fermi` |
| `dos` | (S, F) float64 | states per eV in the whole cell; with collinear spin, up first and then down, otherwise both spins together |
| `fermi` | float64 | the Fermi level of the self-consistent field in eV |
| `mesh` | (3,) int32 | the number of wave vectors along each reciprocal lattice vector |

Up to the Fermi level, the density of states integrates to the number of electrons in the
cell, as accurately as the mesh allows. For the two atoms of silicon this is 8. The Fermi
level is the one of the self-consistent field, with its own mesh and smearing, so a finer
mesh for the density of states places the states slightly differently around it.

If you want the two to agree exactly, use `smearing="gaussian"` in the calculator, and for
`dos` the same mesh and Gaussians of width $\sigma_\text{SCF}/\sqrt 2$. The density of
states then integrates to exactly the number of electrons, and with spin the difference of
the two spins is the magnetization.

To draw the results, use `plot.electronic_bands(bands, ax=None, color=None)` and
`plot.electronic_dos(dos, ax=None)` from
[`mdapy.visualization.plot`](../analysis/visualization/plots.md). The density of states is
drawn with the energy axis upward, so that you can put it beside the bands.

## Electrons at a temperature

In a metal, heat excites electrons from below the Fermi level to above it. This adds to
the free energy, the entropy and the heat capacity of the crystal, and most where the
density of states at the Fermi level is high. `thermal` computes these contributions per
atom at each temperature, together with the chemical potential that keeps the number of
electrons constant. It uses the density of states of the self-consistent field and assumes
that the temperature does not change it. The [quasi-harmonic
approximation](../properties/quasi-harmonic.md) can add the result to the free energy of
the vibrations at each volume.

<!-- skip-test -->
```python
import numpy as np

from mdapy import units

aluminium = primitive_cell(build_crystal("fcc", 4.04, elements="Al"))
dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
hot = electronic_structure(aluminium, dft).thermal(np.arange(0, 3001, 250))
hot.free_energy  # eV per atom: -0.0028 at 750 K, -0.044 at 3000 K
hot.heat_capacity / units.BOLTZMANN  # Boltzmann constants per atom: 0.17 at 1500 K
```

`thermal` uses the linear tetrahedron method on a mesh through Γ, with `mesh` wave vectors
along each reciprocal lattice vector. The default is the smallest mesh with at most 0.05
1/Å between neighbours. It is finer than for `dos`, because integrals over the Fermi
surface converge only with the square of the spacing. The bands must also reach 20 kT
above the chemical potential at the highest temperature, where the occupations are
e<sup>−20</sup>. If they do not, `thermal` solves more bands and tries again, up to six
times in all.

| Attribute | Type | Meaning |
|---|---|---|
| `temperatures` | (T,) float64 | the temperatures in K |
| `free_energy` | (T,) float64 | the free energy of the excited electrons in eV per atom, 0 at 0 K |
| `energy` | (T,) float64 | the energy of the excited electrons in eV per atom, 0 at 0 K |
| `entropy` | (T,) float64 | the entropy in eV/K per atom |
| `heat_capacity` | (T,) float64 | the heat capacity at constant volume in eV/K per atom |
| `chemical_potential` | (T,) float64 | the chemical potential of the electrons in eV relative to `fermi` |

## Definition

The density of states of a cell is

$$
g_s(E) = \frac{2}{S}\,\frac{1}{K}\sum_{\mathbf k, n} \delta(E - \varepsilon_{n s}(\mathbf k)),
$$

where $\varepsilon_{ns}(\mathbf k)$ is the energy of band $n$ of spin $s$ at the wave
vector $\mathbf k$ of a mesh of $K$ wave vectors, $S$ is the number of spins, and $\delta$
is the Dirac delta function. Without spin each state holds two electrons. A spinor holds
one, and $2/S$ is then replaced by 1.

The linear tetrahedron method divides each cell of the mesh into six tetrahedra around its
shortest main diagonal and spreads each delta function over the tetrahedra between
the energies at their corners, interpolated linearly inside
([Lehmann and Taut (1972)](../reference/references.md#lehmann1972),
[Blöchl et al. (1994)](../reference/references.md#blochl1994), without the correction of the
second paper). With `sigma`, each delta function is a Gaussian
$\exp(-(E - \varepsilon)^2/2\sigma^2)/(\sigma\sqrt{2\pi})$; Quantum ESPRESSO's
`degauss` is $\sqrt 2\,\sigma$.

The thermal properties follow from a density of states $g(E)$, summed over the spins, that
does not change with the temperature. This is Mermin's free energy ([Mermin
(1965)](../reference/references.md#mermin1965)) at a fixed density. The occupation is
$f(E) = 1/(e^{(E - \mu)/kT} + 1)$, and the chemical potential $\mu(T)$ keeps the number of
electrons, $\int g f\, dE = \int_{-\infty}^{E_F} g\, dE$. Then

$$
U = \int g E f\, dE - \int_{-\infty}^{E_F} g E\, dE, \qquad
S = -k \int g \left[f \ln f + (1 - f) \ln (1 - f)\right] dE, \qquad
F = U - TS, \qquad C_V = \frac{dU}{dT},
$$

MDAPY computes these integrals with the trapezoidal rule, within 20 $kT$ of $E_F$ and
$\mu$. The steps are a hundredth of $kT$, at most 1 meV, and the density of states is
interpolated between its points, which are 2 meV apart.2 meV apart.
