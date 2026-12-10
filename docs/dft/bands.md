# Bands and densities of states

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · under development: see [How it was checked](verification.md)</p>

`energies` gives the bands of a crystal at any wave vector, `band_structure` along a
path through its Brillouin zone and `dos` its density of states, all from the potential
of one self-consistent field, with no new field for each wave vector. They are methods of an `ElectronicStructure`, the result of [`electronic_structure(system, dft)`](electronic-structure.md), which runs the self-consistent field once; `structure` below is one. The
bands and the density of states of silicon:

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

*The bands of silicon along Γ–X–U|K–Γ–L–W–X with PBE, and the density of states
beside them.* [Electronic structure](electronic-structure.md) shows those of aluminium,
iron and tungsten with spin-orbit coupling.

## Band structures

`path` is that of the [phonons](../properties/phonons.md): `"auto"` for
the standard path of any crystal from its symmetry by
[seekpath](https://seekpath.readthedocs.io), `"sc"`, `"fcc"`, `"bcc"` or
`"hexagonal"` for that of the lattice in the orientation `build_crystal` gives, or
the sections of a path by hand, `[[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))], ...]`,
each wave vector in the reciprocal vectors of the cell given. These depend on the
cell: in the primitive cell of an fcc lattice from `primitive_cell` X is
(0.5, 0.5, 0.5), not the
(0.5, 0, 0.5) of textbooks, whose primitive vectors differ, so a path copied from a
table may be wrong; the named paths are right for any cell in the orientation
`build_crystal` gives, primitive or not.
`points` is the number of wave vectors on each line, its ends included.

| Attribute | Type | Meaning |
|---|---|---|
| `k` | (P, 3) float64 | the wave vectors |
| `distances` | (P,) float64 | their distance along the path in 1/Å |
| `energies` | (S, P, B) float64 | the energies in eV relative to `fermi`, ascending at each wave vector |
| `fermi` | float64 | the Fermi level in eV; `energies + fermi` are the eigenvalues |
| `labels` | tuple of (float64, str) | the distance and label of each special point; where the path breaks, the two labels join, as in `"U\|K"` |

## Densities of states

The energies on a mesh through Γ of `mesh` wave vectors
along each reciprocal lattice vector give the density by the linear tetrahedron
method, or with a Gaussian of width `sigma` eV for each state. The default mesh is
the smallest with at most 0.15 1/Å (2π included) between neighbors along each
reciprocal lattice vector. It follows the lengths of the reciprocal vectors, and so
the choice of the cell: 14 × 14 × 14 for the primitive cell of silicon whose vectors
make 60° with each other, 16 × 14 × 14 for that of `primitive_cell` above, whose
vectors make 90° and 120°. A mesh that the symmetry maps onto itself, as the first,
needs the fewest wave vectors solved. Only one wave vector of each
set that the symmetry operations of the self-consistent field relate is solved,
and of k and −k one, which have the same energies; without the symmetry, k and −k
alone. Magnetized spinors break time reversal: their sets are those of the magnetic
group, k related to R^T k by an operation and to −R^T k by one joined with time
reversal, and without the symmetry k and −k are both solved.
`energies` are where the density is given, by default 1001 from 0.5 eV
(and 3 `sigma`) below the lowest band to the lowest energy of the highest band:
above that, states of higher bands are missing.

| Attribute | Type | Meaning |
|---|---|---|
| `energies` | (F,) float64 | energies in eV relative to `fermi` |
| `dos` | (S, F) float64 | states per eV of the cell; with collinear spin, up then down, else both spins together |
| `fermi` | float64 | the Fermi level of the self-consistent field in eV |
| `mesh` | (3,) int32 | the number of wave vectors along each reciprocal lattice vector |

Below the Fermi level the density holds the electrons of the cell, to the accuracy
of the mesh: 8 for the two atoms of silicon, whose gap is empty. The Fermi level is
that of the self-consistent field, on its own mesh and with its smearing; a finer
mesh for the density of states places the states a little differently around it.
Gaussians of width $\sigma_\text{SCF}/\sqrt 2$ on the mesh of the field, with
`smearing="gaussian"`, hold its occupations exactly: their integral up to the Fermi
level is the number of electrons, and with spin the difference of the two its
magnetization.

`plot.electronic_bands(bands, ax=None, color=None)` and
`plot.electronic_dos(dos, ax=None)` of
[`mdapy.visualization.plot`](../analysis/visualization/plots.md) draw them, the density with
the energies upward to put beside the bands.

## Electrons at a temperature

In a metal, heat excites electrons from below the Fermi
level to above it, which adds to the free energy, the entropy and the heat capacity of the
crystal, most where the density of states at the Fermi level is high. `thermal` gives
them per atom at each temperature, with the chemical potential that keeps the number of
electrons, from the density of states of the self-consistent field, which the temperature
does not change; the [quasi-harmonic approximation](../properties/quasi-harmonic.md) adds them to those
of the vibrations at each volume:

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

The density of states comes by the linear tetrahedron method, on a mesh through Γ of
`mesh` wave vectors along each reciprocal lattice vector, by default the fewest with at
most 0.05 1/Å between neighbors: finer than that of `dos`, because the integrals over
the Fermi surface converge only as the square of the spacing. The bands must reach 20 kT
above the chemical potential at the highest temperature, where the occupations are
e<sup>−20</sup>; where those of the field do not, `thermal` solves half as many more, as
often as it takes, up to six times.

| Attribute | Type | Meaning |
|---|---|---|
| `temperatures` | (T,) float64 | the temperatures in K |
| `free_energy` | (T,) float64 | the free energy of the excited electrons in eV per atom, 0 at 0 K |
| `energy` | (T,) float64 | their energy in eV per atom, 0 at 0 K |
| `entropy` | (T,) float64 | their entropy in eV/K per atom |
| `heat_capacity` | (T,) float64 | their heat capacity at constant volume in eV/K per atom |
| `chemical_potential` | (T,) float64 | the chemical potential of the electrons in eV relative to `fermi` |

## Definition

The density of states of a cell is

$$
g_s(E) = \frac{2}{S}\,\frac{1}{K}\sum_{\mathbf k, n} \delta(E - \varepsilon_{n s}(\mathbf k)),
$$

where $\varepsilon_{ns}(\mathbf k)$ is the energy of band $n$ of spin $s$ at the wave
vector $\mathbf k$ of a mesh of $K$, $S$ the number of spins (each state holds two
electrons without spin; of spinors one, $2/S$ then 1), and $\delta$ the Dirac delta
function. The linear
tetrahedron method divides each cell of the mesh into six tetrahedra around its
shortest main diagonal and spreads each delta function over the tetrahedra between
the energies at their corners, interpolated linearly inside
([Lehmann and Taut (1972)](../reference/references.md#lehmann1972),
[Blöchl et al. (1994)](../reference/references.md#blochl1994), without the
correction of the latter). With `sigma`, each delta function is a Gaussian
$\exp(-(E - \varepsilon)^2/2\sigma^2)/(\sigma\sqrt{2\pi})$; Quantum ESPRESSO's
`degauss` is $\sqrt 2\,\sigma$.

The thermal properties of the electrons are those of a density of states $g(E)$,
summed over the spins, that the temperature does not change, as in Mermin's free energy
([Mermin (1965)](../reference/references.md#mermin1965)) at a fixed density. With the
occupation $f(E) = 1/(e^{(E - \mu)/kT} + 1)$, the chemical potential $\mu(T)$ keeps the
number of electrons, $\int g f\, dE = \int_{-\infty}^{E_F} g\, dE$, and

$$
U = \int g E f\, dE - \int_{-\infty}^{E_F} g E\, dE, \qquad
S = -k \int g \left[f \ln f + (1 - f) \ln (1 - f)\right] dE, \qquad
F = U - TS, \qquad C_V = \frac{dU}{dT},
$$

the integrals by trapezoids a hundredth of $kT$ apart, at most 1 meV, within 20 $kT$
of $E_F$ and $\mu$, of the density of states between its points 2 meV apart.
