# Unfolded bands

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · under development: see [How it was checked](verification.md)</p>

The bands of a supercell, of an alloy or a crystal with a defect,
fold into its small Brillouin zone. `unfold` carries them back onto a path through the
zone of the primitive cell: at each wave vector of that path every state of the
supercell, with its spectral weight, the part of it that has the translational
symmetry of the primitive cell at that wave vector. `unfold` is a method of an
`ElectronicStructure`, the result of [`electronic_structure(system, dft)`](electronic-structure.md); `structure` below is one.

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = build_crystal("diamond", 5.431, elements="Si")
primitive = primitive_cell(silicon)
cell = build_crystal("diamond", 5.431, elements="Si", repeat=(2, 1, 1))
elements = list(cell["element"])
elements[0] = "C"  # one carbon atom among 16
alloy = cell.with_columns(element=elements)

structure = electronic_structure(alloy, DFT(400.0, kspacing=0.25, smearing="fixed"))
unfolded = structure.unfold(primitive, "fcc", points=31, bands=40)
a = unfolded.spectral(np.linspace(-13.0, 5.0, 1801))  # (1, P, 1801) per eV
with plot.style():
    fig, ax = plot.figure("single")
    plot.unfolded_bands(unfolded, ax=ax, size=6.0)
    ax.set_ylim(-13, 5)
    plot.save(fig, "images/electronic-unfolded", formats=("png",))
```

![Unfolded bands of carbon in silicon](images/electronic-unfolded.png)

*The bands of 15 silicon atoms and one carbon atom unfolded onto the path of silicon's
primitive cell, each state a dot of area proportional to its weight: along most of the
path the bands of silicon, as on the first picture; near X, L and W the bands of
silicon split, and faint states with little weight anywhere lie between them.*

`primitive` is the primitive cell whose lattice vectors the box of the system is an
integer combination of, here `primitive_cell` of the crystal without its defect;
`path`, `points` and `bands` are those of `band_structure` in that cell. `bands`
counts the bands of the supercell, a multiple of those of the primitive cell: 40 here
for 16 atoms, the 32 occupied and 8 empty.

| Attribute or method | Type | Meaning |
|---|---|---|
| `k` | (P, 3) float64 | the wave vectors, in units of the reciprocal lattice vectors of the primitive cell |
| `distances` | (P,) float64 | their distance along the path in 1/Å |
| `energies` | (S, P, B) float64 | the energies of the supercell in eV relative to `fermi`, ascending at each wave vector |
| `weights` | (S, P, B) float64 | the spectral weight of each state, from 0 to 1 |
| `fermi` | float64 | the Fermi level in eV |
| `labels` | tuple of (float64, str) | the distance and label of each special point |
| `spectral(energies, sigma=0.05)` | (S, P, F) float64 | the spectral function, the weights of the states with a Gaussian of width `sigma` eV each, per eV |

In a perfect crystal the weights are 0 or 1: each state of the supercell is a state
of the primitive cell at one of the wave vectors that fold onto its own, and the
weights of a state over those wave vectors add up to 1. A defect mixes them, and the
weights spread. The states of a degenerate set share their weights equally.
`plot.unfolded_bands(unfolded, ax=None, color=None, size=4.0)` draws each state of a
weight above 1 % as a dot of area `size` times its weight in points², with spin up and
down in two colors.

## Definition

The spectral weight of a state $\psi_{n\mathbf K} = \sum_{\mathbf G} c_n(\mathbf K +
\mathbf G)\, e^{i(\mathbf K + \mathbf G)\cdot\mathbf r}$ of the supercell at a wave
vector $\mathbf k$ of the primitive cell that folds onto $\mathbf K$ is

$$
P_{n\mathbf K}(\mathbf k) = \frac{\sum_{\mathbf g} |c_n(\mathbf k + \mathbf g)|^2}
{\sum_{\mathbf G} |c_n(\mathbf K + \mathbf G)|^2},
$$

the sum above over the reciprocal lattice vectors $\mathbf g$ of the primitive cell,
those of the plane waves of the state that are $\mathbf k$ plus one of them
([Popescu and Zunger (2012)](../reference/references.md#popescu2012)). With
ultrasoft and PAW pseudopotentials the coefficients are those of the smooth part of
the state. The spectral function is
$A(\mathbf k, E) = \sum_n P_{n\mathbf K}(\mathbf k)\, \delta(E - \varepsilon_n(\mathbf K))$,
each delta function a Gaussian of width `sigma`.
