# Unfolded bands

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

To compute an alloy or a crystal with a defect, you need a supercell. The Brillouin zone
of the supercell is small, and the bands fold into it, so they can no longer be compared
with the bands of the perfect crystal. `unfold` maps them back onto a path through the
Brillouin zone of the primitive cell.

At each wave vector of this path, `unfold` returns every state of the supercell with its
spectral weight. The weight is the part of the state that has the translational symmetry
of the primitive cell at this wave vector. `unfold` is a method of the
`ElectronicStructure` that [`electronic_structure(system, dft)`](electronic-structure.md)
returns:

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

*The bands of 15 silicon atoms and one carbon atom, unfolded onto the path of the
primitive cell of silicon. Each dot is a state, and its area is proportional to the
weight. Along most of the path, the dots follow the [bands of silicon](bands.md). Near X,
L and W these bands split. The faint dots between them are states with little weight
anywhere.*

## Parameters

`unfold(primitive, path, *, points=51, bands=None)`

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `primitive` | System | | the primitive cell. The box vectors of the supercell must be integer combinations of its lattice vectors. In the example, it is the `primitive_cell` of the crystal without its defect |
| `path` | str or sections | | the path in the Brillouin zone of `primitive`, as for [`band_structure`](bands.md) |
| `points` | int32 | 51 | the number of wave vectors on each line of the path, including both ends |
| `bands` | int32 | as in the self-consistent calculation | the number of bands of the supercell. The supercell has several times as many bands as the primitive cell: for the 16 atoms here, 32 are occupied, and `bands=40` adds 8 empty ones |

## Results

`unfold` returns an `UnfoldedBandStructure`. In the table, S is the number of spins, P the
number of wave vectors, B the number of bands and F the number of energies.

| Attribute or method | Type | Meaning |
|---|---|---|
| `k` | (P, 3) float64 | the wave vectors, in units of the reciprocal lattice vectors of the primitive cell |
| `distances` | (P,) float64 | their distance along the path in 1/Å |
| `energies` | (S, P, B) float64 | the energies of the supercell in eV relative to `fermi`, ascending at each wave vector |
| `weights` | (S, P, B) float64 | the spectral weight of each state, from 0 to 1 |
| `fermi` | float64 | the Fermi level in eV |
| `labels` | tuple of (float64, str) | the distance and label of each special point |
| `spectral(energies, sigma=0.05)` | (S, P, F) float64 | the spectral function per eV: the weights of the states, each broadened by a Gaussian of width `sigma` in eV |

**What the weights mean.** In a perfect crystal, the weight of a state that is not
degenerate is 0 or 1. The state is then a state of the primitive cell at one of the wave
vectors that fold onto its own wave vector. Over all these wave vectors, the weights of a
state add up to 1. A defect mixes the states of different wave vectors, so the weights
spread. Degenerate states share their weights equally, so in a perfect crystal only the
sum over them is a whole number.

**Plotting.** `plot.unfolded_bands(unfolded, ax=None, color=None, size=4.0)` draws each
state with a weight above 1 % as a dot. The area of the dot in points² is `size` times the
weight. Spin up and spin down have different colors.

## Errors

`unfold` raises `InvalidParameter` when:

- the box is not a supercell of `primitive`;
- [`band_structure`](bands.md) would refuse `path`, or `points` is below 2;
- `bands` is below 1;
- the calculator uses `constrain_moments`.

It raises `CalculationFailed` when a band does not converge.

## Definition

Let
$\psi_{n\mathbf K} = \sum_{\mathbf G} c_n(\mathbf K + \mathbf G)\, e^{i(\mathbf K + \mathbf G)\cdot\mathbf r}$
be a state of the supercell, and $\mathbf k$ a wave vector of the primitive cell that
folds onto $\mathbf K$. The spectral weight of the state at $\mathbf k$ is

$$
P_{n\mathbf K}(\mathbf k) = \frac{\sum_{\mathbf g} |c_n(\mathbf k + \mathbf g)|^2}
{\sum_{\mathbf G} |c_n(\mathbf K + \mathbf G)|^2},
$$

where the sum in the numerator runs over the reciprocal lattice vectors $\mathbf g$ of the
primitive cell. It thus includes only those plane waves of the state whose wave vector is
$\mathbf k$ plus such a vector ([Popescu and Zunger
2012](../reference/references.md#popescu2012)). With ultrasoft and PAW pseudopotentials,
the coefficients are those of the smooth part of the state.

The spectral function is
$A(\mathbf k, E) = \sum_n P_{n\mathbf K}(\mathbf k)\, \delta(E - \varepsilon_n(\mathbf K))$,
where each delta function is replaced by a Gaussian of width `sigma`.
