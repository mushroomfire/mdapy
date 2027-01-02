# Exchange between all magnetic atoms

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#exchange-between-all-magnetic-atoms)</p>

`pair_exchange` computes the exchange interactions J between all magnetic atoms of a cell. The magnet may be
an antiferromagnet, a ferrimagnet, an alloy or a ferromagnet. All J follow from one self-consistent
calculation of the magnetic cell, without supercells and without [spin spirals](spin-spirals.md).

Use the result for [spin waves](../properties/spin-waves.md), for a [Monte Carlo
simulation](../simulation/spin-monte-carlo.md) of the moments, or for [spin-lattice
dynamics](../simulation/spin-lattice.md).

The example is MnO. Below 120 K its manganese moments form an antiferromagnet, in which planes of parallel moments
alternate along [111]. The crystal is then slightly compressed along this direction:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT, SpinHamiltonian
from mdapy.properties.magnetism import pair_exchange, spin_waves
from mdapy.visualization import plot

# the magnetic cell of MnO: two manganese atoms with opposite moments
squeeze = (np.eye(3) - 0.005) / 0.985 ** (1 / 3)  # along [111], at constant volume
cell = 4.445 * np.array([[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]]) @ squeeze  # Å
places = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
crystal = mdapy.System(places @ cell, mdapy.Box(cell), elements=["Mn", "Mn", "O", "O"])
dft = DFT(1200.0, kpoints=(6, 6, 6), smearing="gaussian", sigma=0.05, tolerance=1e-8,
          magmoms=[5, -5, 0, 0], hubbard={"Mn": ("3d", 4.0)}, pseudopotentials="pseudo-dojo")  # fmt: skip
result = pair_exchange(crystal, dft, mesh=3, log="exchange.log")

print(result.shells.select("first", "second", "distance", "count", "J", "J_bare"))

# the spin waves
model = SpinHamiltonian(result, cutoff=7.0)
waves = spin_waves(result.system, model)
path = [[("Γ", (0, 0, 0)), ("Z", (0.5, 0.5, 0.5)), ("F", (0.5, 0.5, 0)),
         ("Γ", (0, 0, 0)), ("L", (0.5, 0, 0))]]  # fmt: skip
with plot.style():
    fig, ax = plot.figure("single")
    plot.band_structure(waves.band_structure(path), ax=ax)
    plot.save(fig, "images/pair-exchange-mno", formats=("png",))
```

The first rows of the table, in meV:

| `first` | `second` | `distance` (Å) | `count` | `J` | `J_bare` |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 3.127 | 6 | −4.21 | −3.71 |
| 0 | 0 | 3.159 | 6 | −3.45 | −2.78 |
| 1 | 1 | 3.159 | 6 | −3.45 | −2.78 |
| 0 | 1 | 4.445 | 6 | −2.84 | −3.12 |
| 0 | 0 | 5.399 | 6 | −0.03 | 0.00 |

![Spin waves of MnO](images/pair-exchange-mno.png)

*Spin waves of MnO with PBE and U = 4 eV, from J. Each line is two waves, one for each direction of the moments. The structure is that of
[Jacobsson et al. (2013)](../reference/references.md#jacobsson2013).*

`first` and `second` are rows of `result.system`, which contains only the magnetic atoms. Atoms 0 and 1 have
opposite moments. A negative J favors opposite moments.

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | System | | the magnetic cell |
| `calculator` | DFT | | the calculator of the magnetic order, with `magmoms` as numbers. The atoms with a moment there are the magnetic ones |
| `mesh` | int32 or (3,) int32 | | number of wave vectors along each reciprocal lattice vector. It must divide the number of k-points |
| `follow` | str or tuple of str | `()` | elements whose moments are [induced](#atoms-that-are-not-held) by the others |
| `bands` | int32 | `None` | number of bands of each spin. By default ten for each band that holds electrons, and at least 100 |
| `log` | str, path or stream | `None` | where to write one line per wave vector. Each line is flushed |

## J and J_bare

The energy is that of the classical Heisenberg model for the unit vectors **e** along the actual moments. Every pair is
counted twice, the sizes of the moments are inside J, and J > 0 is ferromagnetic:

$$
E = -\sum_{i \ne j} J_{ij}\, \mathbf{e}_i \cdot \mathbf{e}_j
$$

`pair_exchange` gives two numbers for each pair, which answer two different questions.

- **`J`**: the moments of the atoms are held at small angles to their axis, and all other electrons follow until the energy is lowest. This
  is the energy of a small turn of the moments, and the energy that [`constrain_moments`](constraints.md) finds.
  [`SpinHamiltonian`](../simulation/spin-lattice.md#parameters) and `spin_waves` take this J.
- **`J_bare`**: the field inside each atom turns as a whole, and nothing follows. This is the magnetic force theorem, which most papers
  on exchange interactions from DFT use ([Solovyev (2021)](../reference/references.md#solovyev2021) discusses both). Compare it with their values.

The two can be far apart:

| Crystal | Pair | `J` (meV) | `J_bare` (meV) |
|---|---|---:|---:|
| iron, LDA | first neighbors | 14.3 | 15.2 |
| | second neighbors | 11.4 | 8.7 |
| iron, PBE | first neighbors | 9.0 | 13.9 |
| | second neighbors | 15.8 | 11.1 |
| FeCo, LDA | Fe–Co, first neighbors | 38.8 | 25.2 |
| | Fe–Fe, second neighbors | −3.1 | 2.4 |

The two also differ for long waves. In iron with LDA, the wave (0 0 ⅛) costs 16.1 meV per atom with `J` and 19.0 meV with
`J_bare`. The magnetization inside an atom does not turn exactly as one: its change also contains a small dipole, which grows with the wave
vector. `J` lets this dipole follow and `J_bare` does not, so the two also give different stiffnesses of the spin waves.

Which of the two is nearer to measured magnons of high energy is not settled, and MDAPY has not been compared with such a
measurement. To use `J_bare`, pass the bonds yourself:

<!-- skip-test -->
```python
bonds = result.bonds
vectors = bonds.select("x", "y", "z").to_numpy()  # Å
types = bonds.select("first", "second").to_numpy() + 1
couplings = 1e-3 * bonds["J_bare"].to_numpy()  # eV
bare = SpinHamiltonian((vectors, couplings, types), cutoff=7.0)
```

!!! warning "Papers use other conventions"
    Many papers write E = Σ J **S** · **S** with the spins S, count each pair once, and choose the other sign. Their J
    becomes −J S² / 2 here. With pairs counted twice it becomes −J S².

### Why `exchange` gives other numbers

[`exchange`](exchange.md) turns the moments by large angles, up to 180° between neighbors, and the sizes of the moments
change on the way. `pair_exchange` turns them by infinitely small angles away from the order that you compute. If a magnet
followed the Heisenberg model exactly, both would agree. Iron does not:

| Wave vector | `exchange`, spiral (meV) | from `J` (meV) | from `J_bare` (meV) |
|---|---:|---:|---:|
| (0 0 ⅛) | 15.6 | 16.7 | 21.6 |
| (0 0 ¼) | 79.0 | 47.1 | 68.4 |
| (0 0 ½), N | 240.8 | 159.4 | 181.4 |
| (½ ½ −½), H | 504.4 | 127.4 | 207.6 |

*Energy per atom of a flat spiral in bcc iron with PBE, 16³ k-points: computed by `exchange`, and from the interactions of `pair_exchange`.*

Only for the longest wave, in which neighbors turn by at most 45° against each other, does `J` give about the energy of the spiral. In the spirals N and H the moments of iron also shrink, by 21 % and 43 %.

So J belongs to the magnetic order it was computed in. Do not use the J of a ferromagnet for an antiferromagnet of the same crystal.
In MnO with +U the model works better. The ferromagnet lies 158 meV per magnetic cell above the antiferromagnet, and J of the antiferromagnet predicts 163 meV.

## Atoms that are not held

**Nonmagnetic atoms**, such as the oxygen of MnO, get no moment in `magmoms`. They have no J. Their electrons
follow the moments of the magnetic atoms, and the superexchange through them is contained in J.

**Induced moments.** Platinum in FePt has a moment only because iron polarizes it. Give it a moment in `magmoms`, and name it in `follow`:

<!-- skip-test -->
```python
a, c = 2.726, 3.793  # Å
alloy = mdapy.System(
    np.array([[0, 0, 0], [a / 2, a / 2, c / 2]]),
    mdapy.Box(np.diag([a, a, c])),
    elements=["Fe", "Pt"],
)
dft = DFT(1200.0, kpoints=(12, 12, 8), smearing="gaussian", sigma=0.1, tolerance=1e-8,
          magmoms={"Fe": 3.0, "Pt": 0.4}, pseudopotentials="pseudo-dojo")  # fmt: skip
result = pair_exchange(alloy, dft, mesh=4, follow="Pt")
```

The platinum then turns as the iron atoms make it turn, its part of the energy is in the J between the iron atoms, and its moment
is added to theirs in `result.system`. `pair_exchange` warns when an atom that is held has a moment below 0.3 μ<sub>B</sub>.

## Choosing the settings

**Mesh and k-points.** A mesh of N wave vectors along a vector can tell J apart only within a supercell of N cells. J that reach
farther are folded onto those inside. Insulators need few wave vectors, metals many: compare two meshes before
you use J beyond the second neighbors. The k-points must be a multiple of the mesh. Metals need k-points as dense as
for a [magnetic anisotropy](magnetic-anisotropy.md).

**Bands.** The default number of bands gives the J of near neighbors to better than 2 %. More bands cost time and memory. [How it was checked](verification.md#how-the-defaults-were-chosen) has the numbers.

**Spheres.** The moments are held in spheres around the atoms, those of `constrain_moments`. The `moment_radius` of the calculator changes their radius.

**Time and memory.** The example above takes 6 minutes on an NVIDIA V100, almost all of it for the six wave vectors that symmetry leaves. Iron with one atom in the cell, 16³ k-points and a mesh of 8
takes 5 minutes. The time grows with the number of k-points, with the number of wave vectors, and steeply with the size of the cell. The full matrix of the plane waves is diagonalized at every k-point, so
a cell with more than about 10 000 plane waves needs a GPU with much memory.

## Results

`pair_exchange` returns a `PairExchange`, whose arrays are read-only:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `system` | System | | the magnetic atoms. `magmoms` are their moments, with all space divided among them, and their sum is the magnetization of the cell. Each atom has its own `type` |
| `shells` | polars.DataFrame | | one row for each group of bonds that symmetry makes equivalent, nearest first: `first`, `second`, `n1`, `n2`, `n3`, `x`, `y`, `z`, `distance` of one of the bonds, `count` (int32, how many `first` has), `J`, `J_bare`, `pair_energy` (2 J) and `inside` (bool, see below) |
| `bonds` | polars.DataFrame | | every bond, in both directions: `first`, `second` (int32, rows of `system`), `n1`, `n2`, `n3` (int32, the cell of the second atom), `x`, `y`, `z` (Å, the vector to it), `distance` (Å), `J` and `J_bare` (meV) |
| `moments` | (N,) float64 | Bohr magneton | the moments in the spheres, which are held |
| `waves` | (Q, 3) float64 | | the wave vectors, in fractions of the reciprocal lattice vectors |
| `matrices` | (Q, N, N) complex128 | meV | the Fourier sum of `J` at each of `waves` |
| `sum_rule` | float64 | meV | by how much a turn of all moments together misses the energy zero. What the bands left out would add is mostly an interaction of each atom with itself, which is part of no J |
| `bands`, `mesh` | int32, (3,) int32 | | the bands of each spin and the mesh that were used |

A bond on the boundary of the supercell of the mesh shares its J with its images at the same distance, and `inside` is then False.

## Errors

`pair_exchange` raises `InvalidParameter` in these cases:

- the calculator is not `DFT`, has no `magmoms`, or has a setting that is not supported: spin-orbit coupling, moments as vectors, spin spirals, `"r2scan"`,
  `"hse"`, ultrasoft or PAW pseudopotentials, `constrain_moments`, `relax_moments`, `total_magnetization`, `charge`, `electron_temperature`, an excitation, or the
  smearings `"methfessel-paxton"` and `"marzari-vanderbilt"`;
- the box is not periodic in all directions;
- the mesh does not divide the k-points;
- `follow` names an element without a moment, or all magnetic elements;
- the bands are too few to hold the electrons, or they do not fit the memory of the GPU.

It warns when a small turn of the moments lowers the energy. The magnetic order is then not the ground state of these
interactions, and `spin_waves` refuses it. The result is still returned, because its J tell which order the moments prefer.

## How it is computed

MDAPY computes the bands in the potential of the collinear calculation, and from them the response of the magnetization across the axis to a small change of the
field. The electrons of an atom can turn by an angle that varies inside the atom. This variation is described by smooth functions with spherical harmonics up to l = 4.
For PBE and PBEsol the change of the exchange-correlation field contains the gradients, as in [noncollinear
calculations](noncollinear.md). With `hubbard` the occupations of the orbitals turn too. `J` follows from the response when the moments are held, as proposed
by [Solovyev (2021)](../reference/references.md#solovyev2021), and `J_bare` in plane waves as by
[Durhuus et al. (2023)](../reference/references.md#durhuus2023).
