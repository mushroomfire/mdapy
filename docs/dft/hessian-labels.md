# Hessian labels

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#hessian-labels)</p>

A frame of a training set usually contains one energy and three force components for each
atom. `DFT(hessian=True)` adds the Hessian, the second derivatives of the energy with
respect to the positions of the atoms. For N atoms these are 9N² numbers, which tell how
every force changes when any atom moves. A potential trained on them learns the curvature
of the energy, on which its phonons and elastic constants depend. In a magnet with
collinear spins, the label also tells how the moment of each atom changes as the atoms
move.

The derivatives come from [perturbation theory](dfpt.md), after a single self-consistent
calculation. The example labels a strained cell of iron with displaced atoms, writes it to
a file and reads the labels back:

<!-- skip-test -->
```python
import numpy as np

from mdapy import io
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.mlip import perturb

frame = perturb(
    build_crystal("bcc", 2.87, elements="Fe"), 1, displacement=0.1, strain=0.02, seed=1
)[0]
dft = DFT(1200.0, magmoms={"Fe": 2.5}, moment_radius=0.8, hessian=True)
labelled = dft.compute(frame, ("energy", "forces", "virial")).attach(frame)
io.write("iron.xyz", labelled)

read = io.read("iron.xyz")
hessian = np.reshape(read.info["hessian"], (6, 6))  # eV/Å²: 1x 1y 1z 2x 2y 2z
response = read.info["moment_response"]  # Bohr magnetons per Å, a row for each atom
read.info["dft"]["hessian"]  # how the label was made
```

The atoms need not be at equilibrium, because the derivatives are computed at the positions
that the frame has.

**Cost.** The calculator displaces every atom along x, y and z, so it solves 3N responses,
each over all bands and k-points. The labels are therefore meant for cells of some ten
atoms. The times below are for one Tesla V100:

- The example, two atoms with 9 × 9 × 9 k-points, takes ten minutes.
- Silicon with an `encut` of 435 eV and 2 × 2 × 2 k-points takes 14 s for 8 atoms and 131 s
  for 16. The self-consistent calculation alone takes 1 to 2 s.

The memory of the host is used too, 2.7 GB for the 16 atoms and 5.8 GB for 32.

**Hot electrons.** With an `electron_temperature` of k<sub>B</sub>T = 3 eV or more, the
energy includes the free gas of the [electrons above the
bands](hot-electrons.md#electrons-above-the-bands), but the forces and `hessian` do not. The
label of a very hot frame is therefore as exact as its bands. We compared it with the
forces of moved frames for two aluminium atoms at 40 000 K: it was off by 0.004 % with the
default `bands`, and by less than 0.001 % with 60 bands.

## Parameters

| Name | Meaning with `hessian=True` |
|---|---|
| `tolerance` | does not set how far the density converges. The self-consistent iteration goes on until the density changes by less than 1e-12 eV, because the second derivatives depend on an error of the density to first order |
| `moment_radius` | required with `magmoms`: the outer radius, in Å, of the spheres in which the moments are measured. The spheres have a smooth edge, which begins at 1/1.2 of the radius, as with [`constrain_moments`](constraints.md). They must not touch each other. Use the same radius for a whole training set |

The other parameters are those of the [calculator](dft.md#parameters).

## Results

The labels are in `last` and in the `info` of the result. Extended XYZ and MDAPY files keep
every digit of them:

| Entry of `info` | Type | Unit | Meaning |
|---|---|---|---|
| `hessian` | (9N²,) float64 | eV/Å² | the matrix ∂²E/∂u<sub>Ia</sub>∂u<sub>Jb</sub> row by row, with rows and columns in the order 1x, 1y, 1z, 2x, …. The matrix is symmetric. In `last` it has the shape (3N, 3N) |
| `hessian_projected` | bool | | `True`: the part that comes from a shift of all atoms together has been removed ([below](#shifts-of-all-atoms)) |
| `moment_response` | (N, 3N) float64 | Bohr magneton/Å | with `magmoms`: ∂M<sub>I</sub>/∂u<sub>Jb</sub>, the change of the moment of atom I when atom J moves along b |
| `dft` → `hessian` | dict | | how the label was made |

With spin, the column `magmoms` contains the moments in the same smooth spheres, and
`moment_response` is the change of these moments. The column `mforces` is zero, because the
moments are free. The dict `info["dft"]["hessian"]` contains:

| Key | Unit | Meaning |
|---|---|---|
| `method` | | `"perturbation theory"` |
| `unit`, `order` | | `"eV/Å²"` and `"1x 1y 1z 2x 2y 2z ..."`: the unit of `hessian`, and the order of its rows and columns |
| `moments` | | with `magmoms`: `"relaxed"`, because the moments follow the atoms ([below](#relaxed-moments)) |
| `moment_response_of` | | with `magmoms`: `"magmoms"`, the column whose change `moment_response` describes. It is not `sphere_moment`, whose spheres have a sharp edge |
| `kpoints` | | the mesh of k-points |
| `irreducible_displacements` | | the number of displacements whose response was solved, 3N with `DFT(hessian=True)` |
| `asr_residual` | eV/Å² | how much a shift of all atoms together changes a force, which should be zero. It is the largest absolute value, over atoms I and directions a and b, of the sum of Φ(Ia, Jb) over all atoms J. Here Φ is the matrix that the response yields, before it is projected and made symmetric, and Ia is the displacement whose response was solved |
| `sym_error` | eV/Å² | the largest absolute difference between Φ and its transpose |
| `density_crossing` | eV/Å² | how much of the response comes from points where the density of a spin crosses zero. Above 0.05 the calculator warns ([molecules and surfaces](dfpt.md#molecules-and-surfaces)) |
| `moment_mean_residual` | Bohr magneton/Å | with `magmoms`: the largest absolute value, over I and b, of the mean of ∂M<sub>I</sub>/∂u<sub>Jb</sub> over J, which has been subtracted |
| `largest_moment_response` | Bohr magneton/Å | with `magmoms`: the largest absolute element of `moment_response` |
| `radius`, `inner_radius` | Å | with `magmoms`: the outer and inner radius of the spheres |

## Relaxed moments

The moments of a magnet are free. When the atoms move, the moments change too, to the
values with the lowest energy. `moment_response` is this change,
dM<sub>I</sub>/du<sub>Jb</sub> in Bohr magnetons/Å. `hessian` contains the second
derivatives with the moments relaxed in this way, not at fixed moments.

You can compare a potential that depends only on the positions with `hessian` directly. If
a potential has the moments as variables as well, eliminate them first. With the energy
E(u, M) and the condition ∂E/∂M = 0,

$$
\Phi = E_{uu} - E_{uM}\,E_{MM}^{-1}\,E_{Mu}, \qquad
\frac{\mathrm dM}{\mathrm du} = -E_{MM}^{-1}\,E_{Mu}.
$$

You can also avoid the inverse. Take the forces of the potential at
$(u \pm h v,\ M \pm h M' v)$, with $M' = \mathrm dM/\mathrm du$ from the label. Their
central difference is $-\Phi v$.

## A crystal repeated

A perfect crystal in a cell of one or two atoms says little about its phonons: it holds only
those in which all cells move alike. `hessian(supercell)` of an
[`ElectronicStructure`](electronic-structure.md) gives the label of a larger cell from the
responses of the small one at the wave vectors that the larger cell repeats, as
[`phonons`](dfpt.md) does, with the symmetry of the crystal. The field of the supercell is
never computed:

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

iron = build_crystal("bcc", 2.83, elements="Fe")
dft = DFT(1200.0, kpoints=(16, 16, 16), magmoms={"Fe": 2.5}, moment_radius=0.8)
frame = electronic_structure(iron, dft).hessian(2)  # 2 × 2 × 2 cells, 16 atoms
io.write("iron-16.xyz", frame)
```

The result is a `System`, the cell repeated as
[`replicate`](../structures/build/transform.md) does, with the columns and the `info` of a
DFT result: `energy`, `virial` and `magnetization` are those of the supercell, and
`hessian`, `hessian_projected` and `moment_response` mean what they mean for
`DFT(hessian=True)`, with the same units, order and projection.

Which of the two to use depends on the frame:

| Frame | Use |
|---|---|
| a repeated crystal, which may be strained or have the atoms of its cell off their sites | `hessian(supercell)` |
| any other frame, such as one in which each atom is displaced in its own way, a defect, a liquid or a molecule | `DFT(hessian=True)` |

`supercell` is one count or three. The mesh of the field, `kpoints`, must be a multiple of
`supercell` along each vector: 16 × 16 × 16 for the cell is 8 × 8 × 8 for its 2 × 2 × 2
supercell. The settings in `info["dft"]["arguments"]` are those of the frame: this mesh of
the supercell, the `bands` of all its cells, and `magmoms`, repeated for every atom if
they were given atom by atom.

`info["dft"]["hessian"]` says how the label was made. Its `method` ends with "unfolded
from the wave vectors of the cell". `cell` describes the small cell that was computed,
with its `atoms`, `repeats`, `kpoints`, `bands` and `magmoms`. `irreducible_displacements`
counts the displacements solved at all wave vectors.

The label has the symmetry of the crystal exactly. The grid of the density breaks this
symmetry a little, as it does [below](#shifts-of-all-atoms) for the shifts.
`DFT(hessian=True)` of the same supercell does not use the symmetry and keeps that part.
For two strained cells of iron with the PAW dataset of pslibrary, at an `encut` of 544 eV
and an `ecutrho` eight times that, the two labels differ by up to 0.2 eV/Å². After
averaging the label of `DFT(hessian=True)` over the inversion of the crystal, they differ
by 2 × 10⁻⁵ eV/Å².

## Shifts of all atoms

The energy of a crystal does not change when all its atoms move together, and a force
field always has this property. In a DFT calculation, however, the density is stored on a
grid, and the energy changes a little when the atoms move relative to the grid points. The
calculator therefore subtracts the mean over the atoms from the forces. `hessian` is the
derivative of these forces for moves that keep the mean position,

$$
\Phi' = P\,\Phi\,P, \qquad P_{Ia,Jb} = \delta_{ab}\left(\delta_{IJ} - \frac{1}{N}\right),
$$

made symmetric. Its rows and columns sum to zero to rounding, and so do the rows of
`moment_response`.

The table shows for two iron atoms off their sites how much better Φ' predicts the forces of
moved frames than Φ does. It lists root mean square errors for a move of 1 Å root mean
square that keeps the mean position. The last column shows the size of the derivative
itself:

| Pseudopotential of iron | Φ (eV/Å²) | Φ' (eV/Å²) | the derivative itself (eV/Å²) |
|---|---|---|---|
| pslibrary 1.0.0, PAW | 0.38 to 0.46 | 0.004 to 0.005 | 9 to 12 |
| PseudoDojo, norm-conserving | 0.11 to 0.13 | 0.001 | 9 to 11 |
| GBRV 1.5, ultrasoft | 0.006 | 0.0002 | 12 to 15 |

`asr_residual` tells how large the part caused by the grid was. It depends on the
pseudopotential and on the grid, here for the same two atoms with PBE:

| Pseudopotential of iron | `encut` (eV) | `ecutrho` / `encut` | `asr_residual` (eV/Å²) |
|---|---|---|---|
| pslibrary 1.0.0, PAW | 544 | 8, 12, 20 | 1.01, 0.52, 0.19 |
| PseudoDojo, norm-conserving | 544 | 4, 6, 8 | 0.19, 0.03, 0.004 |
| GBRV 1.5, ultrasoft | 680 | 8, 12, 16 | 0.03, 0.05, 0.04 |

The cause is a density that varies too sharply for the grid. It matters most in the gradient
correction of exchange and correlation: for the iron of GBRV, `asr_residual` is at least 13
times smaller with LDA than with PBE.

The calculator warns when `asr_residual` is above 0.5 eV/Å². A higher `ecutrho` reduces it
slowly for the PAW dataset and quickly for the norm-conserving file. It does not help with
the file of GBRV, for which the residual is already small. If the residual matters to you,
try a higher `ecutrho` first and then a norm-conserving pseudopotential.

**What the projection leaves.** The projection removes only the shift of all atoms. When
atoms move relative to each other, the grid still changes the curvature of the energy. The
forces and `hessian` contain the same error, so they agree with each other, but both
differ from those of a denser grid. The table shows this for two atoms off their sites and
PAW datasets of pslibrary. It lists the difference of `hessian` from that at an `ecutrho`
/ `encut` of 28, first the root mean square over the elements and then the largest:

| `ecutrho` / `encut` | iron, `encut` 544 eV (eV/Å²) | NiAl, `encut` 680 eV (eV/Å²) |
|---|---|---|
| 8 | 0.12, 0.27 | 0.19, 0.35 |
| 12 | 0.06, 0.12 | 0.08, 0.17 |
| 16 | 0.04, 0.12 | 0.04, 0.09 |
| 20 | 0.02, 0.05 | 0.01, 0.03 |

The elements themselves are 2.3 eV/Å² (iron) and 3.5 eV/Å² (NiAl) root mean square. The
default `ecutrho`, eight times `encut`, is therefore too low for accurate labels with these
datasets. Choose `ecutrho` by `asr_residual`: where it was 0.1 to 0.2 eV/Å², the remaining
error was 0.01 to 0.02 eV/Å² here.

## Errors

The calculator raises `InvalidParameter` before the self-consistent calculation

- for settings that the response does not support, which the message names: spinors
  (noncollinear `magmoms`, `spin_orbit`, `spin_spiral`), r2SCAN, HSE06 and the functionals
  that depend on the electron temperature, DFT+U (`hubbard`), `constrain_moments`,
  `relax_moments`, `total_magnetization`, `excitation`, `charge`, `dipole_correction`, and a
  `comm` of several processes;
- when `magmoms` is given without `moment_radius`, or when the spheres meet.

`hessian(supercell)` raises `InvalidParameter`

- for the same settings and spheres;
- when `supercell` is not made of positive integers, or the mesh of k-points is not a
  multiple of it;
- when the box is not periodic in every direction.

Both raise `CalculationFailed` when the self-consistent iteration or the response does not
converge. With [`rescue=True`](scf.md#rescuing-a-field) the calculator first tries other
settings, but not the remedy `"moments"`: a calculation with held moments does not end
exactly in a ground state, which the second derivatives need.
