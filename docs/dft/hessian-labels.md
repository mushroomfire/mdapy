# Hessian labels

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#hessian-labels)</p>

A frame of a training set gives one energy and three forces for each atom.
`DFT(hessian=True)` adds the second derivatives of the energy with the positions of the
atoms, the slopes of all the forces, 9N² numbers for N atoms, from the response of the
same field by [perturbation theory](dfpt.md). In a magnet with collinear spins it also
gives how the moment of each atom changes as the atoms move. A potential trained on them
learns the curvature that its phonons and elastic constants come from.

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

The frame needs no equilibrium: the derivatives are those at the positions it has. Every
atom is displaced along x, y and z, so the cost grows with 3N responses, each over the
bands and wave vectors of the field; the labels are meant for cells of some ten atoms. On
one Tesla V100 the example, two atoms with 9 × 9 × 9 wave vectors, takes ten minutes;
silicon at 435 eV with 2 × 2 × 2 takes 14 s for 8 atoms and 131 s for 16, where the field
alone takes 1 to 2 s. The host needs memory too: 2.7 GB for the 16 atoms, 5.8 GB for 32.

With an `electron_temperature` from k<sub>B</sub>T = 3 eV on, the energy has the free gas of
the [electrons above the bands](hot-electrons.md#electrons-above-the-bands), and the forces and
`hessian` do not. The label of very hot frames is as exact as their bands: against the forces of
moved frames, that of two aluminium atoms at 40 000 K was off by 0.004 % with the default `bands`
and by less than 0.001 % with 60.

## Parameters

| Name | Meaning with `hessian=True` |
|---|---|
| `tolerance` | not used for the density: the field goes on until its density changes by less than 1e-12 eV, because an error of the density enters the second derivatives to first order |
| `moment_radius` | needed with `magmoms`: the outer radius, in Å, of the spheres of the moments. Their edge is smooth, from 1/1.2 of the radius on, as with [`constrain_moments`](constraints.md). The spheres must not meet. Use one radius for a whole training set |

The other parameters are those of the [calculator](dft.md#parameters).

## Results

`last` and the `info` of a result hold the labels, and extended XYZ and MDAPY files keep
them to the last digit:

| Entry of `info` | Type | Unit | Meaning |
|---|---|---|---|
| `hessian` | (9N²,) float64 | eV/Å² | the matrix ∂²E/∂u<sub>Ia</sub>∂u<sub>Jb</sub> row after row, rows and columns in the order 1x, 1y, 1z, 2x, …; symmetric. In `last` it is (3N, 3N) |
| `hessian_projected` | bool | | `True`: the part of a shift of all atoms together is taken out ([below](#shifts-of-all-atoms)) |
| `moment_response` | (N, 3N) float64 | Bohr magneton/Å | with `magmoms`: ∂M<sub>I</sub>/∂u<sub>Jb</sub>, the change of the moment of atom I |
| `dft` → `hessian` | dict | | how the label was made |

With spin the column `magmoms` holds the moments of the same smooth spheres, those that
`moment_response` is the change of, and `mforces` is zero: the moments are free. The dict
`info["dft"]["hessian"]` holds

| Key | Unit | Meaning |
|---|---|---|
| `method` | | `"perturbation theory"` |
| `unit`, `order` | | `"eV/Å²"` and `"1x 1y 1z 2x 2y 2z ..."`: the unit of `hessian`, and the order of its rows and columns |
| `moments` | | with `magmoms`: `"relaxed"`, the moments follow the atoms ([below](#relaxed-moments)) |
| `moment_response_of` | | with `magmoms`: `"magmoms"`, the column of the moments that `moment_response` is the change of; not `sphere_moment`, whose spheres have a sharp edge |
| `kpoints` | | the mesh of the wave vectors of the electrons |
| `irreducible_displacements` | | the displacements whose response was solved, 3N with `DFT(hessian=True)` |
| `asr_residual` | eV/Å² | the largest absolute value, over atoms I and directions a and b, of the sum over all atoms J of Φ(Ia, Jb), where Φ is the matrix as the response gives it: before the projection and before it is made symmetric. Ia is the displacement whose response was solved |
| `sym_error` | eV/Å² | the largest absolute difference between Φ and its transpose |
| `density_crossing` | eV/Å² | how much of the response comes from points where the density of a spin crosses zero; above 0.05 the calculator warns ([molecules and surfaces](dfpt.md#molecules-and-surfaces)) |
| `moment_mean_residual` | Bohr magneton/Å | with `magmoms`: the largest absolute value, over I and b, of the mean over J of ∂M<sub>I</sub>/∂u<sub>Jb</sub>, which was taken out |
| `largest_moment_response` | Bohr magneton/Å | with `magmoms`: the largest absolute element of `moment_response` |
| `radius`, `inner_radius` | Å | with `magmoms`: the outer and inner radius of the spheres |

## Relaxed moments

The moments of a magnet are free: as the atoms move, they go along to where the energy is least.
`moment_response` is this change, dM<sub>I</sub>/du<sub>Jb</sub> in Bohr magnetons/Å, and
`hessian` holds the second derivatives with the moments relaxed, not at fixed moments. A
potential of the positions alone compares with it directly. A potential that has the moments as
variables must eliminate them before it compares: with E(u, M) and the condition ∂E/∂M = 0,

$$
\Phi = E_{uu} - E_{uM}\,E_{MM}^{-1}\,E_{Mu}, \qquad
\frac{\mathrm dM}{\mathrm du} = -E_{MM}^{-1}\,E_{Mu}.
$$

The same follows without an inverse from its forces at $(u \pm h v,\ M \pm h M' v)$, with
$M' = \mathrm dM/\mathrm du$ from the label: their central difference is $-\Phi v$.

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
[`replicate`](../structures/build/transform.md) does, with the columns and the `info` of a DFT
result: `energy`, `virial` and `magnetization` are those of the supercell, and `hessian`,
`hessian_projected` and `moment_response` mean what they mean for `DFT(hessian=True)`, with
the same units, order and projection.

| Frame | Use |
|---|---|
| a crystal, perfect or strained, or with the atoms of its cell off their sites, repeated | `hessian(supercell)` |
| any other: atoms displaced each in its own way, defects, liquids, molecules | `DFT(hessian=True)` |

`supercell` is one count or three. The mesh of the field, `kpoints`, must be a multiple of
`supercell` along each vector: 16 × 16 × 16 for the cell is 8 × 8 × 8 for its 2 × 2 × 2 supercell.
The settings in `info["dft"]["arguments"]` are those of the frame: this mesh of the supercell,
the `bands` of all its cells, and `magmoms`, repeated for every atom if they were given atom
by atom. `info["dft"]["hessian"]` says how
the label was made: its `method` ends with "unfolded from the wave vectors of the cell", `cell`
holds what was computed, with its `atoms`, `repeats`, `kpoints`, `bands` and `magmoms`, and
`irreducible_displacements` counts the displacements solved at all wave vectors.

The label has the symmetry of the crystal exactly. The grid of the density breaks it a little, as
[below](#shifts-of-all-atoms) for the shifts, and `DFT(hessian=True)` of the same supercell, which
takes no symmetry, keeps that part: for two strained cells of iron with the PAW dataset of
pslibrary, at an `encut` of 544 eV and an `ecutrho` eight times that, the two labels differ by up to 0.2 eV/Å², and by 2 × 10⁻⁵ eV/Å² after averaging the
label of `DFT(hessian=True)` over the inversion of the crystal.

## Shifts of all atoms

A crystal moved as a whole keeps its energy, and a force field knows nothing else. The
density of a DFT lives on a grid, though, and its energy changes a little as the atoms move
against the points. The calculator therefore takes the mean over the atoms off the forces,
and `hessian` is the derivative of these forces for the moves that keep the mean position:

$$
\Phi' = P\,\Phi\,P, \qquad P_{Ia,Jb} = \delta_{ab}\left(\delta_{IJ} - \frac{1}{N}\right),
$$

made symmetric. Its rows and columns sum to zero to rounding, and so do the rows of
`moment_response`. For iron, two atoms off their sites, the forces of moved frames are
predicted with a root mean square error, for a move of 1 Å root mean square with the mean
position kept, of

| Pseudopotential of iron | Φ (eV/Å²) | Φ' (eV/Å²) | the derivative itself (eV/Å²) |
|---|---|---|---|
| pslibrary 1.0.0, PAW | 0.38 to 0.46 | 0.004 to 0.005 | 9 to 12 |
| PseudoDojo, norm-conserving | 0.11 to 0.13 | 0.001 | 9 to 11 |
| GBRV 1.5, ultrasoft | 0.006 | 0.0002 | 12 to 15 |

`asr_residual` tells how large the part of the grid was. It depends on the pseudopotential
and its grid, here for the same two atoms with PBE:

| Pseudopotential of iron | `encut` (eV) | `ecutrho` / `encut` | `asr_residual` (eV/Å²) |
|---|---|---|---|
| pslibrary 1.0.0, PAW | 544 | 8, 12, 20 | 1.01, 0.52, 0.19 |
| PseudoDojo, norm-conserving | 544 | 4, 6, 8 | 0.19, 0.03, 0.004 |
| GBRV 1.5, ultrasoft | 680 | 8, 12, 16 | 0.03, 0.05, 0.04 |

Its cause is a density too hard for the grid, above all in the gradient correction of
exchange and correlation: with GBRV's iron it is at least 13 times smaller with LDA than with PBE.
Above 0.5 eV/Å² the calculator warns. A higher `ecutrho` brings it down for the PAW dataset,
slowly, and for the norm-conserving file, but not for GBRV's, where it is small already;
where it matters, try a higher `ecutrho` first and a norm-conserving pseudopotential second.

The projection removes the shift alone. The moves of the atoms against each other keep the
curvature that the grid gives them, in the forces as in `hessian`: the two agree with each
other, and both are off from those of a dense grid. For PAW datasets of pslibrary, two atoms
off their sites, `hessian` less that of `ecutrho` / `encut` = 28, root mean square over its
elements and the largest:

| `ecutrho` / `encut` | iron, `encut` 544 eV (eV/Å²) | NiAl, `encut` 680 eV (eV/Å²) |
|---|---|---|
| 8 | 0.12, 0.27 | 0.19, 0.35 |
| 12 | 0.06, 0.12 | 0.08, 0.17 |
| 16 | 0.04, 0.12 | 0.04, 0.09 |
| 20 | 0.02, 0.05 | 0.01, 0.03 |

The elements themselves are 2.3 and 3.5 eV/Å² root mean square. The default `ecutrho` of
eight times `encut` is thus too low for accurate labels with these datasets. Choose it by
`asr_residual`: at 0.1 to 0.2 eV/Å² the rest was 0.01 to 0.02 here.

## Errors

- `InvalidParameter` before the field, by name, for what the response does not take:
  spinors (noncollinear `magmoms`, `spin_orbit`, `spin_spiral`), r2SCAN, HSE06 and the
  functionals of the electron temperature, DFT+U (`hubbard`), `constrain_moments`,
  `relax_moments`, `total_magnetization`, `excitation`, `charge`, `dipole_correction`, and
  a `comm` of several processes.
- `InvalidParameter` with `magmoms` without `moment_radius`, or with spheres that meet.
- `InvalidParameter` from `hessian(supercell)` for the same settings, for a supercell that is not
  positive integers, and for a mesh that is not a multiple of it.
- `CalculationFailed` when the field or the response does not converge. With
  [`rescue=True`](scf.md#rescuing-a-field) the field is tried with other settings first, but
  its moments are not relaxed: a held field is no ground state.
