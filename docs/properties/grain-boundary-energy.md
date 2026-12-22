# Grain boundary energy

`grain_boundary_energy` finds the structure of a [grain boundary](../structures/build/grain-boundaries.md)
of a cubic or a hexagonal crystal and its energy. The two grains can slide along each other and the boundary
can hold more or fewer atoms, and each choice relaxes to a structure of its own; the function tries
many, relaxes each with the calculator, and keeps the lowest.

```python
from mdapy.build import GrainBoundary, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import grain_boundary_energy

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu")
boundary = GrainBoundary((0, 0, 1), 5, (3, 1, 0))

result = grain_boundary_energy(crystal, boundary, copper, thickness=20)
result.energy  # J/m², about 0.781
result.excess_volume  # Å, about 0.41
result.system  # the relaxed structure
```

The starts relax to very different energies, so one relaxation from the grains as they are cut is not enough:

```python
import numpy as np

np.sort(result.energies)[[0, -1]]  # J/m², the lowest and the highest of the starts
```

The atoms at the boundary, by their
[centro-symmetry parameter](../analysis/csp.md):

```python
from mdapy.identify import CentroSymmetryParameter
from mdapy.transform import replicate
from mdapy.visualization import render, write_png

wide = replicate(result.system, (2, 6, 1))
csp = CentroSymmetryParameter().compute(wide).csp
z = wide["positions"][:, 2]
near = np.abs(z - wide.box.matrix[2, 2] / 2) < 12
write_png(
    "images/grain-boundary-energy.png",
    render(wide, atoms=near, color=csp, colormap="plasma", value_range=(0, 12),
           view="right", box=False, width=1000, height=500, legend="CSP (Å²)"),
)  # fmt: skip
```

![The relaxed boundary](images/grain-boundary-energy.png)

*The relaxed boundary Σ5 (310) of copper seen along [001], a row of kites; the atoms away
from it have the parameter zero of the perfect crystal.*

## The crystal first

The crystal must have the lattice constant of the calculator: strained, it would add the energy of
the strain to that of the boundary. Relax the cell first:

```python
from mdapy.simulation import minimize

crystal = minimize(crystal, copper, cell="isotropic", max_stress=1e-4).system
```

For a hexagonal crystal use `cell="axes"`, which relaxes c/a too. A stress of the crystal above
0.1 GPa gives a warning.

## Twins of hexagonal crystals

```python
from mdapy.build import TwinBoundary

potential = EAM.zhou(["Mg"])
magnesium = build_crystal("hcp", 3.209, c=5.211, elements="Mg")
magnesium = minimize(magnesium, potential, cell="axes", max_stress=1e-4).system
twin = grain_boundary_energy(
    magnesium, TwinBoundary((1, 1, -2, 2)), potential, thickness=20, spacing=1.0
)
twin.energy  # J/m², about 0.106
```

## Parameters

`grain_boundary_energy(crystal, boundary, calculator, *, spacing=0.7, repeat=(1, 1), thickness=30.0, max_force=1e-3, max_steps=10000)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the cubic or hexagonal cell, as for [`build_bicrystal`](../structures/build/grain-boundaries.md#parameters), with an inversion center |
| `boundary` | `GrainBoundary` or `TwinBoundary` | | | the [boundary](../structures/build/grain-boundaries.md) |
| `calculator` | `Calculator` | | | any [calculator](../simulation/potentials/calculators.md) with energies, forces and the virial |
| `spacing` | float64 | `0.7` | Å | the largest distance between the translations tried |
| `repeat` | 2 int32 | `(1, 1)` | | periods of the boundary in the cell |
| `thickness` | float64 | `30.0` | Å | the thickness of each grain in the search |
| `max_force` | float64 | `1e-3` | eV/Å | the convergence of the last minimizations |
| `max_steps` | int32 | `10000` | | the largest number of steps of each minimization |

The starts are the translations of the second grain on a grid over the period of the boundary,
without those that symmetry makes alike; every way to cut the crystal between two of its
planes; and, for one kind of atoms, 0 to a whole lattice plane of atoms
removed, after which the boundaries repeat. Each start relaxes with
[`minimize(cell="c")`](../simulation/minimize.md), in which the grains come apart and slide
while the plane keeps the lattice of the crystal. The lowest relax again with grains of twice the
thickness, to `max_force`, and the least of these is the result.

The number of starts grows with the period of the boundary, `repeat` and the atoms of a plane.
The energies of six boundaries of copper, iron and tungsten were the same to 0.1 mJ/m² with
a `spacing` of 0.7 and 0.35 Å. Covalent crystals need a finer grid, as few starts reach the
structures without broken bonds: Σ5 (310) of silicon with the potential of Tersoff (1988) gives
1.09, 0.654 and 0.632 J/m² at 1.0, 0.7 and 0.35 Å. Lower the `spacing` until the energy stays.

## Results

A `GrainBoundaryResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `energy` | float64 | J/m² | the least energy found per area, with grains of twice `thickness` |
| `energy_ev` | float64 | eV/Å² | the same |
| `excess_volume` | float64 | Å | the volume the boundary adds, per area |
| `translation` | (2,) float64 | Å | the shift of the second grain in the relaxed structure, to a period; where the search began is in `translations` |
| `removed` | int32 | | atoms removed at the boundary |
| `fraction` | float64 | | the same as a fraction of a lattice plane, from 0 to 1 |
| `area` | float64 | Å² | the area of the boundary |
| `converged` | bool | | whether twice the thickness changes the energy by less than 5 mJ/m² or 1 % |
| `thickness_change` | float64 | J/m² | that change |
| `system` | `System` | | the relaxed structure, with the `grain` column and two like boundaries |
| `translations` | (C, 2) float64 | Å | the shift with which each start began |
| `removals` | (C,) int64 | | the atoms removed in each start |
| `energies` | (C,) float64 | J/m² | the energy to which each start relaxed; NaN where it failed |
| `excess_volumes` | (C,) float64 | Å | the excess volume of each start, relaxed |

With `converged` false there is a warning: raise `thickness`.

## Limits

- The energy is the least of the structures tried, so an upper bound of the true one. For copper,
  Frolov et al. found with simulations at high temperature the split kites of Σ5 (310) and
  (210), at 0.911 and 0.936 J/m²: that of (210) is lower than the kites found here, and this
  search does not find it.
- Some boundaries rebuild over several periods, which a cell of one period cannot hold. With
  `repeat` the cell is larger, and a part of a plane of atoms can be removed; the starts with
  whole planes still repeat with the period, and so do the structures they relax to.
- In thin grains the two boundaries of the box can lower each other's energy, or move, meet and leave
  the perfect crystal or one slab, as those of the twin {10-12} of magnesium do in grains of 15 Å.
  `energies` then holds values that are too low, down to zero. The result does not: a structure
  in which a boundary has swept over the center of a grain is not taken.
- The temperature is 0 K.
- The potentials of `EAM.zhou` end near the fifth shell of fcc without going to zero, so the energies carry steps
  of some 0.1 mJ/m².

## Compounds

A compound needs an inversion center, as in rock salt, CsCl and L1<sub>2</sub>; without one, as in
zinc blende, the two boundaries of the box differ and only the mean of their energies is
defined. No atoms are removed, and only the cuts that keep the composition are tried: a boundary
with other atoms than the crystal has an energy that depends on their chemical potentials.

## Checks

Copper with the potential of [Mishin et al. 2001](../reference/references.md#mishin2001), against
the kites of [Frolov et al. 2013](../reference/references.md#frolov2013):

| Boundary | Energy (J/m²) | Published | Excess volume (Å) | Published |
|---|---|---|---|---|
| Σ5 (310) | 0.9048 | 0.9047 | 0.316 | 0.316 |
| Σ5 (210) | 0.9511 | 0.951 | 0.322 | 0.322 |

The twins of zirconium with the potential of Mendelev and Ackland (2007), a = 3.234 Å and c/a = 1.598,
against [MacKain et al. 2017](../reference/references.md#mackain2017):

| Twin | Energy (J/m²) | Published |
|---|---|---|
| {10-11} | 0.150 | 0.150 |
| {11-22} | 0.210 | 0.209 |
| {10-12} | 0.265 | 0.264 |
| {11-21} | 0.144 | 0.144 |

Σ5 (310) of silicon with the potential of Tersoff (1988) gives 0.632 J/m² with a `spacing` of
0.35 Å, where Lazebnykh and Mysovsky ([arXiv:1308.3802](https://arxiv.org/abs/1308.3802)) give
0.63. For Σ3 (211) and Σ29 (520) they give 0.69 and 0.77 J/m², and the search in the cell of one period
0.96 and 1.02 at 0.7 Å: it does not find their structures.

From the same start and with the same potential, LAMMPS (`fix box/relax` along z, xz and yz) relaxes
boundaries of copper and silicon and the four twins in an hcp crystal to the same energies as MDAPY, to 10<sup>-5</sup> J/m² or better. The coherent twin has the energy of
[`twin_lamellae`](../structures/build/polycrystals.md) relaxed.

## Errors

It raises `InvalidParameter` for a crystal that is not the cell the boundary needs or has no inversion center, for
a compound whose composition no cut keeps, and for a `spacing`, `thickness` or `max_force`
that is not positive; `CalculationFailed` when no start relaxes, such as with too few `max_steps`, or when the two
boundaries met in all of them.

## Definition

With $E$ and $V$ the energy and the volume of the relaxed box of $N$ atoms and two boundaries of
area $A$, and $e$ and $v$ the energy and the volume per atom of the crystal,

$$
\gamma = \frac{E - N e}{2A}, \qquad [V] = \frac{V - N v}{2A}
$$

are the energy and the excess volume of the boundary.

## See also

- [Grain boundaries](../structures/build/grain-boundaries.md), to build them.
- [Defect energies](defect-energies.md), for surfaces and stacking faults.
