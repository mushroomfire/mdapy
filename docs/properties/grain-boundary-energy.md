# Grain boundary energy

The orientation of two grains and the plane between them do not yet determine a [grain
boundary](../structures/build/grain-boundaries.md). The grains can still slide along each
other, and the boundary can contain more or fewer atoms. Each choice relaxes to another
structure with another energy. `grain_boundary_energy` tries many of them for a cubic or a
hexagonal crystal, relaxes each with the calculator, and returns the structure of lowest
energy.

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

You cannot skip the search, because the starts relax to very different energies:

```python
import numpy as np

np.sort(result.energies)[[0, -1]]  # J/m², the lowest and the highest of the starts
```

This draws the relaxed boundary, with the atoms colored by their [centro-symmetry
parameter](../analysis/csp.md):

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

*The relaxed boundary Σ5 (310) of copper, seen along [001]. The atoms at the boundary form a
row of kites. Away from it the parameter is zero, as in the perfect crystal.*

## The crystal first

The crystal must have the lattice constant of the calculator. Otherwise it is strained, and
the energy of the strain is added to that of the boundary. Relax the cell first:

```python
from mdapy.simulation import minimize

crystal = minimize(crystal, copper, cell="isotropic", max_stress=1e-4).system
```

For a hexagonal crystal use `cell="axes"`, which also relaxes c/a. MDAPY warns you if a
stress of the crystal is above 0.1 GPa.

## Twins of hexagonal crystals

For a twin boundary, pass a `TwinBoundary` with the twin plane:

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
| `crystal` | `System` | | | the cubic or hexagonal cell, as for [`build_bicrystal`](../structures/build/grain-boundaries.md#parameters). It must have an inversion center |
| `boundary` | `GrainBoundary` or `TwinBoundary` | | | the [boundary](../structures/build/grain-boundaries.md) |
| `calculator` | `Calculator` | | | any [calculator](../simulation/potentials/calculators.md) that gives energies, forces and the virial |
| `spacing` | float64 | `0.7` | Å | the largest distance between two shifts of the grains that are tried |
| `repeat` | 2 int32 | `(1, 1)` | | the number of periods of the boundary in the cell, along both directions |
| `thickness` | float64 | `30.0` | Å | the thickness of each grain in the search |
| `max_force` | float64 | `1e-3` | eV/Å | the largest force left after the final relaxations |
| `max_steps` | int32 | `10000` | | the largest number of steps of each relaxation |

### How it searches

The starts differ in three ways:

- **The shift.** The second grain is shifted along the boundary. The shifts form a grid over
  the period of the boundary, and those that are equivalent by symmetry are left out.
- **The cut.** If the crystal can be cut between different planes, all cuts are tried.
- **The number of atoms.** In a crystal of one kind of atoms, atoms at the boundary are
  removed one by one. The first start removes just enough that no two atoms are closer than
  half the nearest distance of the crystal. The last one removes a whole lattice plane more,
  after which the same boundaries come again.

Each start is relaxed with [`minimize(cell="c")`](../simulation/minimize.md). The grains can
then move apart and slide, while the lattice in the plane of the boundary stays that of the
crystal. The boundaries of lowest energy are relaxed again to `max_force`, with grains twice
as thick. The lowest of these energies is the result.

### How fine the search must be

The number of starts grows with the period of the boundary, with `repeat` and with the
number of atoms in a plane. For six boundaries of copper, iron and tungsten, a `spacing` of
0.7 Å and one of 0.35 Å gave the same energies to 0.1 mJ/m².

Covalent crystals need a finer grid, because only few starts reach the structures without
broken bonds. For Σ5 (310) of silicon with the potential of Tersoff (1988), the search gives
1.09, 0.654 and 0.632 J/m² at 1.0, 0.7 and 0.35 Å. Reduce `spacing` until the energy no
longer changes.

## Results

The function returns a `GrainBoundaryResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `energy` | float64 | J/m² | the lowest energy found per area, with grains of twice `thickness` |
| `energy_ev` | float64 | eV/Å² | the same energy in other units |
| `excess_volume` | float64 | Å | the volume that the boundary adds, per area |
| `translation` | (2,) float64 | Å | the shift of the second grain in the relaxed structure, within one period. The shift with which its search began is in `translations` |
| `removed` | int32 | | the number of atoms removed at the boundary |
| `fraction` | float64 | | the same number as a fraction of a lattice plane, from 0 to 1, without whole planes |
| `area` | float64 | Å² | the area of the boundary |
| `converged` | bool | | whether the energy changes by less than 5 mJ/m², or less than 1 %, when the grains become twice as thick |
| `thickness_change` | float64 | J/m² | this change: the energy with the thicker grains minus that with `thickness` |
| `system` | `System` | | the relaxed structure with the `grain` column. It contains two equivalent boundaries |
| `translations` | (C, 2) float64 | Å | the shift of each start before the relaxation |
| `removals` | (C,) int64 | | the atoms removed in each start |
| `energies` | (C,) float64 | J/m² | the energy of each start after the relaxation; NaN if it failed |
| `excess_volumes` | (C,) float64 | Å | the excess volume of each start after the relaxation |

If `converged` is `False`, you also get a warning. Use a larger `thickness` then.

## Limits

- **The true energy may be lower.** The search returns the lowest structure that it tried,
  so its energy is an upper bound. For Σ5 (310) and (210) of copper, Frolov et al. found
  split kites in simulations at high temperature, with 0.911 and 0.936 J/m². For (210) this
  is lower than the kites found here, and this search does not find them. Use [Grain boundary
  structure search](grain-boundary-search.md) for them.
- **Some boundaries rebuild over several periods**, and a cell of one period cannot contain
  such a structure. With a larger `repeat` it can, and a part of a lattice plane can be
  removed. However, all starts from which only whole planes are removed still repeat with
  the period, and so do the structures to which they relax.
- **Thin grains** can give wrong energies in `energies`, down to zero. The box contains two
  boundaries, which can attract each other, move and meet, and then leave a perfect crystal
  or a single slab. The twin {10-12} of magnesium does this in grains of 15 Å. The final
  result is not affected, because MDAPY rejects a structure in which a boundary has moved
  over the center of a grain.
- **The temperature is 0 K.**
- **The potentials of `EAM.zhou`** end near the fifth shell of fcc without going to zero, so
  their energies have steps of about 0.1 mJ/m².

## Compounds

A compound needs an inversion center, as rock salt, CsCl and L1<sub>2</sub> have. Zinc
blende has none. The two boundaries in the box would then be different, and only the mean of
their energies would be defined.

For a compound no atoms are removed, and only cuts that keep the composition are tried. The
energy of a boundary with another composition would depend on the chemical potentials of the
elements.

## Checks

We compared copper, with the potential of [Mishin et al.
2001](../reference/references.md#mishin2001), with the kites of [Frolov et al.
2013](../reference/references.md#frolov2013):

| Boundary | Energy (J/m²) | Published | Excess volume (Å) | Published |
|---|---|---|---|---|
| Σ5 (310) | 0.9048 | 0.9047 | 0.316 | 0.316 |
| Σ5 (210) | 0.9511 | 0.951 | 0.322 | 0.322 |

The twins of zirconium use the potential of Mendelev and Ackland (2007), with a = 3.234 Å
and c/a = 1.598. The published values are from [MacKain et al.
2017](../reference/references.md#mackain2017):

| Twin | Energy (J/m²) | Published |
|---|---|---|
| {10-11} | 0.150 | 0.150 |
| {11-22} | 0.210 | 0.209 |
| {10-12} | 0.265 | 0.264 |
| {11-21} | 0.144 | 0.144 |

For silicon with the potential of Tersoff (1988), the published values are from Lazebnykh
and Mysovsky ([arXiv:1308.3802](https://arxiv.org/abs/1308.3802)). For Σ5 (310) they give
0.63 J/m², and the search gives 0.632 J/m² with a `spacing` of 0.35 Å. For Σ3 (211) and Σ29
(520) the search does not find their structures: they give 0.69 and 0.77 J/m², and the
search in the cell of one period gives 0.96 and 1.02 J/m² with a `spacing` of 0.7 Å.

We also relaxed the same starts with the same potentials in LAMMPS (`fix box/relax` along z,
xz and yz), for boundaries of copper and silicon and for the four twins in an hcp crystal.
The energies agree with those of MDAPY to 10<sup>-5</sup> J/m² or better. The coherent twin
has the same energy as [`twin_lamellae`](../structures/build/polycrystals.md) after a
relaxation.

## Errors

`InvalidParameter` is raised when

- the crystal is not the cell that the boundary needs, or has no inversion center;
- no cut keeps the composition of a compound;
- `spacing`, `thickness` or `max_force` is not positive.

`CalculationFailed` is raised when no start relaxes, for example because `max_steps` is too
small, or when the two boundaries met in all of them.

## Definition

The relaxed box has the energy $E$, the volume $V$ and $N$ atoms, and contains two
boundaries of area $A$. The crystal has the energy $e$ and the volume $v$ per atom. The
energy and the excess volume of the boundary are

$$
\gamma = \frac{E - N e}{2A}, \qquad [V] = \frac{V - N v}{2A}.
$$

## See also

- [Grain boundary structure search](grain-boundary-search.md) also anneals the starts, in larger
  cells and with any number of atoms at the boundary.
- [Grain boundaries](../structures/build/grain-boundaries.md) describes how to build them.
- [Defect energies](defect-energies.md) covers surfaces and stacking faults.
