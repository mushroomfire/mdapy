# Defect energies of copper

A good first check of a potential for a metal is to compute the energies of vacancies,
surfaces and stacking faults. This page does so for copper with the EAM potential of Zhou
et al., and checks that the energies of the vacancy and of the stacking fault have
converged with the size of the cell. The functions themselves are described in [Defect
energies](../properties/defect-energies.md).

## The lattice constant

Every cell on this page is built with the lattice constant of the potential, not with the
measured one. To find it, relax the cubic cell of fcc copper at zero pressure:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

copper = EAM.zhou(["Cu"])
cell = build_crystal("fcc", 3.6, elements="Cu")
relaxed = minimize(cell, copper, cell="isotropic", max_stress=1e-6).system
a = relaxed.box.matrix[0, 0]
round(a, 4)  # 3.615 Å
```

## Vacancies

A vacancy disturbs the atoms around it, and in a small periodic cell it also interacts
with its own images. Therefore, compute the formation energy in larger and larger cells
until it no longer changes. Here the cells have 2 to 5 cubic cells along each side:

```python
from mdapy.properties.defects import vacancy_formation_energy

for n in (2, 3, 4, 5):
    crystal = build_crystal("fcc", a, elements="Cu", repeat=(n, n, n))
    energy = vacancy_formation_energy(crystal, copper).energy
    print(f"{len(crystal):4d} atoms: {energy:.3f} eV")
```

```text
  32 atoms: 1.301 eV
 108 atoms: 1.279 eV
 256 atoms: 1.275 eV
 500 atoms: 1.273 eV
```

With 256 atoms, the energy has converged to a few meV. The measured value is about 1.28
eV.

## Surfaces

For each surface, orient the crystal so that the normal of the surface is along z. The
slab is about 24 Å thick and 8 Å wide, and `surface_energy` opens it with vacuum along z:

```python
from mdapy.properties.defects import surface_energy

faces = {
    "(100)": [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    "(110)": [(0, 0, 1), (1, -1, 0), (1, 1, 0)],
    "(111)": [(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
}
for face, orientation in faces.items():
    unit = build_crystal("fcc", a, elements="Cu", orientation=orientation)
    lengths = np.linalg.norm(unit.box.matrix, axis=1)
    repeat = np.maximum(1, np.round([8.0, 8.0, 24.0] / lengths)).astype(int)
    slab = build_crystal(
        "fcc", a, elements="Cu", orientation=orientation, repeat=tuple(repeat)
    )
    print(f"{face}: {surface_energy(slab, copper).energy:.3f} J/m²")
```

```text
(100): 1.563 J/m²
(110): 1.743 J/m²
(111): 1.501 J/m²
```

The close-packed (111) surface has the lowest energy and the open (110) surface the
highest, as is usual for fcc metals.

## Stacking faults

The generalized stacking fault energy is the energy needed to slip the upper half of a
crystal over the lower half on a (111) plane. Along [11-2], it first rises to a maximum,
the unstable stacking fault energy. At one third of the period, a/6 [11-2], it reaches a
local minimum, the intrinsic stacking fault.

The atoms relax only along the normal of the fault, and the cell determines how much room
they have for this. The following code compares two kinds of cells, with 9 to 36 (111)
planes: crystals that are periodic along the normal, and slabs between two free surfaces.
The energy of the surfaces cancels in the difference:

```python
import mdapy as mp
from mdapy.properties.defects import stacking_fault_energy

partial_period = [a * np.sqrt(6) / 2, 0, 0]  # [11-2]
for n in (3, 6, 9, 12):
    periodic = build_crystal(
        "fcc", a, elements="Cu", orientation=faces["(111)"], repeat=(1, 2, n)
    )
    slab = periodic.with_box(mp.Box(periodic.box.matrix, pbc=[True, True, False]))
    energies = [
        stacking_fault_energy(
            crystal, copper, partial_period, points=4, max_force=1e-6
        ).energy[1]
        * 1000
        for crystal in (periodic, slab)
    ]
    print(f"{3 * n:2d} planes: {energies[0]:5.2f} and {energies[1]:5.2f} mJ/m²")
```

```text
 9 planes: 27.27 and 22.62 mJ/m²
18 planes: 24.46 and 22.46 mJ/m²
27 planes: 23.32 and 22.46 mJ/m²
36 planes: 22.60 and 22.46 mJ/m²
```

Between free surfaces, the energy has converged at 18 planes. In a periodic crystal, the
height of the box stays fixed. The planes next to the fault move apart and squeeze the
others, and the energy that this costs fades only slowly with the thickness. Therefore,
use slabs. Also use a small `max_force`, because with the default of 1e-4 eV/Å the
energies scatter by some tenths of a mJ/m².

With this slab, compute the energy along both directions, in 24 steps per period:

```python
layers = build_crystal(
    "fcc", a, elements="Cu", orientation=faces["(111)"], repeat=(1, 2, 6)
)
slab = layers.with_box(mp.Box(layers.box.matrix, pbc=[True, True, False]))
partial = stacking_fault_energy(slab, copper, partial_period, points=25, max_force=1e-6)
full = stacking_fault_energy(
    slab, copper, [0, a * np.sqrt(2) / 2, 0], points=25, max_force=1e-6
)
intrinsic = partial.energy[8] * 1000  # mJ/m², at 8/24 of the period
unstable = partial.energy[:9].max() * 1000
round(intrinsic, 1), round(unstable, 1)  # (22.5, 110.5)
```

The measured intrinsic stacking fault energy of copper is about 40 to 45 mJ/m². This
potential gives about half of it, which matters for every simulation that involves partial
dislocations.

## The curves

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(partial.fraction, partial.energy * 1000, "o-", label="[11-2]")
    ax.plot(full.fraction, full.energy * 1000, "s-", label="[-110]")
    ax.set_xlabel("slip / period")
    ax.set_ylabel("energy (mJ/m²)")
    ax.legend(frameon=False)
    plot.save(fig, "images/gsfe", formats=("png",))
```

![Generalized stacking fault energy of copper on (111)](images/gsfe.png)

*The generalized stacking fault energy of copper for slip along [11-2] and [-110]. The
minimum at one third of the period along [11-2] is the intrinsic stacking fault.*

## See also

- [Defect energies](../properties/defect-energies.md) and [Point defects, stacking faults
  and surfaces](../structures/build/defects.md).
- [EAM](../simulation/potentials/eam.md) and [Energy
  minimization](../simulation/minimize.md).
- [Plots](../analysis/visualization/plots.md).

Next: [Gamma surfaces of copper and tungsten](gamma-surface.md).
