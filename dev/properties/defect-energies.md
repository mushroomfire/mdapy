# Defect energies

`vacancy_formation_energy`, `interstitial_formation_energy`, `surface_energy`,
`stacking_fault_energy` and `gamma_surface` relax the configurations of the [structure builder](../structures/build/defects.md)
with a calculator and give the energies of their defects. A defect that holds a charge, in
a semiconductor or an insulator, has its own page: [Charged defects](charged-defects.md).

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import (
    gamma_surface,
    interstitial_formation_energy,
    stacking_fault_energy,
    surface_energy,
    vacancy_formation_energy,
)

copper = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
vacancy_formation_energy(crystal, copper).energy  # eV, about 1.28

# an atom too many: two that share a place along [100], or one between the others
interstitial_formation_energy(crystal, copper, dumbbell=(1, 0, 0)).energy  # about 3.4
interstitial_formation_energy(crystal, copper, (a / 2, 0, 0)).energy  # octahedral

layers = build_crystal(
    "fcc",
    a,
    elements="Cu",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(2, 3, 4),
)
surface_energy(layers, copper).energy  # J/m², the (111) surface

# the generalized stacking fault energy along [11-2] on (111)
curve = stacking_fault_energy(layers, copper, [a * np.sqrt(6) / 2, 0, 0], points=13)
curve.energy[4]  # J/m², the intrinsic stacking fault at 1/6 [11-2]

# the energy of every slip in the plane, over one period of it
period = build_crystal(
    "fcc",
    a,
    elements="Cu",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(1, 1, 4),
)
surface = gamma_surface(period, copper, (12, 6))
surface.at([a / np.sqrt(6), 0, 0])  # J/m², of any slip: the same stacking fault
```

The curve, with `plot.stacking_fault`:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.stacking_fault(curve, ax=ax)
    plot.save(fig, "images/stacking-fault-energy", formats=("png",))
```

![Generalized stacking fault energy of copper](images/stacking-fault-energy.png)

*The energy of copper slipped along [11-2] on (111), over a full lattice
vector: the unstable stacking fault at the first maximum, the intrinsic
stacking fault at the local minimum a third of the way along, and at two
thirds the highest energy, with the atoms of the two halves on top of each
other.*

## Parameters

| Function | Parameters |
|---|---|
| `vacancy_formation_energy(crystal, calculator, *, atom=0, cell=None, max_force=1e-4, max_steps=10000)` | the perfect `crystal`, the `atom` removed, and how the box relaxes (`cell` of [minimize](../simulation/minimize.md)) |
| `interstitial_formation_energy(crystal, calculator, position=None, *, dumbbell=None, atom=0, separation=None, cell=None, max_force=1e-4, max_steps=10000)` | the perfect `crystal` of one element, and the `position` in Å of the added atom, or the direction of a `dumbbell` at the place of `atom`, its two atoms `separation` Å apart before the relaxation (default 0.85 of the nearest distance) |
| `surface_energy(crystal, calculator, *, axis=2, vacuum=15.0, max_force=1e-4, max_steps=10000)` | the periodic `crystal`, the box vector `axis` across the slab, and the `vacuum` in Å added along it |
| `stacking_fault_energy(crystal, calculator, direction, *, points=21, height=None, axis=2, relax=True, max_force=1e-4, max_steps=10000)` | the `crystal` with the plane of the fault normal to the Cartesian `axis`, the slip vector `direction` in Å, the number of `points` from 0 to the whole vector, the fractional `height` of the fault (default 0.5) and whether the atoms relax along the normal |
| `gamma_surface(crystal, calculator, points, *, height=None, axis=2, relax=True, max_force=1e-4, max_steps=10000)` | as `stacking_fault_energy`, with the numbers of `points` along the two box vectors in the plane: the box should be one period of the plane |

`max_force` (eV/Å) and `max_steps` are those of each
[minimization](../simulation/minimize.md), with FIRE; a minimization that does not
converge raises an error. The crystal must be large enough that a defect
does not meet its periodic images, and the slab thick enough that its
surfaces do not feel each other. With a crystal periodic along the normal of
the fault, the box moves with the upper half, so that the box holds a single
fault (see [`slip`](../structures/build/defects.md)); without it, the fault lies
between two free surfaces, whose energy cancels in the difference.

!!! warning "Copper of `EAM.zhou` changes with the size of the crystal"
    This potential of copper is cut off close to a shell of neighbors, so that a small
    strain changes its energy abruptly. The stacking fault, which strains the crystal a
    little, then falls from 24.5 to 20.0 mJ/m² as the crystal grows from 6 to 30 cells
    along the normal, and the vacancy from 1.280 to 1.271 eV between `repeat` 3 and 6. The
    examples of this page use it because it needs no file. For values to report, take a
    potential that goes smoothly to zero at its cutoff, and check that they no longer
    change with the size.

## Results

| Result | Attributes |
|---|---|
| `VacancyResult` | `energy` (eV), `perfect` and `defect` energies (eV), the relaxed `system` |
| `InterstitialResult` | `energy` (eV), `perfect` and `defect` energies (eV), the defect before (`initial`) and after the relaxation (`system`), the added atom last |
| `SurfaceResult` | `energy` (J/m²), `bulk` and `slab` energies (eV), the `area` of one surface (Å²), the relaxed `system` |
| `StackingFaultResult` | `fraction` of the slip vector, `displacement` (P, 3) in Å, `energy` (P,) in J/m² relative to no slip, the `area` of the fault (Å²) |
| `GammaSurfaceResult` | the `vectors` (2, 3) in Å of the period of the map, `energy` (n1, n2) in J/m² at the slip i/n1 of the first and j/n2 of the second, the `area` of the fault (Å²); `at(displacement)` gives the energy in J/m² of any slip vectors (P, 3) in Å, by the Fourier series through the points |

The [example](../examples/gamma-surface.md) draws gamma surfaces, and the
[Peierls–Nabarro model](peierls-nabarro.md) takes them for the core of a dislocation.

## Errors

They raise `InvalidParameter` for a crystal of fewer than two atoms, one
of several elements for an interstitial, a
crystal that is not periodic for a surface, a vacuum that is not positive,
fewer than two points along a direction, a plane of fault not normal to the axis, an unknown
axis, and a minimization that does not converge.

## Definition

With $E_N$ the energy of the perfect crystal of $N$ atoms and $E_{N-1}$ that
of the crystal with a vacancy, both relaxed,

$$
E_v = E_{N-1} - \frac{N-1}{N} E_N
$$

is the vacancy formation energy, and with $E_{N+1}$ that of the crystal with an atom too
many,

$$
E_i = E_{N+1} - \frac{N+1}{N} E_N
$$

the interstitial formation energy. An interstitial at a site of high symmetry stays there
even where the site is no minimum; shake `initial` and minimize it to find out.

With $E_\text{slab}$ the energy of the crystal opened by the vacuum, relaxed,
$E_\text{bulk}$ that of the same crystal without vacuum, and $A$ the area of
each of its two surfaces, the surface energy is

$$
\gamma_s = \frac{E_\text{slab} - E_\text{bulk}}{2A} .
$$

The generalized stacking fault energy at the slip $f\,\mathbf d$, a fraction
$f$ from 0 to 1 of the slip vector $\mathbf d$ (`direction`), is

$$
\gamma(f) = \frac{E(f\,\mathbf d) - E(0)}{A},
$$

with $E(f\,\mathbf d)$ the energy of the crystal slipped by $f\,\mathbf d$
across the fault plane, $E(0)$ that of the perfect crystal, and $A$ the area of
the fault plane in the box, each configuration relaxed along the normal of the fault only: a `movable`
column keeps the atoms still along the plane, as LAMMPS `fix setforce 0 0
NULL` does. In fcc along $[11\bar2]$ the curve has the unstable stacking
fault energy as its first maximum and the intrinsic stacking fault energy
at $\tfrac16[11\bar2]$. The gamma surface is the same energy for every slip vector in the
plane.

## See also

- [Grain boundary energy](grain-boundary-energy.md).
