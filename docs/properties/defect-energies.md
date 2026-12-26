# Defect energies

These functions compute what a defect costs: a vacancy, an interstitial, a surface, a
stacking fault, or any slip in a plane. Each function builds the defect in the crystal that
you give, relaxes the atoms with the [calculator](../simulation/potentials/calculators.md),
and compares the energy with that of the perfect crystal.

A defect in a semiconductor or an insulator can also hold a charge. For such defects see
[Charged defects](charged-defects.md).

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

`plot.stacking_fault` draws the curve:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.stacking_fault(curve, ax=ax)
    plot.save(fig, "images/stacking-fault-energy", formats=("png",))
```

![Generalized stacking fault energy of copper](images/stacking-fault-energy.png)

*The energy of copper when the upper half slips along [11-2] on (111), over a full lattice
vector. The first maximum is the unstable stacking fault. The local minimum a third of the
way along is the intrinsic stacking fault. The highest energy, at two thirds, is reached
when the atoms of the two halves lie on top of each other.*

## Size of the crystal

The crystal must be so large that a defect does not feel its periodic images, and a slab so
thick that its two surfaces do not feel each other. Repeat the calculation with a larger
crystal to check this.

A crystal that is periodic along the normal of the fault contains a single stacking fault,
because the box moves together with the upper half (see
[`slip`](../structures/build/defects.md)). If it is not periodic there, the fault lies
between two free surfaces. Their energy cancels in the difference.

!!! warning "The copper potential of `EAM.zhou` depends strongly on the size"
    This potential ends abruptly close to a shell of neighbors, so a small strain changes
    its energy by a jump. A stacking fault strains the crystal a little. Its energy
    therefore falls from 24.5 to 20.0 mJ/m² when the crystal grows from 6 to 30 cells along
    the normal, and that of the vacancy from 1.280 to 1.271 eV between `repeat` 3 and 6. The
    examples use this potential because it needs no file. For values that you want to
    report, take a potential that goes smoothly to zero at its cutoff.

## Parameters

| Function | Parameters |
|---|---|
| `vacancy_formation_energy(crystal, calculator, *, atom=0, cell=None, max_force=1e-4, max_steps=10000)` | `crystal`: the perfect crystal. `atom`: the atom that is removed. `cell`: how the box relaxes, as in [minimize](../simulation/minimize.md); by default it stays fixed |
| `interstitial_formation_energy(crystal, calculator, position=None, *, dumbbell=None, atom=0, separation=None, cell=None, max_force=1e-4, max_steps=10000)` | `crystal`: the perfect crystal of one element, with an `element` column. Give either `position`, the place of the added atom in Å, or `dumbbell`, the direction of two atoms that share the place of `atom`. `separation`: their distance in Å before the relaxation, by default 0.85 of the nearest distance |
| `surface_energy(crystal, calculator, *, axis=2, vacuum=15.0, max_force=1e-4, max_steps=10000)` | `crystal`: a crystal that is periodic in every direction. `axis`: the box vector along which it is cut open. `vacuum`: the thickness of the vacuum in Å |
| `stacking_fault_energy(crystal, calculator, direction, *, points=21, height=None, axis=2, relax=True, max_force=1e-4, max_steps=10000)` | `crystal`: a crystal whose fault plane is normal to the Cartesian `axis`. `direction`: the slip vector in Å. `points`: the number of slips from 0 to the whole vector. `height`: the fractional height of the fault, by default 0.5. `relax`: whether the atoms relax along the normal |
| `gamma_surface(crystal, calculator, points, *, height=None, axis=2, relax=True, max_force=1e-4, max_steps=10000)` | as for `stacking_fault_energy`, but `points` contains the numbers of slips along the two box vectors in the plane. The box should be one period of the plane |

`max_force` (eV/Å) and `max_steps` are the limits of each
[relaxation](../simulation/minimize.md).

## Results

| Result | Attributes |
|---|---|
| `VacancyResult` | `energy` in eV; the energies `perfect` and `defect` of the two crystals in eV; the relaxed `system` |
| `InterstitialResult` | `energy` in eV; the energies `perfect` and `defect` in eV; the crystal with the interstitial before the relaxation (`initial`) and after it (`system`), with the added atom as the last one |
| `SurfaceResult` | `energy` in J/m²; the energies `bulk` and `slab` in eV; the `area` of one surface in Å²; the relaxed `system` |
| `StackingFaultResult` | `fraction` of the slip vector, (P,); `displacement` in Å, (P, 3); `energy` in J/m² relative to no slip, (P,); the `area` of the fault in Å² |
| `GammaSurfaceResult` | the two periods of the map, `vectors`, in Å, (2, 3); `energy` in J/m², (n1, n2), where entry (i, j) belongs to a slip by i/n1 of the first and j/n2 of the second vector; the `area` of the fault in Å². `at(displacement)` returns the energy in J/m² for any slip vectors in Å, (P, 3), from the Fourier series through the points |

The [example](../examples/gamma-surface.md) draws gamma surfaces. The [Peierls–Nabarro
model](peierls-nabarro.md) uses them to compute the core of a dislocation.

## Definition

**Vacancy.** Let $E_N$ be the energy of the perfect crystal of $N$ atoms and $E_{N-1}$ that
of the crystal with a vacancy, both relaxed. The formation energy of the vacancy is

$$
E_v = E_{N-1} - \frac{N-1}{N} E_N.
$$

**Interstitial.** With the energy $E_{N+1}$ of the crystal with one more atom, the formation
energy of the interstitial is

$$
E_i = E_{N+1} - \frac{N+1}{N} E_N.
$$

At a site of high symmetry the forces on the interstitial can vanish although the site is
not a minimum of the energy. To find out, displace the atoms of `initial` a little at random
and minimize the result.

**Surface.** The crystal is opened by the vacuum and relaxed, which gives the energy
$E_\text{slab}$. With the energy $E_\text{bulk}$ of the same crystal without vacuum, and the
area $A$ of each of the two surfaces, the surface energy is

$$
\gamma_s = \frac{E_\text{slab} - E_\text{bulk}}{2A} .
$$

**Stacking fault.** The half above the plane slips by $f\,\mathbf d$, a fraction $f$ from 0
to 1 of the slip vector $\mathbf d$ (`direction`). The generalized stacking fault energy is

$$
\gamma(f) = \frac{E(f\,\mathbf d) - E(0)}{A},
$$

where $E(f\,\mathbf d)$ is the energy of the slipped crystal, $E(0)$ that of the crystal
without slip, and $A$ the area of the fault plane in the box. The atoms relax only along the
normal of the plane, so that they do not slide back. MDAPY uses a `movable` column for this,
which acts like `fix setforce 0 0 NULL` of LAMMPS. In fcc, the curve along $[11\bar2]$ has
the unstable stacking fault energy as its first maximum and the intrinsic one at
$\tfrac16[11\bar2]$. The gamma surface is the same energy for every slip vector in the
plane.

## Errors

`InvalidParameter` is raised when

- the crystal has fewer than two atoms, for a vacancy or an interstitial;
- the crystal has several elements, or both or neither of `position` and `dumbbell` are
  given, for an interstitial;
- the crystal is not periodic in every direction, or `vacuum` is not positive, for a
  surface;
- there are fewer than two points along a direction, or the plane is not normal to `axis`,
  for a fault;
- `axis` is unknown;
- a relaxation does not converge within `max_steps`.

`MissingProperty` is raised when an interstitial is wanted in a crystal without an `element`
column.

## See also

- [Grain boundary energy](grain-boundary-energy.md).
