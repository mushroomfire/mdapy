# 5. Energies and relaxation

So far the atoms stayed where you put them. With an interatomic potential you can compute
their energy and the forces on them, and let them relax. This lesson uses that to compute
a real quantity in a few lines: the energy needed to form a vacancy in copper.

## A potential

A potential is a *calculator*: you give it a system and say what to compute. `EAM.zhou`
makes the embedded-atom potential of Zhou et al., so you need no file:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))

result = potential.compute(crystal, ("energy", "forces", "virial"))
print(f"{result.energy / len(crystal):.3f} eV per atom")
print(f"largest force {np.abs(result.forces).max():.1e} eV/Å")
```

```text
-3.540 eV per atom
largest force 8.3e-15 eV/Å
```

In a perfect crystal the forces are zero, because the neighbors of an atom pull it equally
in all directions.

## Take out one atom

`gather` picks atoms by their index. Here it takes every index except the first, which
removes one atom. The atoms around the hole now feel a force:

```python
vacancy = crystal.gather(np.arange(1, len(crystal)))
forces = potential.compute(vacancy, ("forces",)).forces
print(f"largest force {np.abs(forces).max():.3f} eV/Å")
```

```text
largest force 0.251 eV/Å
```

## Relax it

`minimize` moves the atoms until the forces are almost zero. The result contains the
relaxed system and its energy, and says whether the relaxation converged:

```python
from mdapy.simulation import minimize

relaxed = minimize(vacancy, potential)
print(relaxed.converged, relaxed.steps)
print(f"largest force {relaxed.max_force:.5f} eV/Å")
```

```text
True 67
largest force 0.00080 eV/Å
```

## The energy of a vacancy

When a vacancy forms, one atom moves from inside the crystal to its surface, so the
crystal keeps all its atoms. The formation energy is therefore the energy of the relaxed
system minus the energy that its N − 1 atoms would have in the perfect crystal:

```python
perfect = result.energy / len(crystal)
formation = relaxed.energy - (len(crystal) - 1) * perfect
print(f"{formation:.3f} eV")
```

```text
1.273 eV
```

Experiments give about 1.28 eV. The system is large enough for this result, as the
[tutorial on defect energies](../../examples/defect-energies.md) shows.

## Energy per atom

The relaxed system also has new columns, among them `atomic_energies`, the energy of each
atom. This example relaxes a nanoparticle and shows how much higher the energy of each
atom is than in the crystal:

```python
from mdapy.visualization import render

large = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
center = large["positions"].mean(axis=0)
particle = large.filter(np.linalg.norm(large["positions"] - center, axis=1) < 14)
relaxed = minimize(particle, potential)
particle = relaxed.system.with_columns(
    excess=relaxed.system["atomic_energies"] - perfect
)
print(particle)

render(
    particle,
    "images/excess.png",
    atoms=particle["positions.x"] < center[0],
    color="excess",
    box=False,
    width=800,
    height=600,
    legend="excess energy (eV)",
)
```

```text
System: 952 atoms (Cu952)
  box:      36.15 × 36.15 × 36.15 Å, orthogonal, periodic x y z
  columns:  positions (3), element, forces (3), atomic_energies, atomic_virials (3),
            excess
  info:     energy = -3099.06, virial (3, 3), stress (3, 3)
```

![A nanoparticle colored by the excess energy of its atoms](images/excess.png)

*The nanoparticle cut in half, colored by the excess energy of its atoms. The atoms at the
surface are bound less strongly, most of all those at the corners. This is why a small
particle melts at a lower temperature than the bulk, as lesson 7 shows.*

## Try it

1. Compute the formation energy in a smaller crystal, `repeat=(3, 3, 3)`. How far is it
   from 1.273 eV?
2. Relax the crystal with the vacancy again with
   `minimize(vacancy, potential, cell="full")`, which also relaxes the box. What changes?

??? note "An answer"

    ```python
    small = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    hole = minimize(small.gather(np.arange(1, len(small))), potential)
    print(hole.energy - (len(small) - 1) * perfect)  # 1.279 eV: 6 meV more
    ```

    With `cell="full"` the box shrinks by 0.06 %, and the formation energy falls by
    2 meV to 1.271 eV.

Next: [a property of a material](property.md). See also
[Calculators](../../simulation/potentials/calculators.md), [Energy
minimization](../../simulation/minimize.md) and [Defect
energies](../../properties/defect-energies.md).
