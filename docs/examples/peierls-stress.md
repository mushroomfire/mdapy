# Peierls stress of a screw dislocation in iron

The stress that moves a dislocation at 0 K, from atoms: a cylinder with a 1/2⟨111⟩ screw
dislocation is sheared in small steps, relaxed after each, until its core leaves its place.
Nothing but the potential enters, unlike the
[Peierls–Nabarro model](../properties/peierls-nabarro.md), which does not hold for this core:
it does not spread in one plane.

## The dislocation

The model of [Dislocations](../structures/build/dislocations.md), with a shell of atoms held
at its elastic field, relaxed with the EAM potential of Zhou et al. The atoms are moved a
little at random before, or a core of high symmetry would stay as built:

```python
import numpy as np
from mdapy.analysis import DifferentialDisplacement
from mdapy.build import DISLOCATIONS, build_crystal, dislocation_cylinder
from mdapy.calculators import EAM
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

iron, a = EAM.zhou(["Fe"]), 2.866
model = ("bcc screw", a, (229.6, 135.5, 116.7), 35.0)
perfect = dislocation_cylinder(*model, elements="Fe", displaced=False)
core = dislocation_cylinder(*model, elements="Fe")
kick = np.random.default_rng(1).normal(0, 0.05, (len(core), 3)) * core["movable"]
core = core.with_columns(positions=core["positions"] + kick)
core = minimize(core, iron, max_force=1e-3).system
```

Its core is where three columns of atoms are a third of the Burgers vector apart, the
largest [differential displacements](../analysis/dislocation-cores.md):

```python
burgers = [0, 0, -a * np.sqrt(3) / 2]
displacements = DifferentialDisplacement(perfect, burgers, cutoff=1.2 * a)


def center(system):
    """Å, across the line."""
    pairs = displacements.compute(system)
    largest = np.argsort(-np.abs(pairs.screw))[:3]
    return ((pairs.start + pairs.end)[largest, :2] / 2).mean(axis=0)
```

## The stress

A shear stress $\sigma_{yz}$ pushes the screw dislocation along x. The strain it takes comes from the
elastic constants in the axes of the model; a crystal turned like this one couples it to
other shears, which are strained too, so that the stress is this one alone. Every atom, those of
the shell as well, is displaced by it, and the movable ones relax:

```python
axes = DISLOCATIONS["bcc screw"].orientation
cell = build_crystal("bcc", a, elements="Fe", orientation=axes, repeat=(2, 3, 3))
constants = elastic_constants(cell, iron).constants  # GPa, xx yy zz yz xz xy

step = 0.1  # GPa
xx, yy, zz, yz, xz, xy = np.linalg.solve(constants, [0, 0, 0, step, 0, 0])
gradient = np.array([[xx, xy, 0], [0, yy, 0], [xz, yz, 0]])  # the line keeps its period
strain = (perfect["positions"] - perfect.box.matrix.sum(axis=0) / 2) @ gradient.T

start, sheared, stresses, moved = center(core), core, [0.0], [0.0]
while moved[-1] < 6.0 and stresses[-1] < 3.0:
    sheared = sheared.with_columns(positions=sheared["positions"] + strain)
    sheared = minimize(sheared, iron, max_force=1e-3, max_steps=20000).system
    stresses.append(stresses[-1] + step)
    moved.append(np.linalg.norm(center(sheared) - start))

held = max(s for s, d in zip(stresses, moved) if d < 0.5)
held  # GPa, 0.9: at 1.0 the core has left its place
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, axs = plot.figure("double", ncols=2)
    axs[0].plot(stresses, moved, "o-", ms=3)
    axs[0].set(xlabel="shear stress (GPa)", ylabel="distance moved (Å)")
    plot.differential_displacement(displacements.compute(core), ax=axs[1])
    axs[1].set(xlim=(start[0] - 9, start[0] + 9), ylim=(start[1] - 7, start[1] + 7))
    plot.save(fig, "images/peierls-stress", formats=("png",))
```

![A screw dislocation of iron under stress](images/peierls-stress.png)

*Left: the distance of the core from its place against the stress. Right: the
differential displacements of the core without stress.*

The core does not move at all up to 0.9 GPa, and leaves its place at 1.0 GPa: the Peierls stress of
this potential for this direction of shear, to the step of 0.1 GPa. It stops part of the way
to the next place and goes on at 1.2 GPa, farther with each increase, as the shell pulls it back
the more. It does not go along x, where the stress pushes hardest, but aslant.

## How sure the number is

- **The step.** The stress lies between the last at which the core stays and the first at which it
  does not; smaller steps narrow it.
- **The size.** The shell is held at the field of a dislocation at the center, and pulls a core that
  moves back. At a radius of 50 Å the core left its place at the same stress.
- **The direction.** Screw dislocations of bcc metals do not follow the resolved shear stress alone:
  another plane of shear, or stresses that do no work on the dislocation, can change it.
- **The potential.** The core and its Peierls stress differ much from one potential to another; compare
  the core with that of density functional theory first.

## See also

- [Dislocation cores](../analysis/dislocation-cores.md) and
  [Dislocations](../structures/build/dislocations.md).
- [Peierls–Nabarro model](../properties/peierls-nabarro.md), for cores that spread in their
  glide plane.
- [Energy minimization](../simulation/minimize.md) and
  [Elastic constants](../properties/elastic-constants.md).

Next: [Elastic anisotropy of copper and titanium](elastic-anisotropy.md).
