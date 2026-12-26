# Peierls stress of a screw dislocation in iron

The Peierls stress is the stress that moves a dislocation at 0 K. This page computes it
for a 1/2⟨111⟩ screw dislocation in iron directly from the atoms. A cylinder that contains
the dislocation is sheared in small steps and relaxed after each step, until the core of
the dislocation leaves its place.

The potential is the only input. The [Peierls–Nabarro
model](../properties/peierls-nabarro.md) is a simpler way to a Peierls stress, but it is
not valid for this core, which does not spread in a single plane.

## The dislocation

The cylinder is the model described in
[Dislocations](../structures/build/dislocations.md). A shell of atoms at its surface is
held at the elastic field of the dislocation, and the other atoms are relaxed with the EAM
potential of Zhou et al. Before the relaxation, these atoms are moved slightly at random.
Without this, a core of high symmetry could stay as it was built:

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

To find the core, look for the three neighboring columns of atoms that are shifted against
each other by a third of the Burgers vector. They have the largest [differential
displacements](../analysis/dislocation-cores.md):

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

A shear stress $\sigma_{yz}$ pushes the screw dislocation along x. The elastic constants,
computed in the axes of the model, give the strain that produces this stress. In a crystal
with this orientation, the shear is coupled to other shears. These are strained too, so
that $\sigma_{yz}$ is the only stress. In each step, all atoms are displaced by this
strain, including those of the shell, and then the movable atoms relax:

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

*Left: the distance of the core from its first place against the shear stress. Right: the
differential displacements of the core without stress.*

The core does not move at all up to 0.9 GPa and leaves its place at 1.0 GPa. This is the
Peierls stress of this potential for this direction of shear, with the step of 0.1 GPa as
its uncertainty. The core first stops part of the way to the next place. It moves on only
at 1.2 GPa and again at 1.4 GPa. Each further step needs more stress, because the shell
pulls the core back more strongly the farther it goes. The stress pushes the core along x,
but it moves at an angle to x.

## How sure the number is

- **The step.** The Peierls stress lies between the last stress at which the core stays
  and the first at which it does not. Smaller steps bring the two closer together.
- **The size.** The shell is held at the field of a dislocation in the center, and pulls a
  core that has moved back. With a radius of 50 Å, the core left its place at the same
  stress.
- **The direction.** The motion of screw dislocations in bcc metals does not depend on the
  resolved shear stress alone. Another plane of shear can change the Peierls stress, and
  so can stresses that do no work on the dislocation.
- **The potential.** The core and its Peierls stress differ greatly between potentials.
  First compare the core with that from DFT.

## See also

- [Dislocation cores](../analysis/dislocation-cores.md) and
  [Dislocations](../structures/build/dislocations.md).
- [Peierls–Nabarro model](../properties/peierls-nabarro.md), for cores that spread in
  their glide plane.
- [Energy minimization](../simulation/minimize.md) and [Elastic
  constants](../properties/elastic-constants.md).

Next: [Elastic anisotropy of copper and titanium](elastic-anisotropy.md).
