# Walls

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix wall/reflect`, and `fix wall/piston` for a wall moving up from below along z</p>

!!! tip "With a LAMMPS potential"
    The walls of LAMMPS need a box whose first vector is along x and second in the xy
    plane, and LAMMPS moves a wall only up from the low side of z. For any other wall, use
    `MolecularDynamics(..., engine="mdapy")` with your LAMMPS calculator. MDAPY then runs
    the dynamics and LAMMPS computes the forces. See [A LAMMPS potential in MDAPY's
    dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

`Wall` is a [control](controls.md) of [molecular dynamics](running.md) that puts a flat wall
across an axis and reflects the atoms that reach it. A moving wall acts as a piston, which
drives a shock wave into the crystal in front of it. A still wall acts as a momentum mirror
for a crystal that moves against it.

In this example a piston pushes copper from below at 1 km/s for 3 ps. The copper is at 300 K
and has free surfaces along z:

```python
import numpy as np

import mdapy
from mdapy.analysis import SpatialBinning
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Wall

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 60))  # 8640 atoms
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system

# open along z: free surfaces at the bottom and the top
box = mdapy.Box(warm.box.matrix, origin=warm.box.origin, pbc=(True, True, False))
warm = warm.with_box(box)
bottom = float(warm["positions"][:, 2].min())
piston = Wall("z", position=bottom - 1.0, velocity=10.0)  # 1 km/s up z

profile = SpatialBinning("velocities.z", 120, axes="z")  # slabs of 1.8 Å
times, profiles = [], []
with MolecularDynamics(warm, copper, timestep=0.001) as md:
    for frame in md.iterate(3000, save_every=100, controls=piston):
        times.append(frame.info["time"])
        profiles.append(profile.compute(frame).values)
centers = profile.compute(warm).centers[0]
```

To find the front of the shock, take the highest slab that moves faster than half the piston
velocity:

```python
from mdapy.visualization import plot

times, profiles = np.array(times), np.array(profiles)
fronts = np.array(
    [centers[v > 5.0].max() if (v > 5.0).any() else np.nan for v in profiles]
)
late = times >= 0.5
speed, start = np.polyfit(times[late], fronts[late], 1)  # Å/ps

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    for t in (1.0, 2.0, 3.0):
        k = int(np.argmin(np.abs(times - t)))
        a.plot(centers, profiles[k], label=f"{t:g} ps")
    a.set(xlabel="z (Å)", ylabel="Velocity along z (Å/ps)")
    a.legend()
    b.plot(times, fronts, "o", markersize=3)
    b.plot(times[late], start + speed * times[late])
    b.set(xlabel="Time (ps)", ylabel="Front (Å)")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/walls", formats=("png",))
```

![The velocity of copper along z behind a piston at 1, 2 and 3 ps, and the position of the shock front over time](images/walls.png)

*a: Mean velocity along z of the atoms in each slab, at three times. Behind the front the
copper moves with the piston at 10 Å/ps, and ahead of it the copper is at rest. The slabs
below the piston are empty. b: Position of the shock front over time. The piston reaches the
crystal after 0.1 ps. From 0.5 ps on, the front moves at a constant 51.8 Å/ps, or 5.18 km/s,
five times as fast as the piston.*

## Parameters

`Wall(axis="z", *, side="low", position=None, velocity=0.0)` is passed to `run` or `iterate`
as `controls`.

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `axis` | str | `"z"` | | `"x"`, `"y"` or `"z"`, the axis of the system that the wall is normal to |
| `side` | str | `"low"` | | `"low"` keeps the atoms above the wall, `"high"` keeps them below it |
| `position` | float64 | `None` | Å | the coordinate of the wall along the axis at the start of the run; with `None`, the face of the box on that side |
| `velocity` | float64 | 0.0 | Å/ps | the velocity of the wall along the axis, positive in the direction of the axis; 0 for a still wall |

## How it acts

- **Reflection.** In each step the atoms move first, then the walls act, then the forces are
  computed. An atom that has passed a wall is put back by the distance it had passed. Its
  velocity $v$ across the wall becomes $2u - v$, where $u$ is the velocity of the wall, so a
  still wall reverses it. The velocity along the wall does not change.
- **Several runs.** A moving wall starts each run from `position`, or from the face of the
  box. If a run continues another one, give the position that the piston had reached.
- **Atoms and number of walls.** A wall acts on every atom. A run accepts at most one wall
  on each side of an axis, for example a floor and a ceiling across z.
- **The box.** The periodic vectors of the box must be normal to the axis of the wall. Atoms
  may still leave the box through an open face, for example when a shock reaches a free
  surface and the crystal releases or spalls. The box then grows to contain them, as along
  any vector that is not periodic ([Running](running.md#parameters)). For profiles with the
  same bins in every frame, give
  [`SpatialBinning`](../analysis/spatial-binning.md#fixed-bins) `bounds` that reach beyond
  the atoms.
- **Momentum mirror.** When you give a crystal a velocity $-u$ towards a still wall, the
  shock is the same as when a piston at $u$ hits the crystal at rest, only seen from the
  piston.
- **In LAMMPS** a still wall is `fix wall/reflect` and a moving one `fix wall/piston`, both
  with `units box`. During a run with a piston, LAMMPS shrink-wraps the low side of z,
  because `fix wall/piston` needs it. The runs agree with those of MDAPY step by step.

## Errors

`Wall` raises `InvalidParameter` for an `axis` other than `"x"`, `"y"` or `"z"`, a `side`
other than `"low"` or `"high"`, and a `position` or `velocity` that is not a finite number.

`run` and `iterate` raise it when

- two walls are on the same side of an axis;
- a periodic vector of the box is not normal to the axis of a wall;
- a wall runs with a [`Deform`](deformation.md), a moving wall with an
  [`AdaptiveTimestep`](adaptive-timestep.md), or a wall on the high side of z with a
  [`Deposit`](deposition.md);
- in LAMMPS, the first vector of the box is not along x or the second is not in the xy
  plane, or a moving wall is not on the low side of z or does not move up.
