# A copper cluster melting

This page heats a cluster of 627 copper atoms in vacuum until it melts. The simulation
runs in MDAPY itself, with [`MolecularDynamics`](../simulation/running.md) and the EAM
potential of Zhou et al.

[Lesson 7](../getting-started/learn/trajectories.md) also melts a nanoparticle, but keeps
its frames in memory. Here, each frame is written to a file during the run and read back
one at a time, as you would do in a longer simulation. The heat of melting then shows in
the potential energy.

## A cluster in vacuum

Cut a sphere of radius 12 Å from a crystal, put it into a box of 60 Å that is not periodic
in any direction, and minimize its energy:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics, minimize

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
center = crystal.box.matrix.sum(axis=0) / 2
inside = np.linalg.norm(crystal["positions"] - center, axis=1) < 12.0
cluster = crystal.filter(inside).with_box(
    mp.Box(np.eye(3) * 60.0, origin=center - 30.0, pbc=False)
)
cluster = minimize(cluster, potential).system  # 627 atoms
```

## Heating, the frames written as the run goes

The cluster is kept at 300 K for 10 ps and then heated from 300 to 1500 K in 120 ps. The
Langevin thermostat acts on every atom. `iterate` returns the atoms every 2 ps, as soon as
the run reaches them. [`mdapy.io.write`](../structures/io.md) writes each frame to the
file and then discards it, so no frame stays in memory:

```python
with MolecularDynamics(cluster, potential, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="nvt", temperature=300, thermostat="langevin", seed=2)
    frames = md.iterate(
        60000,
        save_every=1000,
        ensemble="nvt",
        temperature=(300, 1500),
        thermostat="langevin",
        seed=3,
        thermo=500,
    )
    mp.io.write("heating.xyz", frames)  # 61 frames
    thermo = md.thermo
```

The 65000 steps take about 25 s on four threads of an Apple M5. Each frame contains the
positions, velocities and image flags of the atoms, the box, and the step and time of the
frame. If you want to analyze the frames during the run without a file, loop over
`md.iterate(...)` instead ([Frames in files](../simulation/records.md#frames-in-files)).

## The energy and the crystal

`thermo` contains the potential energy. For each frame of the file, [common neighbor
analysis](../analysis/cna.md) counts the fcc atoms. Plot both against the temperature of
the thermostat:

```python
import polars as pl
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory
from mdapy.visualization import plot


def heated(step):
    """The temperature of the thermostat at a step of the heating, in K."""
    return 300 + (np.asarray(step) - 5000) / 60000 * 1200


heating = thermo.filter(pl.col("step") >= 5000)
cna = CommonNeighborAnalysis()
steps, fcc = [], []
with read_trajectory("heating.xyz") as trajectory:
    for frame in trajectory:
        steps.append(frame.info["timestep"])
        fcc.append(cna.compute(frame).counts()["fcc"] / len(frame))

with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(heated(heating["step"]), heating["potential_energy"] / len(cluster))
    top.set_ylabel("Potential energy (eV/atom)")
    bottom.plot(heated(steps), fcc, marker="o")
    bottom.set(xlabel="Temperature (K)", ylabel="Fraction in fcc", ylim=(0, None))
    plot.save(fig, "images/cluster-melting", formats=("png",))
```

![Energy and fcc atoms of a melting copper cluster](images/cluster-melting.png)

*About half of the atoms are at the surface of the cluster, where common neighbor analysis
does not find fcc. From about 600 K on, the crystal inside shrinks, and by 1100 K no fcc
atom is left: the cluster is liquid. Between about 1000 and 1200 K, the energy rises
faster than below and above. This is the heat of melting, spread over that range.*

Draw the cluster cut in half at 300, 900 and 1500 K, with the atoms colored by their
structure:

```python
from mdapy.visualization import render, write_png

with read_trajectory("heating.xyz") as trajectory:
    pictures = []
    for frame in (trajectory[0], trajectory[30], trajectory[60]):
        front = frame["positions"][:, 2] < center[2]
        pictures.append(
            render(
                frame,
                atoms=front,
                color=cna.compute(frame),
                box=False,
                view="top",
                width=500,
                height=500,
            )
        )
write_png("images/cluster-melting-atoms.png", np.hstack(pictures))
```

![A copper cluster at 300, 900 and 1500 K](images/cluster-melting-atoms.png)

*The lower half of the cluster seen from above at 300, 900 and 1500 K: fcc atoms in blue,
hcp in red, bcc in amber, the others in white. At 900 K, a part of the crystal is left
inside. At 1500 K, none is left.*

## See also

- [Running molecular dynamics](../simulation/running.md) and [Records and
  frames](../simulation/records.md).
- [EAM](../simulation/potentials/eam.md) and [Energy
  minimization](../simulation/minimize.md).
- [Common neighbor analysis](../analysis/cna.md) and
  [Plots](../analysis/visualization/plots.md).

Next: [Radiation damage in tungsten and MoNbTaVW](radiation-cascade.md).
