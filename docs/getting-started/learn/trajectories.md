# 7. A nanoparticle melts

In lesson 4 you read a trajectory, a sequence of systems, from files. In this lesson you
make one yourself: you heat a copper nanoparticle until it melts, and follow how that
happens. The molecular dynamics runs in MDAPY itself and takes about half a minute on a
laptop.

## Set up

The particle is cut out of a crystal, as in lesson 2, and placed in the middle of a large
box that is not periodic. The potential is the one of lesson 5:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
center = crystal["positions"].mean(axis=0)
inside = crystal.filter(np.linalg.norm(crystal["positions"] - center, axis=1) < 16)
particle = mp.System(
    inside["positions"] - center + 60.0, mp.Box(120.0, pbc=False), elements="Cu"
)

potential = EAM.zhou(["Cu"])
print(len(particle))
```

```text
1436
```

## Heat it

First the atoms get random velocities and settle at 300 K. Then the temperature rises from
300 to 1500 K over 60 ps. With `save_every=500` the engine keeps the atoms every 500
steps:

```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(particle, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2500, ensemble="nvt", temperature=300)
    md.run(30000, ensemble="nvt", temperature=(300, 1500), save_every=500)
    frames, thermo = md.frames, md.thermo
print(len(frames), frames[0])
```

```text
61 System: 1436 atoms (Cu1436)
  box:      120 × 120 × 120 Å, orthogonal, not periodic
  columns:  element, positions (3), velocities (3), image (3)
  info:     timestep = 2500, time = 5
```

`frames` is a tuple of ordinary systems, so you can use everything from the last lessons
on each of them. `thermo` is a polars table with the temperature, the energies and other
quantities during the run.

## One number per frame

`TimeSeries` computes one number for each frame. You can give it your own function, here
one that returns the share of the fcc atoms. `np.interp` then finds the temperature and
the energy at the time of each frame:

```python
from mdapy.analysis import TimeSeries
from mdapy.identify import CommonNeighborAnalysis


def fcc_fraction(frame):
    """The share of the atoms still in an fcc crystal."""
    return CommonNeighborAnalysis().compute(frame).counts()["fcc"] / len(frame)


series = TimeSeries(fcc_fraction).compute(frames)
temperature = np.interp(series.timestep, thermo["step"], thermo["temperature"])
energy = np.interp(series.timestep, thermo["step"], thermo["potential_energy"])
```

## The melting curve

```python
from mdapy.visualization import plot

with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(temperature, series.values)
    top.set_ylabel("Share of fcc atoms")
    bottom.plot(temperature, energy / len(particle))
    bottom.set_ylabel("Energy (eV/atom)")
    bottom.set_xlabel("Temperature (K)")
    plot.save(fig, "images/melting", formats=("png",))
```

![The share of fcc atoms and the energy against temperature](images/melting.png)

*The share of fcc atoms and the energy per atom against the temperature. By about 1200 K
no fcc atoms are left. On the way there the energy rises faster, because melting takes
heat. Bulk copper melts at 1358 K. A particle of 3 nm melts earlier, because many of its
atoms are at the surface and bound less strongly.*

## Look at it

Draw three frames: the start, the middle and the end. Colored by structure, they show that
the surface melts first, while the inside is still a crystal:

```python
from mdapy.visualization import render

for name, frame in (("start", frames[0]), ("middle", frames[35]), ("end", frames[-1])):
    half = frame["positions.x"] < frame["positions.x"].mean()
    render(
        frame,
        f"images/melt-{name}.png",
        atoms=half,
        color=CommonNeighborAnalysis().compute(frame),
        box=False,
        width=500,
        height=500,
        legend=True,
    )
```

![Start](images/melt-start.png){ width="32%" }
![Middle](images/melt-middle.png){ width="32%" }
![End](images/melt-end.png){ width="32%" }

*The particle cut in half, at about 300 K, 1000 K and 1500 K. The fcc atoms are blue.*

## Keep it in a file, and read it back

`write` saves all the frames in one file. `read_trajectory` opens the file without reading
the frames, as in lesson 4, so you can take every tenth frame and read only those:

```python
from mdapy.io import read_trajectory, write

write("melt.xyz", frames)

with read_trajectory("melt.xyz") as trajectory:
    print(len(trajectory))
    every_tenth = trajectory[::10]  # nothing is read yet
    again = TimeSeries(fcc_fraction).compute(every_tenth)
    print(np.round(again.values, 2))
```

The numbers are the share of fcc atoms in every tenth frame. The melting differs a little
from one computer to another, so yours may differ too:

```text
61
[0.61 0.6  0.49 0.26 0.06 0.   0.  ]
```

## Try it

1. The [Lindemann index](../../analysis/lindemann.md) measures how much the distances
   between the atoms fluctuate, which is little in a solid and much in a liquid. Compute
   it for the last 20 frames with `LindemannIndex().compute(frames[-20:])`, and also for
   the first 20.
2. Make the particle larger, with a radius of 25 Å. Does it melt at a higher temperature?

??? note "An answer"

    ```python
    from mdapy.analysis import LindemannIndex

    print(LindemannIndex().compute(frames[:20]).index)  # solid: about 0.01
    print(LindemannIndex().compute(frames[-20:]).index)  # liquid: about 0.13
    ```

Next: [a crystal under load](load.md). See also [Molecular
dynamics](../../simulation/running.md), [Trajectories](../../structures/trajectory.md) and
[Time series](../../analysis/time-series.md).
