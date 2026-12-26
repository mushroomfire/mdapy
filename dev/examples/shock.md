# Shock and spall in copper

When a piston is driven into a crystal, a shock wave runs ahead of it. Its front is only a
few atomic planes thick. In the front, matter at rest is compressed and accelerated to the
velocity of the piston in one step.

When the piston stops, a release wave follows the shock. When the shock reaches the free
surface on the other side, it is reflected as a second release wave. Where the two release
waves meet, they pull the copper apart. This is called spall.

This example drives copper along [001] with a moving [wall](../simulation/walls.md) for 5
ps and then removes the wall. It follows

- the waves, with the [spatial binning of moving
  atoms](../analysis/spatial-binning.md#moving-atoms) in [fixed
  slabs](../analysis/spatial-binning.md#fixed-bins);
- the velocity of the free surface, which is what an experiment measures;
- the structure of the crystal and the voids that open in it, with [common neighbor
  analysis](../analysis/cna.md).

The simulation runs in MDAPY on a [GPU](../simulation/gpu.md). For 320000 atoms, the 40 ps
of shock, release and spall took 4 minutes on one V100.

## The crystal

The crystal is 73 nm long along z. It is first brought to 300 K at zero pressure. Then its
box is opened along z, so that the bottom and the top are free surfaces.

<!-- skip-test -->
```python
import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"], device="cuda")
crystal = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(20, 20, 200)
)  # 320000 atoms
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system

box = mdapy.Box(warm.box.matrix, origin=warm.box.origin, pbc=(True, True, False))
warm = warm.with_box(box)
```

## The piston and its release

A wall starts 1 Å below the crystal and moves up at 10 Å/ps, which is 1 km/s, for 5 ps.
The next run has no wall. Every 0.2 ps, the script records two things:

- **The slabs.** The potential computes the virial of each atom, and slabs of 5 Å collect
  the stress along z and the velocity of their center of mass. The slabs do not move, and
  the atoms pass through them. They reach from 10 nm below the crystal to 40 nm above it,
  because the box grows with the atoms that fly off.
- **The free surface.** Its atoms are those within 3 Å of the top at the start, which are
  the two topmost planes. The script always follows these same atoms, wherever they go, and
  records their mean velocity.

It also keeps a few frames for the pictures.

<!-- skip-test -->
```python
from mdapy.analysis import SpatialBinning
from mdapy.simulation.controls import Wall

z = warm["positions.z"]
surface = z > z.max() - 3.0  # the last planes of the free surface
bounds = [(-100.0, float(warm.box.matrix[2, 2]) + 400.0)]
slabs = int((bounds[0][1] - bounds[0][0]) / 5.0)
stress = SpatialBinning("atomic_virials", slabs, reduction="stress", bounds=bounds)
velocity = SpatialBinning("velocities", slabs, reduction="mass_mean", bounds=bounds)

records, kept = [], {}


def record(frame, start):
    t = round(frame.info["time"] - start, 3)
    frame = copper.compute(frame, ("atomic_virials",)).attach(frame)
    moving = velocity.compute(frame)
    records.append(
        {
            "time": t,
            "stress": stress.compute(frame).values[:, 2, 2],
            "velocity": moving.values[:, 2],
            "counts": moving.counts,  # atoms in each slab
            "surface": frame["velocities"][surface, 2].mean(),
        }
    )
    if t in (5, 14, 18, 22, 26, 32, 40):
        kept[t] = frame


piston = Wall(position=float(z.min()) - 1.0, velocity=10.0)
with MolecularDynamics(warm, copper, timestep=0.001) as md:
    start = md.system.info["time"]
    for frame in md.iterate(5000, save_every=200, controls=piston):
        record(frame, start)
    for frame in md.iterate(35000, save_every=200):  # no piston
        record(frame, start)
z = stress.compute(kept[40]).centers[0]  # the slabs, from (0, 0, 0)
```

## The waves

Plot the stress along z in every slab against time, which is the wave diagram of the run,
and the velocity of the free surface:

<!-- skip-test -->
```python
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from mdapy.visualization import plot

time = np.array([r["time"] for r in records])
waves = np.array([r["stress"] for r in records])  # GPa, tension > 0
waves[np.array([r["counts"] for r in records]) == 0] = np.nan  # no atoms, no color
with plot.style():
    fig, (a, b) = plot.figure("double", 70, ncols=2, width_ratios=(1.6, 1))
    mesh = a.pcolormesh(
        z / 10,
        time,
        waves,
        cmap="berlin",  # dark at zero, apart from the white of no atoms
        norm=TwoSlopeNorm(0.0, vmin=-50.0, vmax=20.0),  # the pull in full red
        shading="nearest",
    )
    fig.colorbar(mesh, ax=a, label="Stress along z (GPa), tension > 0")
    a.set(xlabel="z (nm)", ylabel="Time (ps)", xlim=(-5, 105))
    b.plot(time, [r["surface"] / 10 for r in records])
    b.set(xlabel="Time (ps)", ylabel="Velocity of the free surface (km/s)")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/shock-spall-wave", formats=("png",))
```

![The stress along z of the copper against its place and time, and the velocity of its free surface](images/shock-spall-wave.png)

*a: The stress along z. Slabs without atoms are white, and slabs without stress are dark.
The piston drives a shock (blue) that moves at 5.2 km/s. The stress behind it is about 45
GPa, as the jump condition ρ₀ U_s u_p = 8.70 g/cm³ × 5.2 km/s × 1.0 km/s gives, and up to
51 GPa in single slabs. The piston stops at 5 ps, and a release follows the shock and
weakens it. At 14 ps, the shock reaches the free surface at 73 nm and returns as a
release. The two releases meet near 66 nm, where the tension (red) reaches 19.3 GPa at 21
ps. The copper spalls there, and in the layer that breaks off, the scab, waves run back
and forth between its two surfaces. b: When the shock is reflected at the free surface,
the surface jumps to 2.0 km/s, twice the velocity of the piston. It slows down to 0.50
km/s as the release behind the shock arrives. At 25.6 ps it speeds up again, because the
compression that the spall sends back reaches it. Experiments determine the spall strength
from this pull-back signal.*

## The spall

Draw a slice 1.2 nm thick across x of each kept frame, with the atoms colored by their
structure. All frames are drawn in the box of 40 ps:

<!-- skip-test -->
```python
from matplotlib.lines import Line2D

from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

cna = CommonNeighborAnalysis()
box = kept[40].box
with plot.style():
    fig, axes = plot.figure("double", 150, nrows=len(kept))
    for ax, (t, frame) in zip(axes, sorted(kept.items())):
        x = frame["positions.x"]
        middle = np.abs(x - 0.5 * (x.min() + x.max())) < 6.0
        structures = cna.compute(frame)
        picture = render(
            frame.with_box(box),
            atoms=middle,
            color=structures,
            view=(1.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            width=2000,
            height=170,
        )
        ax.imshow(picture)
        ax.set_axis_off()
        ax.text(
            -0.01, 0.5, f"{t:g} ps", transform=ax.transAxes, ha="right", va="center"
        )
    handles = [
        Line2D([], [], color="0.3", marker="o", ls="", mfc=color, mew=0.5, label=name)
        for name, color in zip(structures.names[:4], structures.colors[:4])
    ]
    fig.legend(handles=handles, loc="upper center", ncols=4, frameon=False)
    plot.save(fig, "images/shock-spall-frames", formats=("png",))
```

![Slices of the copper at 5 to 40 ps, from the shock to the spall](images/shock-spall-frames.png)

*z runs from left to right.*

- *5 ps: Behind the front, stacking faults cross on the {111} planes, each two layers of
  hcp atoms. Just behind the front, the lattice is compressed along z alone and distorted
  towards bcc.*
- *14 ps: The shock has crossed the whole crystal.*
- *18 ps: The two releases have met near 66 nm, and the copper there loses its order under
  tension.*
- *22 ps: Voids open there.*
- *26 ps: The voids grow and join. Another void has opened apart from them, nearer to the
  piston.*
- *32 ps: The scab has torn off.*
- *40 ps: The scab flies away from the rest, and the box has grown with it.*

*From 22 to 32 ps, a release runs back through the copper and distorts it towards bcc on
its way.*

## See also

- [Walls](../simulation/walls.md), [Hugoniostat](../simulation/hugoniostat.md) and
  [Multiscale shock technique](../simulation/msst.md).
- [Spatial binning](../analysis/spatial-binning.md) and [Common neighbor
  analysis](../analysis/cna.md).

Next: [A metallic glass film](glass-film.md).
