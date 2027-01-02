# Grain tracking

`GrainTracking` follows the grains of a polycrystal through a trajectory. It finds the
grains of each frame with [grain segmentation](grain-segmentation.md), and a grain keeps
its number from frame to frame as long as it keeps most of its atoms and its orientation.
For every frame you get the size, position and orientation of each grain, and the
misorientation and area of each boundary between two grains. A table of events records
the grains that appeared, vanished, merged or split.

The example follows a cylindrical grain of copper that shrinks inside a single crystal,
at 800 K:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import GrainTracking
from mdapy.build import build_crystal, build_polycrystal, rotations_about
from mdapy.calculators import EAM
from mdapy.neighbor import find_overlapping
from mdapy.simulation import MolecularDynamics

# a grain turned by 30 degrees about z, in a cylinder of radius 18 Å inside a
# single crystal of copper; the lattice constant is that at 800 K
a = 3.658
copper = build_crystal("fcc", a, elements="Cu", repeat=(16, 16, 3))
box = copper.box
center = box.matrix.sum(0) / 2
turned = build_polycrystal(
    build_crystal("fcc", a, elements="Cu"),
    box,
    [center],
    orientations=rotations_about("z", [30.0]),
)


def inside(system):
    return np.linalg.norm(system["positions"][:, :2] - center[:2], axis=1) < 18.0


positions = np.concatenate(
    [copper["positions"][~inside(copper)], turned["positions"][inside(turned)]]
)
start = mp.System(positions, box, elements="Cu")
start = start.filter(~find_overlapping(start, 0.7 * a / np.sqrt(2)))

md = MolecularDynamics(start, EAM.zhou(["Cu"]), timestep=0.002)
md.velocities(800.0, seed=1)
frames = list(md.iterate(8000, save_every=500, ensemble="nvt", temperature=800.0))

result = GrainTracking(atom_grains=True).compute(frames)
result.events  # frame 11: grain 1 vanished, its atoms went to grain 0
inner = result.grains.filter(grain=1)
inner["atoms"]  # 760, 773, 670, ..., 368, 334
inner["rotation"]  # degrees since the first frame, 0 to 3
result.boundaries["angle"]  # 30, 31, ..., 33 degrees
result.boundaries["area"]  # Å², 1159, 1186, ..., 786
```

The pictures and the area plot come from the same result:

```python
from mdapy.visualization import LABEL_COLORS, plot, render

for k, name in ((0, "start"), (8, "end")):
    grain = result.atom_grains[k]
    color = np.full((len(grain), 3), 0.8)
    color[grain >= 0] = LABEL_COLORS[grain[grain >= 0] % len(LABEL_COLORS)]
    render(
        frames[k],
        f"images/grain-tracking-{name}.png",
        color=color,
        view="top",
        width=600,
        height=600,
    )

volume = np.linalg.det(box.matrix) / len(frames[0])  # Å³ per atom
height = box.matrix[2, 2]
radius = np.sqrt(inner["atoms"].to_numpy() * volume / (np.pi * height))
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(inner["time"], result.boundaries["area"], "o", label="boundaries['area']")
    ax.plot(inner["time"], 2 * np.pi * radius * height, label="2πRL from the atoms")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Boundary area (Å²)")
    ax.legend()
    plot.save(fig, "images/grain-tracking-area", formats=("png",))
```

![A cylindrical grain at the start](images/grain-tracking-start.png){ width="300" }
![The same grain after 8 ps](images/grain-tracking-end.png){ width="300" }

*The cylindrical grain seen along its axis at the start (left) and after 8 ps (right). It
has shrunk, and both grains keep their numbers and so their colors.*

![Boundary area of the shrinking grain](images/grain-tracking-area.png)

*The area of the boundary in each frame, and the area $2\pi RL$ of a cylinder whose
radius $R$ follows from the number of atoms of the inner grain. The two differ by 1 to
5 %.*

With several grains every grain keeps its number in the same way. Here four columnar
grains are heated to 600 K for 4 ps:

```python
a = 3.658
box = mp.Box(np.diag([16 * a, 16 * a, 3 * a]))
seeds = np.array(
    [[0.2, 0.25, 0.5], [0.72, 0.2, 0.5], [0.3, 0.75, 0.5], [0.78, 0.68, 0.5]]
)
grains = build_polycrystal(
    build_crystal("fcc", a, elements="Cu"),
    box,
    seeds @ box.matrix,
    orientations=rotations_about("z", [0, 22, 45, 67]),
)
grains = grains.filter(~find_overlapping(grains, 0.7 * a / np.sqrt(2)))
md = MolecularDynamics(grains, EAM.zhou(["Cu"]), timestep=0.002)
md.velocities(600.0, seed=1)
frames = list(md.iterate(2000, save_every=500, ensemble="nvt", temperature=600.0))

result = GrainTracking(atom_grains=True).compute(frames)
result.frames["grains"]  # 4 in every frame
result.events  # empty
result.boundaries.filter(frame=0)  # 6 pairs of touching grains

for k, name in ((0, "first"), (4, "last")):
    grain = result.atom_grains[k]
    color = np.full((len(grain), 3), 0.8)
    color[grain >= 0] = LABEL_COLORS[grain[grain >= 0] % len(LABEL_COLORS)]
    render(
        frames[k],
        f"images/grain-tracking-grains-{name}.png",
        color=color,
        view="top",
        width=600,
        height=600,
    )
```

![Four grains at the start](images/grain-tracking-grains-first.png){ width="300" }
![The four grains after 4 ps](images/grain-tracking-grains-last.png){ width="300" }

*The four columnar grains at the start (left) and after 4 ps (right). The boundaries have
moved a little, and each grain has the same color in both pictures.*

## Parameters

`GrainTracking(segmentation=None, *, max_rotation=10.0, min_frames=3,
boundary_smoothing=6.0, atom_grains=False)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `segmentation` | `GrainSegmentation` | `None` | | how the grains of each frame are found, with `adopt_orphans=True`; the default is `GrainSegmentation()` |
| `max_rotation` | float64 | 10 | degrees | a grain whose orientation changes by more than this from one frame to the next counts as another grain; above 0 and below 30 |
| `min_frames` | int64 | 3 | frames | a grain that appears later and lasts fewer frames is not reported, see below |
| `boundary_smoothing` | float64 | 6 | Å | the radius over which the normal of a boundary is averaged to measure its area |
| `atom_grains` | bool | `False` | | also keep the grain of every atom in every frame |

`compute(frames, *, progress=None, cancel=None)` takes the frames of one run in the order
of time, for example a list, a `Trajectory` or `MolecularDynamics.iterate`. It reads them
once. Atoms are matched by their `id` column, or by their order when there is none, and
every frame must have the same atoms. The time of a frame is `info["time"]` in ps, when it
has one. `progress` and `cancel` work as for [every analysis](index.md#parameters).

Without a `threshold` in the `segmentation`, each frame takes the threshold chosen for it,
but never less than the threshold of the first frame. A threshold that is too low splits a
large grain into pieces, and the merge distances grow with the size of the grains. So the
first frame should be representative of the run, for example an equilibrated structure
rather than one that was just built. A `threshold` that you set is used in every frame, so
check that it still suits the grains at the end of the run.

`min_frames` counts frames, not time, so the same value means a different duration when you
save the frames at another interval. A grain that appears after the first frame and lasts
fewer frames gives its atoms back to the grain that held most of them. A grain that is gone
for at most `min_frames - 2` frames gets its number again when it returns. Use
`min_frames=1` to see every grain.

## Results

`compute` returns a `GrainTrackingResult`. Grain numbers start at 0. The grains of the first
frame are numbered by decreasing size, and a grain that appears later gets the next free
number. Four of the attributes are polars data frames, and each of their rows starts with
`frame` (int64) and `time` (float64, ps, null when the frames have no time).

| Attribute | Columns or meaning |
|---|---|
| `grains` | one row per grain and frame: `grain`, `atoms`, `structure`, `x y z` (center, Å), `qx qy qz qw` (orientation, continuous over the frames), `rotation` (degrees since the grain was first seen), `axis_x axis_y axis_z` (its axis in the axes of the box), `overlap` (share of the atoms kept from the previous frame), `neighbors` |
| `boundaries` | one row per pair of touching grains and frame: `grain_1` < `grain_2`, `angle` (disorientation, degrees), `axis_1 axis_2 axis_3` (its axis in the axes of the crystal), `area` (Å²); the angle and axis are null for grains of different structures |
| `events` | `kind` (`"appeared"`, `"vanished"`, `"merged"` or `"split"`), `grain`, `other` (the grain that gave or took most of its atoms, -1 for none), `atoms` |
| `frames` | `grains`, `crystalline` (share of atoms that polyhedral template matching recognizes), `threshold` (the threshold of the segmentation of the frame) |
| `threshold` | float64, the threshold of the first frame |
| `atom_grains` | (T, N) int32, the grain of each atom in each frame, -1 for none, with the atoms in the order of the first frame; only with `atom_grains=True` |

A run of many large frames needs much memory for `atom_grains`, 4 bytes for each atom and
frame. The tables need far less.

## Errors

The constructor raises `InvalidParameter`

- when `segmentation` is not a `GrainSegmentation`, or has `adopt_orphans=False`;
- when `max_rotation` is not above 0 and below 30;
- when `min_frames` is not a positive integer;
- when `boundary_smoothing` is not positive.

`compute` raises `InvalidParameter` when there are no frames or no atoms, when the frames
have different numbers of atoms or different ids, and when the
[segmentation](grain-segmentation.md#errors) of a frame fails. The message names the frame.

If the median overlap of the grains between two frames is below 0.7, `compute` gives a
warning. The frames are then probably too far apart to follow the grains.

## Limits

- The area of a boundary is averaged over `boundary_smoothing`. Flat boundaries came out
  within 1 % of their area and a spherical grain 1 to 3 % low.
- At a free surface MDAPY cuts the Voronoi cells of the surface atoms at the vacuum. For
  films with two grains the area was within 3 % from 18 Å of thickness on, and within 7 %
  at 12 Å.
- A crystal whose two parts differ by a shift, but not by an orientation, can be two grains
  with a boundary of 0 degrees between them. This can happen to a built structure whose
  grain does not fit the periodic box.
- The grains of each frame come from the segmentation, so atoms in a disordered region are
  given to a neighboring grain.

## Definition

**Which grains are the same.** A grain of one frame can continue as a grain of the next
frame when they share at least half of the atoms of the smaller one, have the same
structure, and differ in orientation by at most `max_rotation`. The links are taken from
the largest number of shared atoms down, and each grain is linked at most once. The
`overlap` of a grain is the share of its previous atoms that it keeps.

**Events.** A grain without a link appears. When a grain that has no link took most of the
atoms from a grain that is still there, that grain split. A grain that is gone, and whose
atoms mostly went to a linked grain of a similar orientation, merged with it. Otherwise it
vanished.

**Disorientation.** The disorientation of two grains is the smallest rotation angle that
turns the lattice of one into the lattice of the other, over the 24 rotations of a cubic
lattice or the 12 rotations of a hexagonal one. Its axis is given in the axes of the
crystal, with the signs removed by the symmetry.

**Boundary area.** MDAPY takes the faces of the Voronoi cells between atoms of two grains.
The normal of each face is averaged with the normals of the faces of the same pair within
`boundary_smoothing`, with the weight $1 - (r / R)^2$. The area of the face is then
projected onto this mean normal, so that the atomic roughness does not add to the area.

!!! quote "Please cite"
    The references of [grain segmentation](grain-segmentation.md), and for the tracking of
    grains [Panzarino and Rupert (2014)](../reference/references.md#panzarino2014) and
    [Hoffrogge and Barrales-Mora (2017)](../reference/references.md#hoffrogge2017).
