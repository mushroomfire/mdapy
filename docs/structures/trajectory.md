# Trajectories

`mdapy.io.read_trajectory` opens a file with many frames without reading them. Each frame
is read only when you use it, so a long trajectory never has to fit in memory, and a loop
over it starts at once.

```python
import numpy as np
import mdapy as mp
from mdapy.io import read_trajectory, write

rng = np.random.default_rng(0)
system = mp.System(rng.random((10, 3)) * 5, mp.Box(5.0), elements="Ar")
frames = (
    system.with_columns(positions=system["positions"] + 0.01 * k).with_info(step=k)
    for k in range(100)
)
write("run.xyz", frames)

with read_trajectory("run.xyz") as trajectory:
    first = trajectory[0]  # reads one frame
    every_tenth = trajectory[::10]  # a trajectory of 10 frames, nothing read
    steps = [frame.info["step"] for frame in every_tenth]
    count = len(trajectory)  # 100
    write("every_tenth.mdapy", every_tenth)  # writes the selected frames
```

## Use

`mdapy.io.read_trajectory(path, format=None, *, topology=None, **options)` takes the same
arguments as [`mdapy.io.read`](io.md#reading), except `frame`. The options of the format
apply to every frame. There are two additions: `path` can name [several
files](#several-files), and `topology` is a system that supplies [the bonds and other
columns](#a-topology-for-the-frames) that the frames lack.

The function returns a `Trajectory`:

| Operation | Result |
|---|---|
| `trajectory[i]` | frame `i`, read from the file. Negative indices count from the end |
| `trajectory[a:b:c]` | a `Trajectory` of the selected frames, which shares the open file |
| `trajectory.file_of(i)` | the path of the file that contains frame `i`; the frame is not read |
| `for frame in trajectory` | the frames in order, one at a time |
| `len(trajectory)` | the number of frames |
| `trajectory.path`, `trajectory.format` | the file name and its format. For several files, `path` is the pattern or the first file, and `format` is the format of the first file |
| `trajectory.close()`, `with ...` | close the files |
| `trajectory.map(function)` | the frames after a function was applied to each ([below](#frames-through-a-function)) |

You can open any format that MDAPY reads. A format with a single frame gives a trajectory
of one frame. A trajectory is an iterable of systems, so you can pass it, or a slice of
it, to `mdapy.io.write` for any format with several frames.

## Reading frames

MDAPY finds the frames of a file only as far as you use them. This is why a loop starts at
once even for a file of many gigabytes. `len`, negative indices and slices need to know
the number of frames. The first of them goes through the whole file once, but does not
keep the atoms in memory.

A compressed file is decompressed into memory when it is opened; an uncompressed file is
not loaded. The file stays open until you call `close()`, until a `with` block ends, or
until no trajectory uses it any more.

If the file ends in the middle of a frame, the frames before it are read normally. MDAPY
raises [`FileFormatError`](../reference/api/utilities.md#mdapy.errors.FileFormatError)
when it reaches the incomplete frame.

## Frames through a function

To do the same work on every frame, for example to run some analyses and add their
columns, write a function that takes a frame and returns the new one.
`trajectory.map(function)` then returns the changed frames, and computes each one only
when you use it.

You use the result like a trajectory, with indices, slices, `len` and loops, and you can
call `map` on it again to add another function. Everything that takes a trajectory also
takes it, such as [`TimeAverage`](../analysis/time-average.md),
[`TimeSeries`](../analysis/time-series.md), [`remove_drift`](../analysis/drift.md) and
[`smooth_trajectory`](../analysis/smooth-trajectory.md).

```python
from mdapy.analysis import TimeSeries


def with_height(frame):
    """The frame with the height of each atom above the middle of the box."""
    return frame.with_columns(height=frame["positions.z"] - 2.5)


with read_trajectory("run.xyz") as trajectory:
    analyzed = trajectory.map(with_height)
    mean = TimeSeries("height", "mean").compute(analyzed)  # one value a frame
    last = analyzed[-1]  # the last frame, with its height when it is read
```

## Several files

If a trajectory is spread over several files, give a pattern with `*` or a list. A pattern
stands for all files that match it, in the order of the numbers in their names, so
`dump.10.lammpstrj` follows `dump.9.lammpstrj`. A list keeps its own order. The frames of
each file follow those of the file before, and files with one frame can be mixed with
files with many:

```python
for k in range(3):
    write(f"part.{k * 50}.xyz", [system.with_info(step=k)] * 2)

parts = read_trajectory("part.*.xyz")  # part.0, part.50, part.100: 6 frames
chosen = read_trajectory(["part.100.xyz", "part.0.xyz"])  # 4 frames
```

MDAPY finds the format of each file from its name, so different formats can be mixed too.
If a name does not tell the format, the file is read like the first one. With `format=`
you set one format for all files. At most two files are open at a time, so a pattern may
match thousands of files.

## A topology for the frames

LAMMPS dumps often contain little more than the positions, while the bonds, angles,
charges and molecules are in the data file. Read the data file as a system and pass it as
`topology`. Each frame then has the bonds and columns of that system:

```python
from mdapy.io import read

oxygens = rng.random((4, 3)) * 12 + 1
positions = np.stack(
    [oxygens, oxygens + [0.96, 0, 0], oxygens + [-0.24, 0.93, 0]], axis=1
).reshape(-1, 3)
water = mp.System(
    positions,
    mp.Box(15.0),
    elements=["O", "H", "H"] * 4,
    topology=mp.Topology(
        bonds=[[3 * k, 3 * k + i] for k in range(4) for i in (1, 2)],
        angles=[[3 * k + 1, 3 * k, 3 * k + 2] for k in range(4)],
    ),
).with_columns(
    charge=[-0.8476, 0.4238, 0.4238] * 4, molecule=np.repeat([1, 2, 3, 4], 3)
)
write("water.data", water, atom_style="full")
data = read("water.data")  # ids 1 to 12

# dumps of the positions only, the atoms in any order
for step in range(3):
    shuffled = data.gather(rng.permutation(12)).select("id", "type", "positions")
    write(f"water.{step}.dump", shuffled.with_info(timestep=step))

for frame in read_trajectory("water.*.dump", topology=data):
    frame.topology.bonds  # the eight bonds of the data file
    frame["charge"]  # its charges, in its order
```

A frame read in this way is made as follows, much as OVITO's load trajectory modifier does
it:

- **Atoms.** The atoms have the order of the topology system and are matched by id. Atoms
  that are missing from a frame are left out together with their bonds, angles, dihedrals
  and impropers, and the others are renumbered. Frames with all atoms share the `Topology`
  object of the system.
- **Columns.** The frame has its own columns, and those of the topology system that it
  lacks, such as types, charges and columns of your own. What belongs to one configuration
  only is not taken from the topology system: the velocities, forces, energies and virials of
  the atoms, their magnetic moments, charges computed by DFT, displacements and image flags.
- **Box.** The box is that of the frame. LAMMPS dumps, extended XYZ and MDAPY files record
  along which directions it is periodic, and this is used. Other formats, such as POSCAR,
  are periodic by convention, so the periodicity comes from the topology system.
- **Global values.** The frame has the values of both. Where both have an entry, that of
  the frame is used. The energy, virial, stress and other DFT results, the time and the time
  step of the topology system are left out, since they belong to its own configuration.

The periodicity comes from the dump because a LAMMPS data file cannot record the
boundaries of the simulation. A slab that is read with its dumps therefore stays a slab.
OVITO instead keeps the periodicity of the topology.

If the frames have no ids, each frame must have the same number of atoms as the topology
system, in the same order. If the topology system has ids, they must be 1 to N in order.

Reading a frame raises
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) when

- the frame has atoms that the topology system lacks (OVITO adds them);
- ids repeat, in the frame or in the topology system;
- the frame has ids and the topology system has none;
- the frame has no ids, and the numbers of atoms differ or the ids of the topology system
  are not 1 to N in order.
