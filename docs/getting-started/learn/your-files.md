# 4. Your own files

Now you can analyze your own simulations. A typical task starts with a folder of LAMMPS
dumps. You analyze every frame, and you save the result as a file for OVITO or as a table.
So that this page runs anywhere, it first makes four small dumps. Skip this block if you
have your own:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.io import write

rng = np.random.default_rng(0)
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
crystal = crystal.with_columns(id=np.arange(1, len(crystal) + 1))
for step in (0, 1000, 2000, 10000):
    shaken = crystal.with_columns(
        positions=crystal["positions"]
        + rng.normal(0, 0.1 + step / 25000, (len(crystal), 3))
    )
    write(f"dump.{step}.lammpstrj", shaken.with_info(timestep=step))
```

## One frame

`read` loads a file and finds its format from the name. Print the frame to see which
columns it has:

```python
from mdapy.io import read

frame = read("dump.1000.lammpstrj")
print(frame)
```

```text
System: 4000 atoms (Cu4000)
  box:      36.15 × 36.15 × 36.15 Å, orthogonal, periodic x y z
  columns:  id, type, element, positions (3)
  info:     timestep = 1000
```

Some dumps contain only the types of the atoms, not their elements. You can then add the
elements with `with_columns`, or read them from a [data
file](../../structures/trajectory.md#a-topology-for-the-frames).

## All the frames

`read_trajectory` opens many files as one trajectory. With a pattern such as
`dump.*.lammpstrj` it takes the files in the order of the numbers in their names, so
`dump.10000` comes after `dump.2000`. To analyze all frames, write the analysis of one
frame as a function and give it to `map`:

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory


def analyzed(frame):
    """The frame with the structure of each atom."""
    return frame.with_columns(CommonNeighborAnalysis().compute(frame))


with read_trajectory("dump.*.lammpstrj") as trajectory:
    print(len(trajectory))
    for frame in trajectory.map(analyzed):
        print(frame.info["timestep"], (frame["cna_structure"] == 1).mean())
```

```text
4
0 0.99875
1000 0.904
2000 0.5
10000 0.0
```

The column `cna_structure` contains a number for each structure, and 1 means fcc. The
program prints the share of fcc atoms, which falls as the atoms are displaced further.
`map` runs your function only when a frame is used, so there is one frame in memory at a
time, however long the trajectory is.

## Write the result

`write` accepts the analyzed trajectory as well. OVITO can open the file and shows the
column `cna_structure`:

```python
with read_trajectory("dump.*.lammpstrj") as trajectory:
    write("analyzed.xyz", trajectory.map(analyzed))
```

## A table of the results

If you need only a few numbers from each frame, collect them in a list. polars makes a
table of the list and writes it as CSV or in another format:

```python
import polars as pl

rows = []
with read_trajectory("dump.*.lammpstrj") as trajectory:
    for frame in trajectory.map(analyzed):
        rows.append(
            {
                "timestep": frame.info["timestep"],
                "fcc": int((frame["cna_structure"] == 1).sum()),
                "z_max": frame["positions.z"].max(),
            }
        )
table = pl.DataFrame(rows)
table.write_csv("results.csv")
print(table)
```

```text
shape: (4, 3)
┌──────────┬──────┬───────────┐
│ timestep ┆ fcc  ┆ z_max     │
│ ---      ┆ ---  ┆ ---       │
│ i64      ┆ i64  ┆ f64       │
╞══════════╪══════╪═══════════╡
│ 0        ┆ 3995 ┆ 34.595473 │
│ 1000     ┆ 3616 ┆ 34.749221 │
│ 2000     ┆ 2000 ┆ 34.774301 │
│ 10000    ┆ 0    ┆ 35.635328 │
└──────────┴──────┴───────────┘
```

## Large systems

Three things help with millions of atoms:

- **Choose the number of threads.** MDAPY uses all of them by default, which is rarely
  right on a shared machine. `mdapy.set_num_threads(8)` limits it to 8.
- **Share the neighbor list.** Analyses that need the same neighbors can use one list,
  which saves most of the time spent on the search. See [Sharing neighbor
  lists](../../examples/neighbor-lists.md).
- **Draw on the GPU.** `render(..., device="gpu")` is about ten times faster on a GPU
  with ray tracing units. See
  [Rendering](../../analysis/visualization/rendering.md).

## Try it

1. Write only the atoms that are not fcc into `defects.xyz`, frame by frame.
   `frame.filter("...")` keeps the atoms that meet a condition.
2. Count the fcc atoms in every second dump only.

??? note "An answer"

    ```python
    with read_trajectory("dump.*.lammpstrj") as trajectory:
        not_fcc = (frame.filter("cna_structure != 1") for frame in trajectory.map(analyzed))
        write("defects.xyz", not_fcc)  # 5, 384, 2000 and 4000 atoms

    with read_trajectory("dump.*.lammpstrj") as trajectory:
        for frame in trajectory[::2].map(analyzed):  # nothing is read until it is used
            print(frame.info["timestep"], int((frame["cna_structure"] == 1).sum()))
    ```

    ```text
    0 3995
    2000 2000
    ```

## Next

So far you have analyzed structures. The next four lessons compute with them: [energies
and relaxation](energy.md), [a property of a material](property.md), [a nanoparticle
melts](trajectories.md) and [a crystal under load](load.md).
