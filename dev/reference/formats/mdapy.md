# MDAPY files

The format of MDAPY stores one or more systems exactly as they are in memory: every column with its
type, the box, `info` and the topology. Use it when you want to continue with the same data later,
because the text formats lose some of the types. `read` and `write` recognize the format `mdapy` by
the extension `.mdapy`.

The file is a ZIP archive of [Parquet](https://parquet.apache.org) tables, so you can also open it
without MDAPY, with any program that reads Parquet.

```python
import numpy as np
import mdapy as mp
from mdapy.io import read, write

rng = np.random.default_rng(0)
system = mp.System(
    positions=rng.random((4, 3)) * 5,
    box=mp.Box(5.0),
    elements=["Cu", "Cu", "Zr", "Zr"],
)
frames = [system.with_info(energy=-3.5 - 0.1 * k, step=k) for k in range(3)]
write("run.mdapy", frames)
last = read("run.mdapy", frame=-1)
assert last.table.equals(frames[-1].table)
```

## Contents

| Member | Content |
|---|---|
| `manifest.json` | `format` (`"mdapy"`), `version` (1), the version of MDAPY that wrote the file, the time, the number of frames, the units, and `members`, what the other members contain |
| `frames.parquet` | one row per frame: `frame`, `atoms` (the number of atoms), `member` (its table of atoms), `topology` (its topology, or null), `box_matrix`, `box_origin`, `box_pbc`, `info` (everything, as JSON), and the columns `info.<key>` |
| `atoms/00000000.parquet`, ... | the table of each frame. Its Parquet metadata also contain the box, `info` and the topology of the frame |
| `topology/00000000/bonds.parquet`, ... | the bonds, angles, dihedrals and impropers of a topology, written once for consecutive frames that share it |

If every frame has the same key in `info`, with a number, a boolean, text or a numeric array of one
shape, `frames.parquet` also contains it as a column `info.<key>`. You can thus read a quantity of a
whole trajectory without its atoms:

```python
import io
import zipfile
import polars as pl

with zipfile.ZipFile("run.mdapy") as archive:
    frames_table = pl.read_parquet(io.BytesIO(archive.read("frames.parquet")))
frames_table["info.energy"].to_list()  # [-3.5, -3.6, -3.7]
```

The Parquet tables are compressed with zstd, and the archive does not compress them again. The
members have a fixed date, so the same systems always result in the same tables. Only
`manifest.json` differs, because it contains the time.

## What is kept

- **Columns:** every column with its type. This includes the element type, text, arrays of any shape
  and all widths of integers and reals, such as `int8` and `float32`.
- **`info`:** numbers including NaN and infinity, booleans, text, `None`, NumPy arrays of numbers,
  booleans or text with their type and shape, and nested mappings and sequences. NumPy scalars become
  Python numbers. For any other value, or an integer beyond `int64`, `write` raises
  [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter).
- **The box** and **the topology**, with the type labels and additional columns of its tables.

## Files that were not closed

MDAPY completes the archive when writing ends. If the program stops earlier, for example because a
simulation is killed, the archive has no directory, no `frames.parquet` and no `manifest.json`. You
can still read such a file. MDAPY takes the tables of atoms that are complete, in their order, and
finds the box, `info` and the topology of each frame in the metadata, so every frame
that was written completely is there. This does not work if the file as a whole was compressed, as with `.gz`.

## Errors

When a newer MDAPY wrote the file with a higher `version`, `read` raises
[`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat).
