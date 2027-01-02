# Reading and writing files

`mdapy.io.read` reads one frame of a file and returns a [`System`](system.md).
`mdapy.io.write` writes one or more systems to a file. MDAPY finds the format from the
file name, and compressed files need no extra step. To go through all the frames of a
file, use [`read_trajectory`](trajectory.md).

```python
import mdapy as mp
from mdapy.io import formats, read, write

water = mp.System(
    positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    box=mp.Box(10.0),
    elements=["O", "H", "H"],
    info={"energy": -14.2},
)
write("water.xyz", water)
same = read("water.xyz")
assert same.table.equals(water.table.select(same.table.columns))

write("frames.xyz.gz", [water, water.with_columns(positions=water["positions"] + 1.0)])
last = read("frames.xyz.gz", frame=-1)
formats()  # the formats mdapy can read and write
```

## Reading

`mdapy.io.read(path, format=None, *, frame=0, **options)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `path` | str or path | | The file to read. |
| `format` | str | from the name | The name of the [format](#formats). |
| `frame` | int32 | `0` | The frame to read when the file has several. Negative values count from the end. |
| `**options` | | | Options of the format, listed on the page of the format. |

`read` returns a `System`. It recognizes compressed files by their first bytes, whatever
their name: gzip, bzip2, xz, and zstd with Python 3.14 or newer.

To read frame `k`, MDAPY skips the frames before it without reading their atoms. A
negative `frame`, such as `frame=-1`, needs a pass through the whole file. An uncompressed
file is not loaded into memory as a whole, but a compressed file is first decompressed
into memory.

## Writing

`mdapy.io.write(path, systems, format=None, **options)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `path` | str or path | | The file to write. An existing file is replaced. |
| `systems` | `System` or iterable of `System` | | One system, or several if the format allows several frames. |
| `format` | str | from the name | The name of the [format](#formats). |
| `**options` | | | Options of the format, listed on the page of the format. |

If you pass an iterator, such as a generator, to a format with several frames, `write`
takes one system at a time, so a long trajectory does not have to fit in memory. The file
gets its name only once it is complete. If writing fails, the incomplete file is removed
and an older file of that name stays as it was.

## Compressed files

To write a compressed file, end its name in `.gz`, `.bz2`, `.xz` or `.zst`.

We recommend `.gz`. MDAPY compresses it on all threads, and most other programs that read
compressed files can read it. The other three are compressed on one thread, so they take
much longer, and the file is not much smaller. [Reading and writing
files](../performance/files.md) lists the times for gzip.

## Formats

| Name | Extensions | Read | Write | Frames | Page |
|---|---|---|---|---|---|
| `cif` | `.cif`, `.mcif` | yes | yes | several | [CIF](../reference/formats/cif.md) |
| `extxyz` | `.xyz`, `.extxyz` | yes | yes | several | [Extended XYZ](../reference/formats/extxyz.md) |
| `lammps-binary` | `.bin`, `.lammpsbin` | yes | no | several | [LAMMPS dump](../reference/formats/lammps-dump.md#binary) |
| `lammps-data` | `.data`, `.lmp`, names `data.*` | yes | yes | one | [LAMMPS data](../reference/formats/lammps-data.md) |
| `lammps-dump` | `.dump`, `.lammpstrj`, names `dump.*` | yes | yes | several | [LAMMPS dump](../reference/formats/lammps-dump.md) |
| `outcar` | `.outcar`, names `OUTCAR*` | yes | no | several | [VASP OUTCAR](../reference/formats/outcar.md) |
| `pdb` | `.pdb`, `.ent` | yes | yes | several | [PDB](../reference/formats/pdb.md) |
| `pos` | `.pos` | yes | yes | one | [POS and ePOS](../reference/formats/pos.md) |
| `epos` | `.epos` | yes | yes | one | [POS and ePOS](../reference/formats/pos.md) |
| `poscar` | `.vasp`, `.poscar`, names `POSCAR*`, `CONTCAR*` | yes | yes | one | [VASP POSCAR](../reference/formats/poscar.md) |
| `vasprun` | names `*vasprun*.xml` | yes | no | several | [VASP vasprun.xml](../reference/formats/vasprun.md) |
| `xdatcar` | `.xdatcar`, names `XDATCAR*` | yes | no | several | [VASP XDATCAR](../reference/formats/xdatcar.md) |
| `mdapy` | `.mdapy` | yes | yes | several | [MDAPY files](../reference/formats/mdapy.md) |

`mdapy.io.detect_format(path)` returns the format that belongs to a file name. It ignores
a compression suffix, and capital letters in the extension make no difference. Name
patterns such as `data.*` count only when no extension matches. If no format fits the
name, or more than one, it raises
[`UnsupportedFormat`](../reference/api/utilities.md#mdapy.errors.UnsupportedFormat). In
that case, pass `format=` to `read` or `write`.

`mdapy.io.formats()` returns the formats, their extensions and what MDAPY can do with them
as a polars DataFrame.

## Numbers in text files

MDAPY avoids rounding when it reads and writes numbers as text:

- **Reading** returns the double closest to the decimal number in the file, exactly as
  Python's `float()` does. The decimal point is always `.`, even if the program has set a
  locale that uses a comma, as GUI toolkits do.
- **Writing** uses the shortest text that reads back to the same double.
- **Unit conversions by a power of ten** add no rounding and are exact in both directions.
  An example is a velocity in Å/fs in a file and in Å/ps in MDAPY.

Numbers that a file stores as they are in the system therefore read back exactly the same.
These formats store some of them in another form:

- A [POSCAR](../reference/formats/poscar.md) contains fractional coordinates by default, so
  the positions can change in their last digits. It also has no origin of the box. If the
  origin is not zero, it is lost, and the positions move with the box.
- A [LAMMPS dump](../reference/formats/lammps-dump.md) contains the outer bounds of a tilted
  box. The box vectors and the origin are calculated from them and can change in their last
  digits.
- A [CIF](../reference/formats/cif.md) and a [PDB](../reference/formats/pdb.md) file turn the box to
  their own orientation and drop its origin; a PDB keeps three decimals of a coordinate.
- [POS and ePOS](../reference/formats/pos.md) files contain single-precision numbers, which have about
  7 digits.

## Errors

| Exception | When |
|---|---|
| [`FileFormatError`](../reference/api/utilities.md#mdapy.errors.FileFormatError) | The file does not follow its format. The message starts with `file:line:`, and the exception has `path` and `line` attributes. |
| [`UnsupportedFormat`](../reference/api/utilities.md#mdapy.errors.UnsupportedFormat) | Unknown format name, a format that cannot be read or written, or zstd before Python 3.14. |
| [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) | The frame does not exist, or a system cannot be written in the format. |
| `FileNotFoundError` | The file does not exist. |
