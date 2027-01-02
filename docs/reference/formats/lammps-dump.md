# LAMMPS dump

MDAPY reads and writes the text files of the LAMMPS commands `dump atom` and `dump custom`,
as LAMMPS stable_30Sep2026 writes them, with any number of frames. `read` and `write`
recognize the format `lammps-dump` by the extension `.dump` or `.lammpstrj`, or by a name that
starts with `dump.`.

```python
import numpy as np
import mdapy as mp
from mdapy.io import read, write

rng = np.random.default_rng(0)
system = mp.System(
    positions=rng.random((4, 3)) * 5,
    box=mp.Box(5.0),
    elements=["Cu", "Cu", "Zr", "Zr"],
).with_columns(velocities=rng.standard_normal((4, 3)))
frames = (
    system.with_columns(positions=system["positions"] + 0.1 * k).with_info(
        timestep=100 * k
    )
    for k in range(3)
)
write("run.dump", frames)
last = read("run.dump", frame=-1)
last.info["timestep"]  # 200
```

## Options

| Name | Type | Default | Meaning |
|---|---|---|---|
| `units` | str | reading: from the file, else `"metal"`; writing: `"metal"` | `"metal"` or `"real"`. Reading: the units of the file, whatever its `ITEM: UNITS` says. Writing: the units to write. MDAPY does not remember the units in which a dump was read |
| `elements` | list of str | | Reading: the element of each atom type, in the order of the types, for a dump without an `element` column. Writing: the order in which the elements become atom types, for a system without a `type` column. By default this is the order in which they first appear in the frames, so that an element keeps its type in every frame |
| `triclinic` | str | `"auto"` | Writing only: `"auto"`, `"general"` or `"restricted"`, as for [LAMMPS data](lammps-data.md#box). `"restricted"` rotates the vectors of the atoms with the box, [see below](#frames) |
| `columns` | list of str | all columns | Writing only: the columns to write besides `id`, `type`, `element`, `type_label` and the positions |

## Frames

A frame consists of these items:

| Item | Meaning | In MDAPY |
|---|---|---|
| `ITEM: UNITS` | unit system; LAMMPS writes it only in the first frame, and it applies to all | |
| `ITEM: TIME` | elapsed time, in ps (metal) or fs (real) | `info["time"]`, ps |
| `ITEM: TIMESTEP` | timestep | `info["timestep"]` |
| `ITEM: NUMBER OF ATOMS` | | number of rows |
| `ITEM: BOX BOUNDS` | the box and its boundary flags | `box` |
| `ITEM: ATOMS` | the names of the columns | the columns |

A direction is periodic when its boundary flag is `pp`. With `f`, `s` or `m` it is not, and
MDAPY writes `ff` for it.

For a triclinic box (`xy xz yz`), LAMMPS writes the bounds of the box that encloses it, and
MDAPY computes the box itself from them, as the documentation of LAMMPS describes. A general
triclinic box (`abc origin`) keeps its edge vectors and origin. MDAPY writes each form as
LAMMPS does.

With `triclinic="restricted"`, MDAPY rotates a box that has another orientation. The positions,
velocities and forces rotate with it, and so do the other vectors that MDAPY knows (`magmoms`,
`mforces`, `sphere_moment` and `displacement`) and its tensors (`atomic_virials`, `born_charges`
and `elastic_strain`). MDAPY writes every other column as it is. If some of these columns may
contain directions, for example because they have 3, 6 or 9 values per atom, a warning names
them.

## Columns

| Dump columns | MDAPY column | Conversion |
|---|---|---|
| `id` | `id` | |
| `type` | `type` | |
| `element` | `element` | |
| `typelabel` | `type_label` | |
| `mol` | `molecule` | |
| `q` | `charge` | |
| `mass` | `mass` | |
| `x y z`, else `xs ys zs`, else `xu yu zu`, else `xsu ysu zsu` | `positions` | scaled coordinates become Cartesian |
| `ix iy iz` | `image`; beside positions from `xu yu zu` or `xsu ysu zsu`, the columns `ix`, `iy` and `iz` | |
| `vx vy vz` | `velocities` | real: Å/fs to Å/ps, by moving the decimal point, without rounding |
| `fx fy fz` | `forces` | real: kcal/mol/Å to eV/Å |
| `name[1]` ... `name[k]` | `name`, an array column | |

MDAPY makes a vector column only when all three components are in the file. Every other
column keeps its name and values, also a set of coordinates that is not used for the
positions. Names that start with `i_` or `i2_`, and `proc` and `procp1`, become `int64`, and
all others `float64`. The rows keep the order of the file.

**Unwrapped coordinates.** The coordinates `xu yu zu` and `xsu ysu zsu` already include the
periodic images. The flags beside them must not be added again, so they stay plain columns `ix`,
`iy` and `iz`, and the `image` column that MDAPY adds is zero. An analysis such as the
[mean squared displacement](../../analysis/msd.md#parameters) therefore follows the atoms however
far they move between two frames, as it does with `x y z ix iy iz`.

MDAPY writes the columns in this order:

1. `id`, or 1 to N without one; `type`, from the `type` column or from the elements as for
   [LAMMPS data](lammps-data.md#types-masses-and-elements); `element` and `typelabel` if the
   system has them; and `x y z`.
2. `mol`, `q`, `mass`, `ix iy iz`, `vx vy vz` and `fx fy fz`, as far as the columns exist.
3. Every other numeric column under its own name, and an array column as `name[1]` to
   `name[k]`. Booleans become 0 and 1.

If a system has the plain columns `ix`, `iy` and `iz`, its positions include the images. MDAPY
then writes them as `xu yu zu` instead of `x y z`, so that the file reads back the same. If the
system also has an `image` column that is not zero, for example after `wrap`, MDAPY writes
`x y z` with the flags of that column and leaves the three plain columns out.

The first frame starts with `ITEM: UNITS`. The time step is `info["timestep"]`, or 0 without
one, and `ITEM: TIME` appears when `info` has `time`. Other values of `info` are not written.
A dump does not store the types of its columns, so every numeric column comes back as
`float64`, except `id`, `type`, `mol`, `ix iy iz` and the integers named above. Use the
[MDAPY format](mdapy.md) to keep the types.

## Binary dumps { #binary }

A dump whose file name ends in `.bin` is written in binary by LAMMPS. MDAPY reads it as the format
`lammps-binary`, which it recognizes by the extensions `.bin` and `.lammpsbin`; for other names pass
`format="lammps-binary"`. The frames, columns and conversions are those of the text dump above,
whatever the byte order of the machine that wrote the file, and the chunks of all processes are put
together. MDAPY does not write binary dumps.

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

frames = read_trajectory("run.bin", elements=["Cu", "Zr"])
```

A binary dump holds no element names: the columns `element` and `typelabel` hold the numbers of the
types. MDAPY reads them as `type`, and `elements=` names the elements. The other options are `units`
and `elements`, as above, and `columns`, the names of the columns, for files of old LAMMPS versions
that do not store them:

<!-- skip-test -->
```python
read("old.bin", columns=["id", "type", "x", "y", "z"])
```

A file that ends inside a frame, or that is not a binary dump of the styles `atom` or `custom`,
raises [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError) with the byte at which
the frame starts.

## Errors

- When you read a binary dump as a text dump, or a dump of the style `local`, `grid`, `cfg`, `yaml`
  or `xyz`, `read` raises [`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat) and names
  the style. A dump of the style `xyz` is a plain XYZ file: it can be read with `format="extxyz"`
  if `dump_modify element` wrote chemical symbols into it instead of the numbers of the types (see
  [extended XYZ](extxyz.md)).
- When the dump is in other units than metal or real, `read` raises `UnsupportedFormat`. With
  `units="metal"` it reads such a dump and leaves the numbers as they are.
- When you write a column of text other than `element` and `type_label`, `write` raises
  `UnsupportedFormat`. When a value is missing, or the name of a column contains a blank, it
  raises [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter).

## See also

- LAMMPS documentation of `dump`, `dump_modify` and `read_dump`:
  <https://docs.lammps.org/dump.html>,
  <https://docs.lammps.org/dump_modify.html>,
  <https://docs.lammps.org/read_dump.html>
- Triclinic boxes in LAMMPS: <https://docs.lammps.org/Howto_triclinic.html>
