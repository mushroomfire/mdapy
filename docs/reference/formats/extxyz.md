# Extended XYZ

A file in the extended XYZ format contains one or more frames, each with columns per atom, a
lattice and values of the whole frame such as the energy. It is the usual format of training
sets. MDAPY reads and writes the conventions of ASE
([Larsen et al. (2017)](../references.md#larsen2017)) and GPUMD
([Fan et al. (2022)](../references.md#fan2022)). `read` and `write` recognize the format
`extxyz` by the extension `.xyz` or `.extxyz`.

```python
from pathlib import Path
import numpy as np
import mdapy as mp
from mdapy.io import write

system = mp.System(
    positions=[[0.0, 0.0, 0.0], [1.8, 1.8, 0.0]],
    box=mp.Box(3.6),
    elements=["Cu", "Cu"],
    info={"energy": -7.0, "config_type": "fcc"},
).with_columns(forces=np.zeros((2, 3)))
write("cu.xyz", system)
print(Path("cu.xyz").read_text())
```

writes

```text
2
Lattice="3.6 0.0 0.0 0.0 3.6 0.0 0.0 0.0 3.6" Properties=species:S:1:pos:R:3:forces:R:3 pbc="T T T" energy=-7.0 config_type=fcc
Cu 0 0 0 0 0 0
Cu 1.8 1.8 0 0 0 0
```

A frame begins with a line for the number of atoms and a comment line of `key=value` pairs.
Then there is one line per atom, and the key `Properties` describes its columns. The next frame
follows directly, and blank lines are allowed only at the end of the file.

## Options

Reading has no options. Writing has one:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `columns` | list of str | all columns | the columns to write. MDAPY always writes `element` and `positions`, and writes them first |

## Per-atom columns

`Properties` describes each column as `name:type:width`. The type is `R` (real), `I` (integer),
`L` (logical, `T` or `F`) or `S` (text). MDAPY knows the following names. If such a property has
another type or width than in this table, `read` raises
[`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError).

| Property | MDAPY column | Conversion |
|---|---|---|
| `species:S:1` | `element` | Symbols are capitalized, so `CU` becomes `Cu`. |
| `Z:I:1` | `element` | Atomic numbers; used when there is no `species`. |
| `pos:R:3` | `positions` | |
| `vel:R:3` | `velocities` | Å/fs (GPUMD) to Å/ps. |
| `momenta:R:3` | `velocities` | ASE momenta divided by the masses (from `mass`, or the standard atomic weights), from amu·Å per ASE time unit, Å·(amu/eV)<sup>1/2</sup> ≈ 10.18 fs, to Å/ps. |
| `force:R:3`, `forces:R:3` | `forces` | |
| `mass:R:1`, `masses:R:1` | `mass` | |
| `charge:R:1`, `initial_charges:R:1` | `charge` | |
| `energies:R:1`, `energy_atom:R:1` | `atomic_energies` | |
| `atomic_virials:R:9` | `atomic_virials` | 3×3, row by row. |
| `born_charges:R:9` | `born_charges` | 3×3, row by row. |
| `magmoms:R:1`, `magmoms:R:3` | `magmoms` | Magnetic moments in Bohr magnetons: numbers along z, or vectors. |
| `mforces:R:1`, `mforces:R:3` | `mforces` | The force on each moment, −∂E/∂**m**, in eV per Bohr magneton. |
| `sphere_moment:R:1`, `sphere_moment:R:3` | `sphere_moment` | The moments within a sphere around each atom, in Bohr magnetons ([DFT](../../dft/dft.md#the-results-in-the-system)). |

Sometimes two properties belong to the same column of MDAPY, such as `force` and `forces`. The
one that has the name of the column then becomes the column. If neither has it, as with `vel`
and `momenta`, the first in the file does. The other keeps its own name.

Any other property becomes a column of its own name with the type `float64`, `int64`, boolean or
text, and an array column when the width is above 1. A frame without `Properties` has the columns
`species:S:1:pos:R:3`, like a plain XYZ file.

When MDAPY writes a file, `element` becomes `species`, `positions` becomes `pos`, `velocities`
becomes `vel` in Å/fs, and `atomic_energies` becomes `energies`. The other columns keep their
names. An array column with more than one dimension per atom is written flat, row by row.

The file does not store the widths of numbers. Integers therefore come back as `int64` and
`float32` as `float64`, and nested arrays come back flat, except `atomic_virials` and
`born_charges`. Use the [MDAPY format](mdapy.md) to keep every type and shape.

## The comment line

| Key | Meaning | In MDAPY |
|---|---|---|
| `Lattice` | 9 numbers: the lattice vectors **a**, **b**, **c**, one after the other | `box.matrix` |
| `pbc` | `T` or `F` for each direction, or one for all; with a `Lattice`, the default is `T T T` | `box.pbc` |
| `Origin` | 3 numbers: the corner of the box; written only when not zero | `box.origin` |
| `Properties` | the per-atom columns, see above | |
| `energy` | total energy, eV | `info["energy"]` |
| `virial` | 9 numbers in Fortran order, or 6 in Voigt order (xx yy zz yz xz xy), eV | `info["virial"]`, 3×3 |
| `stress` | the same layout, eV/Å<sup>3</sup>, positive under tension | `info["stress"]`, 3×3, GPa |

MDAPY recognizes these keys in upper and lower case, because GPUMD writes them in lower case. A
frame without `Lattice` gets a box around its atoms that is not periodic (see
[Simulation box](../../structures/box.md)). It must not have an `Origin` or a `pbc` that is true. A
`Lattice` of zeros with `pbc` false counts as no `Lattice`.

**Other keys** become entries of `info` and keep their case. MDAPY reads a value as the first of
these that fits:

- an `int64`, a `float64` or a boolean (`T`, `F`, `True`, `False`, `true`, `false`, `TRUE`,
  `FALSE`);
- an array of one of these types, separated by blanks or commas;
- JSON after the prefix `_JSON `;
- text.

A key without a value is `True`. A value that contains blanks is quoted with `""`, `''`, `{}` or
`[]`, and a backslash makes the next character literal.

**A free comment.** Plain XYZ files often have a comment without any `=`, such as
`water, relaxed with PBE`. MDAPY keeps it whole as `info["comment"]` and writes it back as
`comment="..."`.

**Writing `info`.** MDAPY writes numbers, booleans, text and one-dimensional arrays of several
numbers directly. For everything else it uses `_JSON`: arrays of another shape, mappings, `None`,
integers beyond `int64`, text with a line break, and text that would otherwise come back as a
number. The values stay the same, but a list of numbers comes back as a NumPy array, and any other
list as a tuple.

## Other programs

- **ASE** stores momenta instead of velocities, and MDAPY converts them when it reads a file.
  MDAPY writes `vel`, which ASE keeps as an array of that name. ASE takes a property `charge` for
  charges that a calculator computed.
- **OVITO** writes velocities as `velo`, in the units in which it received them, and reads the
  `vel` of MDAPY as a property of that name. MDAPY keeps `velo` as a column of that name, because
  the file does not say its units. If the velocities came from LAMMPS in metal units, they are
  in Å/ps, and `system.with_columns(velocities=system["velo"])` makes them the velocities of the
  system.
- **GPUMD** training files (`train.xyz`) contain `energy`, the force on each atom as `force`, and
  either `virial` in eV or `stress` in eV/Å<sup>3</sup> with the sign of the table above.

!!! warning "The stress of `dump_exyz` and `dump_xyz`"
    The commands `dump_exyz` and `dump_xyz` of GPUMD write the pressure tensor under the key
    `stress`, positive under compression. This is the opposite sign, and MDAPY reads the value as
    it is written. Change the sign yourself for such files.

## Errors

- When the system has no `element` column, `write` raises
  [`MissingProperty`](../api/utilities.md#mdapy.errors.MissingProperty).
- When a column has a type that the format does not know, a missing value, or text that is empty
  or contains a blank, `write` raises an error that names the column.
- When `info` contains the key `Lattice`, `pbc`, `Origin` or `Properties` in any case, or
  `energy`, `virial` or `stress` with capital letters, or a key with a line break, `write` raises
  [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter).

## See also

- Extended XYZ specification, libAtoms: <https://github.com/libAtoms/extxyz>
