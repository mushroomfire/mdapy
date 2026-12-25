# LAMMPS data

MDAPY reads and writes the data files of LAMMPS
([Thompson et al. (2022)](../references.md#thompson2022)), which its commands `read_data` and
`write_data` use, as LAMMPS stable_30Sep2026 defines them. It supports the atom styles of
molecular dynamics: `atomic`, `charge`, `bond`, `angle`, `molecular` and `full`. `read` and
`write` recognize the format `lammps-data` by the extension `.data` or `.lmp`, or by a name
that starts with `data.`.

```python
import numpy as np
import mdapy as mp
from mdapy.io import read, write

water = mp.System(
    positions=[[1.0, 1.0, 1.0], [1.96, 1.0, 1.0], [0.76, 1.93, 1.0]],
    box=mp.Box(10.0),
    elements=["O", "H", "H"],
    topology=mp.Topology(bonds=[[0, 1], [0, 2]], angles=[[1, 0, 2]]),
).with_columns(charge=[-0.8476, 0.4238, 0.4238], molecule=[1, 1, 1])
write("water.data", water)
same = read("water.data")
same.table["element"].to_list()  # ['O', 'H', 'H'], from the Masses comments
```

The file `water.data` then contains

```text
LAMMPS data file via MDAPY 2.4.0, timestep = 0, units = metal

3 atoms
2 atom types
2 bonds
1 bond types
1 angles
1 angle types

0.0 10.0 xlo xhi
0.0 10.0 ylo yhi
0.0 10.0 zlo zhi

Masses

1 15.999 # O
2 1.008 # H

Atoms # full

1 1 1 -0.8476 1 1 1
2 1 2 0.4238 1.96 1 1
3 1 2 0.4238 0.76 1.93 1

Bonds

1 1 1 2
2 1 1 3

Angles

1 1 2 1 3
```

## Options

| Name | Type | Default | Meaning |
|---|---|---|---|
| `atom_style` | str | from the file | Reading: the atom style of the Atoms section, when the file does not name it. Writing: the atom style to write |
| `units` | str | from the file, else `"metal"` | `"metal"` or `"real"`. Reading: the units of the file, whatever its first line says (`write_data` writes `units = ...` there). Writing: the units to write. By default they are those in which the file was read, `info["lammps"]["units"]` |
| `elements` | list of str | | Reading: the element of each atom type, in the order of the types; it must name all of them. Writing: the order in which the elements become atom types, for a system without a `type` column |
| `triclinic` | str | `"auto"` | Writing only: how to write the box, see [Box](#box) |

## Atoms

The atom style determines the columns of the Atoms section. They become the columns of the
same name, and `x y z` become `positions`:

| Atom style | Atoms line |
|---|---|
| `atomic` | `id type x y z` |
| `charge` | `id type charge x y z` |
| `bond`, `angle`, `molecular` | `id molecule type x y z` |
| `full` | `id molecule type charge x y z` |

If every line has three more integers at its end, these are the image flags, and they become
the column `image`. A line may name the atom type by its number or by a label of the section
`Atom Type Labels`. The column `type` contains the number, and `type_label` the label when the
file has labels.

**Reading the style.** The comment after the keyword of the section names the atom style, as
in `Atoms # full`. Without this comment, MDAPY counts the values of a line. With 5 values, or 8
with image flags, the style is `atomic`, and with 7 or 10 it is `full`. Lines of 6 or 9 values
fit both `charge` and `molecular`. MDAPY then takes `molecular` if the header declares bonds,
angles, dihedrals or impropers, and otherwise you must give `atom_style=`.

**Writing the style.** MDAPY writes the style `atom_style=`, or the style of the file from
which the system was read, `info["lammps"]["atom_style"]`. For any other system it takes the
simplest style that is sufficient:

| The system has | Style |
|---|---|
| a topology or a `molecule` column, and a `charge` column | `full` |
| a topology or a `molecule` column | `molecular` |
| a `charge` column | `charge` |
| none of these | `atomic` |

Without a `molecule` column, the molecule ID is 0, which means "not in a molecule" in LAMMPS.
The atom IDs are the `id` column, or 1 to N.

## Types, masses and elements

A data file has no column of elements, so MDAPY looks for them in other places. It uses the
first of these that names an element for every type that has atoms:

1. the option `elements=`;
2. the comment after each mass in the Masses section, as in `1 63.546 # Cu`;
3. the atom type labels, when they are element symbols in the right case;
4. the masses, when each matches exactly one element with a standard atomic weight within
   0.01 amu ([Elements](../elements.md#identifying-elements-from-masses)).

If none does, the system has no `element` column. The masses of the Masses section become the
column `mass`.

When MDAPY writes a file, the atom types are the `type` column. Without one, each element
becomes a type, in the order of `elements=` or, by default, in the order in which the elements
first appear. A system with neither types nor elements has the single type 1.

For the Masses section, MDAPY takes the mass of each type from the column `mass`, else from the
file that was read (`info["lammps"]["masses"]`), else from the standard atomic weight of the
element. A type whose atoms are all of one element gets the comment `# symbol`. A type without
atoms keeps the mass and the label that were read. If MDAPY knows no mass at all, the file has
no Masses section.

## Box

A data file does not say which directions are periodic, so the box is periodic in all of them.

- The bounds `xlo xhi`, `ylo yhi`, `zlo zhi` and the tilt factors `xy xz yz` become a box with
  the rows (xhi − xlo, 0, 0), (xy, yhi − ylo, 0) and (xz, yz, zhi − zlo) and the origin (xlo,
  ylo, zlo). Bounds that are missing are −0.5 and 0.5, as in LAMMPS.
- A general triclinic box, `avec`, `bvec`, `cvec` and `abc origin`, keeps its edge vectors and
  its origin.

The option `triclinic` determines how MDAPY writes a box:

| `triclinic` | Box written |
|---|---|
| `"auto"` | Bounds and tilt factors when **a** lies along x and **b** in the xy plane; otherwise the general form. Positions are never rotated. |
| `"general"` | Always the general form, `avec bvec cvec abc origin`. |
| `"restricted"` | Always bounds and tilt factors; the box, positions and velocities are rotated as by [`Box.to_lammps`](../../structures/box.md). |

LAMMPS needs right-handed edge vectors. For a left-handed box MDAPY therefore swaps **b** and
**c**, together with the second and the third image flag. The lattice and the positions stay
the same.

## Topology, labels and coefficients

The sections Bonds, Angles, Dihedrals and Impropers become the
[topology](../../structures/topology.md) of the system, which refers to atoms by row instead of
by ID. The type labels of these terms become the column `type_label` of their tables. MDAPY
does not keep the IDs of the terms and numbers them from 1 when it writes them.

`info["lammps"]` keeps the other sections and the values of the header, and MDAPY writes them
back unchanged:

| Key | Content |
|---|---|
| `atom_style`, `units` | as read |
| `atom_types`, `bond_types`, ... | the type counts of the header |
| `masses` | mass of every atom type |
| `type_labels` | labels of every type, by kind: `atom`, `bond`, ... |
| `coeffs` | each coefficient section (`Pair Coeffs`, `PairIJ Coeffs`, `Bond Coeffs`, the class2 sections, ...), as its style comment and its lines |
| `extra` | the `extra ... per atom` header values |

The time step in the first line becomes `info["timestep"]`.

## Units

| `units` | Velocities in the file | Everything else |
|---|---|---|
| `metal` | Å/ps | as in MDAPY |
| `real` | Å/fs, converted to and from Å/ps | as in MDAPY (g/mol equals amu; coefficients are not converted) |

To convert the velocities, MDAPY only moves the decimal point, so there is no rounding.

## Errors

- When the file has another atom style, such as `sphere` or `ellipsoid`, or a section of
  finite-size particles (Ellipsoids, Lines, Triangles, Bodies), `read` raises
  [`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat).
- When the first line names other units than metal or real, `read` raises `UnsupportedFormat`.
  With `units="metal"` it reads such a file and leaves the numbers as they are.
- When a file gives both bounds and edge vectors, or a line cannot be read, `read` raises
  [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError).
- When the atoms of one type have different masses, or MDAPY knows the masses of some types but
  not of all, `write` raises
  [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter).
- When the system still has coefficients from the file that was read, you cannot write it in
  the other units, because MDAPY does not convert coefficients. `write` raises
  `InvalidParameter`.

## See also

- LAMMPS documentation of `read_data` and `write_data`:
  <https://docs.lammps.org/read_data.html>,
  <https://docs.lammps.org/write_data.html>
