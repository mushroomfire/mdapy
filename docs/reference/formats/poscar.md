# VASP POSCAR

The format `poscar` reads and writes the POSCAR and CONTCAR files of VASP,
one structure per file. Files named `POSCAR*` or `CONTCAR*`, or with
extension `.vasp` or `.poscar`, are recognized.

```python
import mdapy as mp
from mdapy.io import read, write

si = mp.System(
    positions=[[0.0, 0.0, 0.0], [1.3575, 1.3575, 1.3575]],
    box=mp.Box([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]),
    elements=["Si", "Si"],
).with_columns(movable=[[False, False, False], [True, True, True]])
write("POSCAR", si)
same = read("POSCAR")
```

writes

```text
written by MDAPY
1.0
0.0 2.715 2.715
2.715 0.0 2.715
2.715 2.715 0.0
Si
2
Selective dynamics
Direct
0 0 0 F F F
0.24999999999999997 0.25 0.25 T T T
```

## Options

| Name | Type | Default | Meaning |
|---|---|---|---|
| `elements` | list of str | | Reading only: the elements of the species, for files without a line of element symbols (VASP 4). |
| `direct` | bool | `True` | Writing only: write fractional (Direct) coordinates; `False` writes Cartesian coordinates. |

## Reading

| Line | Meaning | In MDAPY |
|---|---|---|
| 1 | comment | `info["comment"]` |
| 2 | scaling factor: one number, a negative number giving the cell volume in Å<sup>3</sup>, or three numbers scaling x, y and z | applied to the box and Cartesian coordinates |
| 3–5 | lattice vectors | `box.matrix`; the box is periodic in all directions |
| 6 | element symbols; POTCAR labels such as `Na_pv` or `Na_pv/6a2f546d` name the element before `_` | `element` |
| 7 | number of atoms of each element | |
| 8 | optional `Selective dynamics` (first letter S) | |
| next | `Direct`, or `Cartesian` (first letter C or K) | |
| N lines | coordinates, and with selective dynamics three flags `T` (may move) or `F` | `positions`, `movable` |

Words after the coordinates and flags, such as site labels, and text after
`!` are ignored. A VASP 4 file, which has no line of element symbols, needs
`elements=`.

The flags of selective dynamics are of the directions of the lattice vectors,
also with Cartesian coordinates, while `movable` is of x, y and z. MDAPY
converts them: an atom free along **c** only, with **c** along z, is free along
z. Where the free lattice vectors of an atom do not span the same line or plane
as some of x, y and z, its flags are kept as they are, with a warning that names
such atoms; atoms free or held as a whole are never concerned.

A CONTCAR may continue with velocities: a line that VASP leaves blank and ASE
writes as `Cartesian`, followed by one line per atom in Å/fs, which become
`velocities` in Å/ps. As in VASP, the line stands for Cartesian velocities if it
is blank or starts with C or K, and for `Direct` ones otherwise. Direct
velocities are in lattice vectors per time step, and the time step (`POTIM`) is
not in the file: they are left out, with a warning. VASP itself never writes
them. The lattice velocities and vectors
of a variable-cell run (a line starting with L) and the predictor-corrector
block of molecular dynamics are skipped.

## Writing

VASP needs the atoms of each element together. Atoms are grouped by element
in the order of first appearance, keeping their order within an element, so
a system whose elements are already grouped keeps its order. A POSCAR has no
box origin: coordinates are written relative to the origin of the box, and
the box read back has its origin at zero. VASP stops at left-handed lattice
vectors, so for such a box **b** and **c** are swapped, as in LAMMPS files; the
lattice and the positions are unchanged. Fractional coordinates are
computed from the Cartesian positions, so they can differ from round numbers
in the last digit, as in the example above. The comment line is
`info["comment"]` or "written by MDAPY". The scaling factor is 1. With a
`movable` column (three booleans per atom) the file has selective dynamics,
with the flags along the lattice vectors as in reading,
and with `velocities` a velocity block in Å/fs after a blank line, as VASP
writes it.

## See also

- POSCAR in the VASP wiki: <https://www.vasp.at/wiki/index.php/POSCAR>
- CONTCAR in the VASP wiki: <https://www.vasp.at/wiki/index.php/CONTCAR>
