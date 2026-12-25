# VASP POSCAR

MDAPY reads and writes the POSCAR and CONTCAR files of VASP, which contain one structure each.
`read` and `write` recognize the format `poscar` by a file name that starts with `POSCAR` or
`CONTCAR`, or by the extension `.vasp` or `.poscar`.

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
| `elements` | list of str | | Reading only: the elements in the order of the file, for a file without a line of element symbols (VASP 4) |
| `direct` | bool | `True` | Writing only: `True` writes fractional coordinates (Direct), `False` Cartesian ones |

## Reading

| Line | Meaning | In MDAPY |
|---|---|---|
| 1 | comment | `info["comment"]` |
| 2 | the scaling factor: one number, a negative number whose absolute value is the volume of the cell in Å<sup>3</sup>, or three numbers that scale x, y and z | applied to the box and to Cartesian coordinates |
| 3–5 | lattice vectors | `box.matrix`; the box is periodic in all directions |
| 6 | the element symbols. In the label of a POTCAR, such as `Na_pv` or `Na_pv/6a2f546d`, the part before `_` or `/` is the element | `element` |
| 7 | number of atoms of each element | |
| 8 | optional `Selective dynamics` (first letter S) | |
| next | `Direct`, or `Cartesian` (first letter C or K) | |
| N lines | coordinates, and with selective dynamics three flags `T` (may move) or `F` | `positions`, `movable` |

MDAPY ignores words after the coordinates and flags, such as site labels, and any text after
`!`. A file of VASP 4 has no line of element symbols, so you must give `elements=`.

**Selective dynamics.** VASP takes the three flags of an atom along the lattice vectors, also when
the coordinates are Cartesian, whereas `movable` is along x, y and z. MDAPY converts them. For
example, an atom that is free only along **c** becomes free along z if **c** is along z. This is
not possible when the free lattice vectors of an atom do not span the same line or plane as some of
x, y and z. MDAPY then keeps the flags of the atom as they are, and a warning names such atoms.
Atoms with three equal flags need no conversion.

**Velocities.** A CONTCAR may also contain velocities. The line after the coordinates says in which
coordinates they are. As in VASP, they are Cartesian if the line is blank or starts with C or K,
and Direct otherwise. VASP leaves the line blank, and ASE writes `Cartesian`. One line per atom
follows, in Å/fs, and MDAPY converts the values to `velocities` in Å/ps. Direct velocities are in
lattice vectors per time step. The file does not contain the time step (`POTIM`), so MDAPY leaves
them out and warns you. VASP itself never writes them. MDAPY also skips the lattice velocities and
vectors of a run with a variable cell, which begin with a line that starts with L, and the
predictor-corrector block of molecular dynamics.

## Writing

**Order of the atoms.** VASP needs the atoms of one element together. MDAPY therefore groups the
atoms by element, in the order in which the elements first appear, and keeps the order within an
element. The atoms of a system that is already grouped keep their order.

**Coordinates.** A POSCAR cannot store the origin of a box, so MDAPY writes the coordinates
relative to it, and the box that you read back has its origin at zero. MDAPY computes fractional
coordinates from the Cartesian positions. They can therefore differ from a round number in the
last digit, as in the example above.

**Left-handed boxes.** VASP stops when the lattice vectors are left-handed. For such a box, MDAPY
swaps **b** and **c** in the file. The lattice and the positions of the atoms stay the same.

**Other lines.** The comment is `info["comment"]`, or "written by MDAPY" without one, and the
scaling factor is 1. If the system has the column `movable`, three booleans per atom, the file has
selective dynamics, with the flags converted to the lattice vectors as in reading. If it has
`velocities`, they follow in Å/fs after a blank line, as VASP writes them.

The system needs an `element` column and at least one atom, and the comment must be a single
line. Otherwise `write` raises an error.

## See also

- POSCAR in the VASP wiki: <https://www.vasp.at/wiki/index.php/POSCAR>
- CONTCAR in the VASP wiki: <https://www.vasp.at/wiki/index.php/CONTCAR>
