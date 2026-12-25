<!-- needs: pymatgen.core -->
# pymatgen

`to_pymatgen` turns a `System` into a pymatgen `Structure`, and `from_pymatgen` turns a
`Structure` or a `Molecule` into a `System`. Both are in `mdapy.interop`. They give you
access to the symmetry analysis, the structure matching and the materials databases of
pymatgen.

```python
from pymatgen.core import Lattice, Structure
from mdapy.interop import from_pymatgen, to_pymatgen

nacl = Structure.from_spacegroup(
    "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
)
system = from_pymatgen(nacl)  # 8 atoms
structure = to_pymatgen(system)
structure.get_space_group_info()  # ('Fm-3m', 225)
```

Both functions need pymatgen, which `pip install pymatgen` installs. The smaller package
`pymatgen-core` is enough for the structures alone.

## Parameters

| Function | Argument | Returns |
|---|---|---|
| `to_pymatgen(system)` | a `System` with an `element` column | a new `Structure` |
| `from_pymatgen(structure)` | a `Structure` or a `Molecule` | a new `System` |

The result is a new object, and changing it does not change the original.

## Results

| System | pymatgen |
|---|---|
| `box.matrix`, `box.pbc` | lattice and its periodicity |
| `positions` | Cartesian coordinates, from the origin of the box |
| `element` | species; `from_pymatgen` keeps the element and drops the oxidation state |
| `velocities` (Å/ps) | site property `velocities` (Å/fs, as in POSCAR files) |
| `movable` | site property `selective_dynamics` |
| other numeric columns | site properties of the same name |
| `info` | properties |

**Origin.** A lattice of pymatgen has no origin. `to_pymatgen` therefore shifts the atoms
so that the origin of the box moves to zero, and `from_pymatgen` returns a box with its
origin at zero.

**Molecules.** A `Molecule` gets a box that encloses it and is not periodic.

Columns of strings and the topology are not converted.

## Errors

`to_pymatgen` raises
[`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty) if the
system has no `element` column. `from_pymatgen` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) if
the structure is disordered, which means that a site is shared by several elements or is
only partly occupied.

## See also

- pymatgen [Structure](https://pymatgen.org/pymatgen.core.html#pymatgen.core.structure.Structure).
