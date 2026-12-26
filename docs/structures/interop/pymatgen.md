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
| `movable` | site property `selective_dynamics`, which counts along the lattice vectors, as in [POSCAR files](../../reference/formats/poscar.md#reading) |
| other numeric columns | site properties of the same name |
| `info` | properties |

**Origin.** A lattice of pymatgen has no origin. `to_pymatgen` therefore shifts the atoms
so that the origin of the box moves to zero, and `from_pymatgen` returns a box with its
origin at zero.

**Molecules.** A `Molecule` gets a box that encloses it and is not periodic.

**Magnetic moments.** `from_pymatgen` gives the column `magmoms`, (N, 3) in Bohr magnetons,
which the [magnetic models](../../simulation/potentials/mirap.md) of MDAPY read. It takes the
site property `magmom`, or without it the spins of the species, where a species without a spin
gets 0. A moment that is a single number is along z.

**Isotopes.** Deuterium and tritium become the element H, and a column `mass` keeps their
masses.

Columns of strings and the topology are not converted. If some sites have no value of a site
property, `from_pymatgen` leaves the property out and warns.

For the [magnetic models](../../simulation/potentials/mirap.md) of MDAPY `from_pymatgen` gives a
column `magmoms`, (N, 3) in Bohr magnetons, from the site property `magmom`, or without it from the
spins of the species, with 0 for a species without one; numbers are along z. With deuterium or
tritium, whose element is H, a column `mass` keeps the masses. A site property that some site has
no value of is left out with a warning.

## Errors

`to_pymatgen` raises
[`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty) if the
system has no `element` column. `from_pymatgen` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) if
the structure is disordered, which means that a site is shared by several elements or is
only partly occupied.

## See also

- pymatgen [Structure](https://pymatgen.org/pymatgen.core.html#pymatgen.core.structure.Structure).
