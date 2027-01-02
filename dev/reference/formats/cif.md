# CIF

MDAPY reads and writes Crystallographic Information Files, magnetic ones too. A CIF usually lists
only the atom sites of the asymmetric unit and the symmetry operations, and MDAPY applies the
operations to obtain all atoms of the cell. `read` and `write` recognize the format `cif` by the
extension `.cif` or `.mcif`.

```python
from mdapy.io import read
from mdapy.transform import replicate
from mdapy.visualization import render

# rutile, TiO2: two sites and the sixteen operations of P4_2/mnm
text = """data_rutile
_cell_length_a 4.5937(2)
_cell_length_b 4.5937(2)
_cell_length_c 2.9587(1)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 42/m n m'
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z' '-x, -y, z' '-y+1/2, x+1/2, z+1/2' 'y+1/2, -x+1/2, z+1/2'
'-x+1/2, y+1/2, -z+1/2' 'x+1/2, -y+1/2, -z+1/2' 'y, x, -z' '-y, -x, -z'
'-x, -y, -z' 'x, y, -z' 'y+1/2, -x+1/2, -z+1/2' '-y+1/2, x+1/2, -z+1/2'
'x+1/2, -y+1/2, z+1/2' '-x+1/2, y+1/2, z+1/2' '-y, -x, z' 'y, x, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ti1 Ti4+ 0 0 0
O1 O2- 0.30478 0.30478 0
"""
with open("rutile.cif", "w") as f:
    f.write(text)

rutile = read("rutile.cif")  # 2 Ti and 4 O
render(
    replicate(rutile, (3, 3, 4)),
    "images/rutile.png",
    representation="ball_and_stick",
    bonds=2.1,
    view=(-0.2, -1.0, -0.35),
    width=600,
    height=600,
    legend=True,
)
```

![Rutile](images/rutile.png)

*Rutile, read from the CIF above and repeated 3 × 3 × 4 times. Titanium (blue-gray) is in the
center of octahedra of oxygen (red).*

## Reading

| Item | In MDAPY |
|---|---|
| `data_name` | one frame per data block; `info["name"]` |
| `_cell_length_a`, `_b`, `_c`, `_cell_angle_alpha`, `_beta`, `_gamma` | `box.matrix`: a along x, b in the xy plane; periodic in all directions; angles 90° if absent |
| `_atom_site_fract_x`, `_y`, `_z`, or `_atom_site_Cartn_x`, `_y`, `_z` | `positions` of the sites |
| `_atom_site_type_symbol`, or else `_atom_site_label` | `element`: the letters before charges and numbers, such as `Fe` of `Fe2+` or `O` of `OW1`. `D` and, as a type symbol, `T` are hydrogen |
| `_space_group_symop_operation_xyz` or `_symmetry_equiv_pos_as_xyz` | the operations, such as `-x+1/2,y,z+1/2` |
| `_atom_site_label` | column `site_label` |
| `_atom_type_oxidation_number`, else the sign of a type symbol such as `Fe3+` | column `charge`, the formal charge |
| `_atom_site_occupancy`, when a site is partly occupied | column `occupancy` |
| `_atom_site_U_iso_or_equiv` or `_atom_site_B_iso_or_equiv` | column `u_iso`, Å² |
| `_atom_site_aniso_U_11` ... `U_23`, or the `B` values | column `u_aniso`, the Cartesian tensor in Å², 9 numbers per atom; `u_iso` is then a third of its trace where the file gives none |
| `_atom_site_disorder_group` | column `disorder_group`, text |
| `_atom_site_moment.crystalaxis_x`, `_y`, `_z`, or `.Cartn_x`, `_y`, `_z` | column `magmoms`, Cartesian, μB |

A column appears only when the file gives the item. Unknown values, written as `.` or `?`, are NaN
in `u_iso` and `u_aniso`. The displacement tensors and the moments of the images are turned with
the symmetry operation. Sites whose `_atom_site_calc_flag` is `dum` are dummies and are left out
with a warning.

**Atoms.** MDAPY applies every operation to each site and moves the image into the cell, to
fractional coordinates in [0, 1). The atoms are in the order of the sites, and those of one site in
the order of the operations.

**Space groups by symbol.** Some files name the space group but do not list its operations. MDAPY
then takes the operations from the database of [spglib](https://spglib.readthedocs.io), first by the
Hall symbol, else by the Hermann-Mauguin symbol. A short symbol of a monoclinic group, such as
`P 21/c`, means the setting with the unique axis b. Where a symbol has two origin choices, as
`F d -3 m` does, add `:1` or `:2` to it; MDAPY does not guess. For a rhombohedral group, such as
`R -3 c`, the cell tells hexagonal from rhombohedral axes, and `:H` or `:R` says it too. A space
group number alone does not say in which setting the coordinates are, so MDAPY refuses such a file.
A file that names no space group, or P1, is read as it is.

**Special positions.** Several operations bring a site on a special position to the same place.
MDAPY makes one atom of these images, at their mean. Images closer than 0.01 Å always count as one
atom. A file with few digits may place them further apart, such as the three images of 0.333, 0.667
about the threefold axis at 1/3, 2/3. MDAPY therefore also joins images up to 0.5 Å apart, if their
difference is no larger than the last digits of the coordinates allow. When atoms still lie closer
than 0.5 Å to each other, `read` warns you and names their sites. The coordinates may then have too
few digits, or the file may list the atoms of the whole cell in addition to the operations.

**Deuterium and tritium.** If a file contains `D` or `T`, the system also has a column `mass`, with
the masses of the isotopes for these atoms.

**Labels without type symbols.** If a file has no type symbols, a label in capitals such as `CA1`
may mean calcium or a carbon atom named A1. MDAPY reads it as the element of two letters, here
calcium, and warns you with a list of such labels.

**Occupancies and disorder.** If different atoms partly occupy the same site, the system contains
them on top of each other, and `read` warns you. Use the columns `occupancy` and `disorder_group`
to choose among them, for example with `system.filter("occupancy > 0.5")`.

**Syntax.** Numbers may carry a standard uncertainty, as in `4.5937(2)`. Upper and lower case make
no difference in the names of tags, and names of CIF 2 with a dot, such as `_cell.length_a`, are
the same as those with `_`. A value may be quoted with `'` or `"`, or fill several lines between
two that start with `;`. A `#` starts a comment. MDAPY ignores all items that the table does not
list. Each data block with atom sites is one frame, so blocks such as `data_global`, which hold only
facts about a paper, are passed over.

## Magnetic CIF { #magnetic }

A magnetic CIF lists its operations in `_space_group_symop_magn_operation.xyz`, each ending in `+1`
or `-1` for time reversal, and adds translations in `_space_group_symop_magn_centering.xyz`. MDAPY
applies them to the positions and to the moments, which are axial vectors. Components along
`crystalaxis` are along unit vectors of the lattice, and `Cartn` components are Cartesian. When the
images of one atom get different moments, MDAPY keeps their mean and warns you. Moments in
spherical coordinates are not read, and a magnetic space group given only by its symbol is not
enough: the file has to list the operations.

## Writing

`write` puts each system in a data block of its own, named after `info["name"]`. By default the
block is in space group P1 and lists all atoms. With `symmetry=True`, spglib finds the space group
and the block lists only the atoms that it does not make from each other, with the operations.

```python
from mdapy.io import write

write("rutile_p1.cif", rutile)  # all six atoms
write("rutile_symmetry.cif", rutile, symmetry=True)  # 1 Ti and 1 O
```

| Name | Type | Default | Meaning |
|---|---|---|---|
| `symmetry` | bool | `False` | Write the space group and the inequivalent atoms. |
| `tolerance` | float64 | `1e-5` | Distance in Å within which spglib counts atoms as images of each other. |

The columns `site_label`, `charge`, `occupancy`, `u_iso`, `u_aniso`, `disorder_group` and
`magmoms` are written if the system has them, and hydrogen with the mass of an isotope is written
as `D` or `T`. Repeated labels get `_2`, `_3` and so on, and atoms without labels are numbered by
element. Moments are written as components along the lattice vectors; a `magmoms` column of numbers
is written as moments along z. The charges become oxidation numbers.

A CIF describes a periodic crystal with the lengths and angles of its cell, so MDAPY turns the box
to put a along x and b in the xy plane, and the vectors and tensors turn with it. A left-handed
cell exchanges b and c. The origin of the box is not kept.

With `symmetry=True`, the box must be periodic, the cell must hold at most 2000 atoms, all moments
must be zero, and `u_aniso` has to follow the symmetry. The symbol of the space group is written
only when the cell is in its standard setting; the operations and the number are always written.

## Errors

When a file cannot be read, `read` raises
[`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)
and names the line. This happens in these situations:

- **Syntax:** a quote or a text field is not closed, the values of a loop do not fill its rows, a
  tag has no value, or a word is out of place.
- **Cell:** the file has no data block, a block has no cell lengths, the cell has no volume, or a
  number cannot be read.
- **Sites:** there are no atom sites or no elements, their numbers differ, or an element is
  unknown.
- **Symmetry:** the file names a space group other than P1 without its operations, and the symbol
  does not determine them, or an operation does not consist of three expressions in x, y and z
  (and `+1` or `-1` in a magnetic CIF).
- **Other loops:** the displacement parameters or moments name a site that does not exist, miss a
  component, or a file has moments and symmetry operations but no magnetic operations.

`write` raises [`MissingProperty`](../api/utilities.md#mdapy.errors.MissingProperty) without
element symbols, and [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter) for a
system without atoms, a column with missing values, a label with blanks or quotes, and for what
`symmetry=True` cannot write.

## See also

- [Reading and writing files](../../structures/io.md)
- The [CIF dictionaries](https://www.iucr.org/resources/cif) of the IUCr.
