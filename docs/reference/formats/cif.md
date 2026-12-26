# CIF

MDAPY reads Crystallographic Information Files, but does not write them. A CIF lists only the atom
sites of the asymmetric unit and the symmetry operations, and MDAPY applies the operations to
obtain all atoms of the cell. `read` recognizes the format `cif` by the extension `.cif`.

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

**Atoms.** MDAPY applies every operation to each site and moves the image into the cell, to
fractional coordinates in [0, 1). The atoms are in the order of the sites, and those of one site in
the order of the operations. A file without operations is read as it is, but only if it names no
space group, by symbol, number or Hall symbol, or names P1.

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

**Occupancies.** MDAPY does not keep the occupancies. If different atoms partly occupy the same
site, the system contains them on top of each other, and `read` warns you.

**Syntax.** Numbers may carry a standard uncertainty, as in `4.5937(2)`. Upper and lower case make
no difference in the names of tags, and names of CIF 2 with a dot, such as `_cell.length_a`, are
the same as those with `_`. A value may be quoted with `'` or `"`, or fill several lines between
two that start with `;`. A `#` starts a comment. MDAPY ignores all items that the table does not
list.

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
- **Symmetry:** the file names a space group other than P1 but not its operations, or an operation
  does not consist of three expressions in x, y and z.

## See also

- [Reading and writing files](../../structures/io.md)
- The [CIF dictionaries](https://www.iucr.org/resources/cif) of the IUCr.
