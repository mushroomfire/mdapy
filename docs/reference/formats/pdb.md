# PDB

MDAPY reads the files of the Protein Data Bank, but does not write them. It takes from them the
atoms of each model with their names and residues, the cell, and the bonds of the `CONECT` records.
`read` recognizes the format `pdb` by the extension `.pdb` or `.ent`.

```python
from mdapy.io import read
from mdapy.visualization import render

text = """\
HETATM    1  C1  ETH A   1       1.168  -0.400   0.000  1.00  0.00           C
HETATM    2  C2  ETH A   1       0.000   0.559   0.000  1.00  0.00           C
HETATM    3  O1  ETH A   1      -1.190  -0.228   0.000  1.00  0.00           O
HETATM    4  H1  ETH A   1      -1.947   0.382   0.000  1.00  0.00           H
HETATM    5  H2  ETH A   1       0.043   1.208   0.887  1.00  0.00           H
HETATM    6  H3  ETH A   1       0.043   1.208  -0.887  1.00  0.00           H
HETATM    7  H4  ETH A   1       2.116   0.145   0.000  1.00  0.00           H
HETATM    8  H5  ETH A   1       1.129  -1.037   0.886  1.00  0.00           H
HETATM    9  H6  ETH A   1       1.129  -1.037  -0.886  1.00  0.00           H
CONECT    1    2    7    8    9
CONECT    2    1    3    5    6
CONECT    3    2    4
END
"""
with open("ethanol.pdb", "w") as f:
    f.write(text)

ethanol = read("ethanol.pdb")
ethanol["atom_name"]  # C1, C2, O1, H1, ...
ethanol.topology.bonds  # the eight bonds of CONECT
render(
    ethanol,
    "images/ethanol.png",
    representation="ball_and_stick",
    box=False,  # the box about a molecule
    view=(0.3, 0.5, -1.0),
    style="shiny",  # shades the white hydrogens
    samples=8,
    width=500,
    height=400,
    legend=True,
)
```

![Ethanol](images/ethanol.png)

*Ethanol, read from the PDB text above, with carbon in gray, oxygen in red and hydrogen in
white.*

## Reading

| Record | Columns | In MDAPY |
|---|---|---|
| `CRYST1` | a, b, c in 7–33, α, β, γ in 34–54 | `box.matrix`: a along x, b in the xy plane; periodic in all directions |
| `ATOM`, `HETATM` | serial 7–11 | `id`; the number of the atom where the serial is not a number; 1 to N for all atoms if serials repeat |
| | atom name 13–16 | `atom_name` |
| | residue name 18–20, residue number 23–26 | `residue`, `residue_number`, 0 where it is not a number |
| | x, y, z 31–54 | `positions` |
| | element 77–78 | `element`; without one, the element of the atom name: its second column when the first is blank or a digit (` CA ` is carbon, `1HB ` hydrogen), hydrogen for a name of four characters that starts with H (`HG11`), else its first two letters if they are an element (`CL1 ` is chlorine), else its first. `D` and `T` are hydrogen, and the system then has a column `mass` with the masses of the isotopes |
| `MODEL`, `ENDMDL` | | one frame per model; a file without `MODEL` is one frame |
| `CONECT` | serials 7–31 | bonds of the `Topology`, each pair once, by `id` |
| `END` | | the end of the frame |

**The cell.** The `CRYST1` record before the first atom or model applies to every model, unless a
model has its own. Some programs write a cell of 1 Å × 1 Å × 1 Å for molecules. With such a
record, or without any, the box encloses the atoms and is not periodic.

**The bonds** come only from `CONECT`. To bond all atoms that are close enough, as OVITO also
does, use [`covalent_bonds`](../../analysis/visualization/rendering.md#molecules).

**Alternate locations.** Column 17 marks an atom that the file gives at several locations. MDAPY
keeps the first of them in the file. If two residues share one place, it keeps the first residue. A
warning names the atoms that are left out, and their bonds are left out too.

**Repeated serials.** The five columns of the serial cannot hold numbers above 99,999, so serials
repeat in larger files. MDAPY then numbers the atoms from 1 and warns you. It leaves out a `CONECT`
bond to a serial that several atoms have, with a warning, because the file does not say which atom
is meant.

MDAPY ignores all other records, and the chains, occupancies and temperature factors of the atoms.

## Errors

When a file cannot be read, `read` raises
[`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)
and names the line. This happens in these situations:

- the file has no `ATOM` or `HETATM` record;
- a parameter of the cell or a coordinate is not a number, or an atom record ends before its
  coordinates;
- MDAPY cannot determine the element of an atom;
- a `CONECT` record contains a word that is not a serial, or names an atom that the model does not
  have.

## See also

- [Reading and writing files](../../structures/io.md)
- The [PDB format](https://www.wwpdb.org/documentation/file-format) of the
  wwPDB.
