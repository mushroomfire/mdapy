# PDB

MDAPY reads and writes the files of the Protein Data Bank. It takes from them the atoms of each
model with their names and residues, the cell, and the bonds of the `CONECT` records. `read` and
`write` recognize the format `pdb` by the extension `.pdb` or `.ent`.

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
| `ATOM`, `HETATM` | serial 7–11 | `id`, also in [hybrid-36](#large-files); the number of the atom where the serial is not a number; 1 to N for all atoms if serials repeat |
| | atom name 13–16 | `atom_name` |
| | residue name 18–20, residue number 23–26 | `residue`, `residue_number`, 0 where it is not a number |
| | x, y, z 31–54 | `positions` |
| | element 77–78 | `element`; without one, the element of the atom name: its second column when the first is blank or a digit (` CA ` is carbon, `1HB ` hydrogen), hydrogen for a name of four characters that starts with H (`HG11`), else its first two letters if they are an element (`CL1 ` is chlorine), else its first. `D` and `T` are hydrogen, and the system then has a column `mass` with the masses of the isotopes |
| | chain 22, occupancy 55–60, temperature factor 61–66, charge 79–80 | `chain`, `occupancy`, `b_factor` (Å²), `charge`: each column only if some atom has a value other than blank, 1, 0 and none |
| `ANISOU` | U 29–70, in 10⁻⁴ Å² | `u_aniso`, the tensor in Å², 9 numbers per atom, NaN for atoms without the record |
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

**Repeated serials.** The five columns of the serial cannot hold numbers above 99,999, and some
programs start again from 0 in larger files. MDAPY then numbers the atoms from 1 and warns you. It
leaves out a `CONECT` bond to a serial that several atoms have, with a warning, because the file does
not say which atom is meant.

MDAPY ignores all other records and insertion codes. It does not read PDBx/mmCIF files.

## Writing

```python
from mdapy.io import write

write("ethanol_out.pdb", ethanol)
```

`write` follows version 3.3 of the format and takes no options. It writes:

- `CRYST1` with the space group P 1, when the box is periodic. PDB stores lengths and angles, so the
  atoms are turned to put a along x and b in the xy plane; a left-handed cell exchanges b and c. A
  box that is periodic in some directions only reads back periodic in all, and `write` warns you.
- One `MODEL` per system when you pass several. A cell that differs from the first one is written
  inside its model.
- `ATOM` for the standard residues of proteins and nucleic acids and `HETATM` for all others. Without
  the columns `atom_name`, `residue`, `residue_number` and `chain`, the atoms are named after their
  elements, in the residue `MOL`, numbered by `molecule` or 1. The serials are 1 to N.
- `occupancy`, `b_factor` (else from `u_iso`), whole charges up to 9, `ANISOU` from `u_aniso`, and
  `D` and `T` for hydrogen with the mass of an isotope.
- `CONECT` for the bonds of the topology. The records hold once for all models, so all systems need
  the same atoms and bonds.

Velocities, forces and other columns are not written.

## More than 99,999 atoms { #large-files }

For larger systems MDAPY writes serials in the hybrid-36 convention: after 99999 come `A0000` to
`ZZZZZ` in base 36, then `a0000` onwards. Serials stay unique, so `CONECT` records work, which is
not so when a program starts again from 0. ChimeraX, Phenix (cctbx) and the library gemmi document
this convention.

Residue numbers start again from 0 after 9999, because many programs, such as ASE, accept only
digits there. Two residues then share a number. To find the molecules of such a file, use its bonds.
`read` also understands residue numbers in hybrid-36, which other programs write.

## Errors

When a file cannot be read, `read` raises
[`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)
and names the line. This happens in these situations:

- the file has no `ATOM` or `HETATM` record;
- a parameter of the cell or a coordinate is not a number, or an atom record ends before its
  coordinates;
- an occupancy, a temperature factor or a value of `ANISOU` is not a number;
- MDAPY cannot determine the element of an atom;
- a `CONECT` record contains a word that is not a serial, or names an atom that the model does not
  have.

`write` raises [`MissingProperty`](../api/utilities.md#mdapy.errors.MissingProperty) without element
symbols, and [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter) for a system
without atoms, for a name or a number that does not fit its columns (coordinates lie between
-999.999 and 9999.999 Å) and for systems with different bonds.

## See also

- [Reading and writing files](../../structures/io.md)
- The [PDB format](https://www.wwpdb.org/documentation/file-format) of the
  wwPDB.
