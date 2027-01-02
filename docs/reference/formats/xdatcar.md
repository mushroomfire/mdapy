# VASP XDATCAR

MDAPY reads the XDATCAR files of VASP, which hold the positions of each step of a relaxation or of
molecular dynamics, but does not write them. Each configuration is a frame. `read` recognizes the
format `xdatcar` by a file name that starts with `XDATCAR`, or by the extension `.xdatcar`.

```python
from mdapy.io import read_trajectory

text = """\
unknown system
   1.0
     3.6 0.0 0.0
     0.0 3.6 0.0
     0.0 0.0 3.6
   Cu
     2
Direct configuration=     1
  0.00 0.00 0.00
  0.50 0.50 0.50
Direct configuration=     2
  0.01 0.00 0.00
  0.50 0.50 0.50
"""
with open("XDATCAR", "w") as f:
    f.write(text)

frames = read_trajectory("XDATCAR")
frames[1]["positions"]  # Å
```

The header is that of a [POSCAR](poscar.md): a comment, the scaling factor, the lattice vectors, the
elements and their numbers. VASP writes it once when the cell stays the same and before every
configuration when it changes, and MDAPY reads both. The positions are fractional and come back in
Å, in a box periodic in all directions. `info["comment"]` is the first line of the header.

| Name | Type | Default | Meaning |
|---|---|---|---|
| `elements` | list of str | | The elements in the order of the counts, for the files of VASP 4, which have no line of symbols. |

A file of a running or killed job may end inside a configuration. MDAPY leaves that configuration
out and warns you, also when the last line has no line break, because its last number may be cut.

## Errors

`read` raises [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError), with the line,
when the header or a line of `Direct configuration=` does not follow this layout, when a coordinate
line does not hold three numbers, or when the file has no element symbols and you pass no
`elements`.

## See also

- [VASP vasprun.xml](vasprun.md), which also holds forces and energies
- [Trajectories](../../structures/trajectory.md)
