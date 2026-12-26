# MDAPY and LAMMPS

MDAPY and LAMMPS work together in two ways. MDAPY reads and writes the data and dump files
of LAMMPS, and it can compute energies and forces with any interaction of LAMMPS through
the Python module of LAMMPS.

```python
from mdapy.build import build_crystal
from mdapy.io import read, write

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
write("copper.data", crystal)  # atom_style atomic, Cu as type 1
read("copper.data").table["element"]  # Cu, from the comment after its mass
```

A LAMMPS input can start from this file:

```text
units           metal
read_data       copper.data
pair_style      eam/alloy
pair_coeff      * * Cu.eam.alloy Cu
dump            1 all custom 100 dump.lammpstrj id type x y z vx vy vz
```

MDAPY then reads the dump as a trajectory:

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

with read_trajectory("dump.lammpstrj", elements=["Cu"]) as frames:
    last = frames[-1]  # velocities in Å/ps
```

## What goes between them

| LAMMPS | MDAPY | Page |
|---|---|---|
| data files (`read_data`, `write_data`) | `mdapy.io.read`, `mdapy.io.write`: atom styles, velocities, topology, type labels, coefficients | [LAMMPS data](../../reference/formats/lammps-data.md) |
| text dumps (`dump atom`, `dump custom`) | `mdapy.io.read_trajectory`, `mdapy.io.write` | [LAMMPS dump](../../reference/formats/lammps-dump.md) |
| the box: bounds, tilt factors, general triclinic boxes | `Box.from_lammps`, `Box.to_lammps` | [Simulation box](../box.md) |
| any `pair_style` | the calculator `LAMMPS` | [LAMMPS calculator](../../simulation/potentials/lammps.md) |
| potentials in the eam/alloy format | `EAM` reads and writes them | [EAM](../../simulation/potentials/eam.md) |
| `replicate` | `mdapy.transform.replicate` | [Periodic copies and images](../build/transform.md) |

MDAPY uses the metal units of LAMMPS. Data and dump files in real units are converted when
they are read and written. If a file does not say that it is in real units, pass
`units="real"`.

## See also

- [LAMMPS documentation](https://docs.lammps.org/).
