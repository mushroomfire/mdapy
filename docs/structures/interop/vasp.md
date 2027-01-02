# MDAPY and VASP

MDAPY prepares VASP calculations and reads their results. It writes the POSCAR, reads the
CONTCAR and the OUTCAR, runs VASP as a calculator, and turns the results into training
sets for machine-learned potentials.

```python
import numpy as np
from mdapy.build import add_vacuum, build_crystal
from mdapy.io import read, write

slab = add_vacuum(build_crystal("fcc", 3.52, elements="Ni", repeat=(2, 2, 4)), 10.0)
bottom = slab["positions"][:, 2] < 2.0
movable = np.repeat(~bottom[:, None], 3, axis=1)  # the bottom layers fixed
write("POSCAR", slab.with_columns(movable=movable))  # selective dynamics
read("POSCAR").table["movable"]  # back as written
```

After the run, read the relaxed structure and the ionic steps:

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

relaxed = read("CONTCAR")
steps = read_trajectory("OUTCAR")  # every ionic step, with energies, forces, virials
```

## What goes between them

| VASP | MDAPY | Page |
|---|---|---|
| POSCAR, CONTCAR: selective dynamics, velocities | `mdapy.io.read`, `mdapy.io.write`; the columns `movable` and `velocities` | [VASP POSCAR](../../reference/formats/poscar.md) |
| OUTCAR: ionic steps, free energies TOTEN, forces, virials, convergence | `mdapy.io.read`, `mdapy.io.read_trajectory` | [VASP OUTCAR](../../reference/formats/outcar.md), [Training sets from VASP](../../mlip/vasp.md) |
| vasprun.xml: the same for each ionic step | `mdapy.io.read`, `mdapy.io.read_trajectory` | [VASP vasprun.xml](../../reference/formats/vasprun.md) |
| XDATCAR: the positions of relaxations and molecular dynamics | `mdapy.io.read_trajectory` | [VASP XDATCAR](../../reference/formats/xdatcar.md) |
| CHGCAR, CHG, AECCAR, PARCHG, LOCPOT, ELFCAR: densities, magnetizations, potentials | `mdapy.properties.electronic.read_volumetric` | [Cube and VASP files](../../dft/fields.md#cube-and-vasp-files) |
| single points run by a command, as in a job script | the calculator `VASP` | [VASP calculator](../../simulation/potentials/vasp.md) |

## See also

- [VASP wiki](https://www.vasp.at/wiki/).
