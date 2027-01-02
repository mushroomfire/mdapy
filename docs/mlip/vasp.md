# Training sets from VASP

If you have finished VASP calculations, you can turn their ionic steps into a training set
for MIRAP, NEP and other machine-learned potentials. MDAPY reads the energies, forces and
virials from the OUTCAR files and writes them as one extended XYZ file:

<!-- skip-test -->
```python
from pathlib import Path
import numpy as np
from mdapy.io import read_trajectory, write

frames = [
    frame.with_info(converged=None)
    for outcar in sorted(Path("calculations").glob("*/OUTCAR"))
    for frame in read_trajectory(outcar)
    # the converged steps, without those of huge forces
    if frame.info["converged"] and np.abs(frame["forces"]).max() <= 30.0
]
write("train.xyz", frames)  # energy, virial and forces of each frame
```

The script leaves out the steps whose electronic iteration did not converge, and those with
a force component above 30 eV/Å.

## Reading

MDAPY reads each OUTCAR as a [trajectory](../structures/trajectory.md) with one frame for
each ionic step. The calculation may be a single point, a relaxation or molecular dynamics.
Each frame contains:

| Where | Name | Meaning |
|---|---|---|
| column | `forces` | (N, 3) in eV/Å, from `TOTAL-FORCE` |
| `info` | `energy` | in eV, the free energy `TOTEN` |
| `info` | `virial` | (3, 3) in eV, from `FORCE on cell =-STRESS`, if VASP computed the stress tensor (ISIF ≥ 2) |
| `info` | `converged` | whether the electronic iteration reached EDIFF |

The format [`outcar`](../reference/formats/outcar.md) describes the details. If you have the
vasprun.xml files instead, read them in the same way: they give the same names and units (see
[VASP vasprun.xml](../reference/formats/vasprun.md)).

## Writing

An [extended XYZ](../reference/formats/extxyz.md) file contains the `energy` and the
`virial` of each frame in its comment line, and the `forces` as a column. mirap, GPUMD and
torchnep read it in this form. The script sets `converged` to `None`, so that the file does
not contain it.

Before you train on the file, [check the frames](checks.md).
