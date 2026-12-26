# MDAPY and GPUMD

MDAPY writes the `model.xyz` that a GPUMD simulation starts from and reads the extended
XYZ files that GPUMD writes. It also computes with the NEP potentials trained in GPUMD and
builds the training sets for them.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.io import write

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
rng = np.random.default_rng(0)
upper = crystal["positions"][:, 2] > crystal.box.matrix[2, 2] / 2
crystal = crystal.with_columns(
    velocities=rng.normal(0.0, 2.0, (len(crystal), 3)),  # Å/ps
    group=upper.astype(np.int64),  # one grouping method: lower 0, upper 1
)
write("model.xyz", crystal)
# Properties=species:S:1:pos:R:3:vel:R:3:group:I:1, velocities in Å/fs
```

After the run, read the trajectory and compute with the same potential:

<!-- skip-test -->
```python
from mdapy.calculators import NEP
from mdapy.io import read_trajectory

with read_trajectory("dump.xyz") as frames:  # from dump_exyz
    last = frames[-1]
potential = NEP("nep.txt")
potential.compute(last, ("energy", "forces", "virial"))
```

## What goes between them

| GPUMD | MDAPY | Page |
|---|---|---|
| `model.xyz`: `species`, `pos`, `mass`, `charge`, `vel` (Å/fs), `group` | `mdapy.io.write` of extended XYZ: `element`, `positions`, `mass`, `charge`, `velocities` (Å/ps), `group` | [Extended XYZ](../../reference/formats/extxyz.md) |
| `dump_exyz`, `train.xyz`, `test.xyz` | `mdapy.io.read_trajectory` | [Extended XYZ](../../reference/formats/extxyz.md) |
| NEP potentials, `nep.txt` | the calculator `NEP` | [NEP](../../simulation/potentials/nep.md) |
| training sets | OUTCARs to extended XYZ, choosing frames, perturbed structures | [Training sets from VASP](../../mlip/vasp.md) |

- **What GPUMD requires.** GPUMD needs at least two atoms and a `Lattice`. MDAPY always
  writes the `Lattice`.
- **Groups.** A column `group` with one integer per atom is one grouping method. For k
  grouping methods, give k integers per atom, which are written as `group:I:k`.
- **Origin.** GPUMD has no origin of the box. It ignores the `Origin` that MDAPY writes if
  the origin of the box is not zero.

## See also

- [GPUMD documentation](https://gpumd.org/).
