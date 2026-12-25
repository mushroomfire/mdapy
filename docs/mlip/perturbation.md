# Perturbed structures

A training set usually starts from structures close to the ones you care about. `perturb`
makes copies of a crystal or any other structure, displaces the atoms of each copy at random
and strains its box. You can then compute the energies and forces of the copies, normally
with [DFT](../dft/dft.md).

```python
from mdapy.build import build_crystal
from mdapy.io import write
from mdapy.mlip import perturb

crystal = build_crystal("bcc", 3.165, elements="W", repeat=(3, 3, 3))
copies = perturb(crystal, 20, displacement=0.1, strain=0.03, seed=1)
write("perturbed.xyz", copies)

# displacements of exactly 0.05 Å, without strain
small = perturb(crystal, 5, displacement=0.05, strain=0.0, style="const", seed=2)
```

`style` decides how long the displacements are. This script compares the three styles,
without strain:

```python
import numpy as np
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    for style in ("normal", "uniform", "const"):
        frames = perturb(crystal, 20, displacement=0.1, strain=0.0, style=style, seed=3)
        moved = np.concatenate([f["positions"] - crystal["positions"] for f in frames])
        length = np.linalg.norm(moved, axis=1)
        ax.hist(length, bins=50, range=(0, 0.3), histtype="step", label=style)
    ax.set_xlabel("Displacement (Å)")
    ax.set_ylabel("Atoms")
    ax.legend()
    plot.save(fig, "images/perturbation", formats=("png",))
```

![Displacements of the three styles](images/perturbation.png)

*Lengths of the displacements with `displacement=0.1`. The `normal` ones have a root mean
square of 0.1 Å, and about two in five are longer. The `uniform` ones fill a ball of radius
0.1 Å, and most end near its surface. The `const` ones are all exactly 0.1 Å long.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the structure to copy |
| `count` | int32 | | | number of copies |
| `displacement` | float64 | 0.05 | Å | the size of the displacement of each atom, see `style` |
| `strain` | float64 | 0.03 | | largest component of the strain of the box |
| `style` | str | `"normal"` | | `"normal"`: Gaussian displacements with `displacement` as the root mean square of their lengths. `"uniform"`: uniform in a ball of radius `displacement`. `"const"`: exactly `displacement` long, in a random direction |
| `seed` | int64 or `numpy.random.Generator` | `None` | | seed of the random numbers |

## Results

`perturb` returns a list of `count` systems. Each box is deformed by
$\mathbf{F} = \mathbf{I} + (\mathbf{e} + \mathbf{e}^\mathsf{T})/2$, where the components of
$\mathbf{e}$ are drawn uniformly between −`strain` and +`strain`. The atoms first move with
the box and are then displaced.

The copies keep every column and every value of `info`, except `forces`, `velocities`,
`energy`, `virial` and `stress`, which are no longer valid after the perturbation.

## Errors

`perturb` raises `InvalidParameter` when `count` is negative or not an integer,
`displacement` or `strain` is negative, or `style` is unknown.
