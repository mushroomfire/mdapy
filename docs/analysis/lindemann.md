# Lindemann index

The Lindemann index tells whether a cluster or a nanoparticle has melted. It measures how
much the distances between atoms fluctuate over a trajectory, relative to their mean. In a
solid the atoms vibrate around their sites and the index is small. It rises sharply at
melting.

In MDAPY it is the class `LindemannIndex`. The example computes it for a cluster of 30
vibrating atoms:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import LindemannIndex

# a cluster of 30 atoms vibrating about its sites for 50 frames
rng = np.random.default_rng(0)
sites = rng.random((30, 3)) * 8 + 10
box = mp.Box(30.0, pbc=False)
frames = [
    mp.System(sites + rng.normal(scale=0.1, size=(30, 3)), box, elements="Ar")
    for _ in range(50)
]

result = LindemannIndex().compute(frames)
result.index  # over every pair of atoms
result.running  # of the frames up to each one
system = frames[0].with_columns(result)  # the column 'lindemann'
```

The next example compares this cluster with one whose atoms move away from their sites, as
in a liquid:

```python
from mdapy.visualization import plot

steps = rng.normal(scale=0.15, size=(50, 30, 3))
liquid = [
    mp.System(sites + walk, box, elements="Ar") for walk in np.cumsum(steps, axis=0)
]
melted = LindemannIndex().compute(liquid)

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.running, label="vibrating about sites")
    ax.plot(melted.running, label="wandering away")
    ax.axhline(0.1, color="0.5", linestyle="--")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Lindemann index")
    ax.legend()
    plot.save(fig, "images/lindemann", formats=("png",))
```

![Running Lindemann index](images/lindemann.png)

*The Lindemann index over the frames up to each one. It becomes constant for atoms that
vibrate around their sites, and it keeps rising for atoms that move away. The dashed line
marks 0.1, which is about the index of a solid at its melting point.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `unwrap` | bool | `True` | | `True`: follow the atoms through the periodic boundaries; `False`: take the positions as they are, already unwrapped |

`compute(frames, *, progress=None, cancel=None)` takes a sequence of systems, and matches
and unwraps the atoms, as the [mean squared displacement](msd.md#parameters) does. It
takes `progress` and `cancel` as [every analysis](index.md#parameters) does. The distances
are those between the unwrapped positions, not those between the nearest periodic images.

## Results

`compute` returns a `LindemannResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `index` | float64 | the index $\delta$ over every pair of atoms and every frame |
| `atomic` | (N,) float64 | the index $\delta_i$ of each atom, averaged over its pairs, with the atoms in the order of the first frame; NaN for two atoms that have the same position in every frame; written to the column `lindemann` |
| `running` | (T,) float64 | the index $\delta$ over the frames from the first to each one; 0 for the first frame |

## Errors

`compute` raises `InvalidParameter` when there are fewer than two atoms, and in the same
cases as the [mean squared displacement](msd.md#errors).

## Definition

Let $r_{ij}$ be the distance between atoms $i$ and $j$, and $\langle \cdot \rangle$ the
average over the frames. For $N$ atoms,

$$
\delta = \frac{2}{N(N-1)} \sum_{i<j}
\frac{\sqrt{\langle r_{ij}^2 \rangle - \langle r_{ij} \rangle^2}}{\langle r_{ij} \rangle} ,
\qquad
\delta_i = \frac{1}{N-1} \sum_{j \ne i}
\frac{\sqrt{\langle r_{ij}^2 \rangle - \langle r_{ij} \rangle^2}}{\langle r_{ij} \rangle} .
$$

$\delta$ is the mean of the $\delta_i$. A rigid motion of all atoms changes no distance,
so its index is 0.

!!! quote "Please cite"
    [Lindemann (1910)](../reference/references.md#lindemann1910); for this index of the distances, [Zhou et al. (2002)](../reference/references.md#zhou2002).
