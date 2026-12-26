# Choosing frames by farthest point sampling

Molecular dynamics quickly gives thousands of frames, but most of them look alike, and
labeling each one with DFT is expensive. It pays to label those that differ most from the
frames you already have. Three functions help you to find them:

- `structure_descriptors` describes each frame by one vector, the mean of the descriptors of
  its atoms. They can come from a [MIRAP](../simulation/potentials/mirap.md) or NEP model,
  or from [SOAP](soap.md) if you have no model.
- `farthest_point_sampling` chooses frames far from the training set and from each other.
- `principal_components` projects the vectors onto a plane, so that you can look at the
  choice.

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP
from mdapy.io import read_trajectory, write
from mdapy.mlip import (
    farthest_point_sampling,
    principal_components,
    structure_descriptors,
)
from mdapy.visualization import plot

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-s-omat.txt.xz
potential = MIRAP("mirap-s-omat.txt.xz")
train = read_trajectory("train.xyz")
candidates = read_trajectory("md.xyz")

old = structure_descriptors(train, potential)  # (F, D)
new = structure_descriptors(candidates, potential)

# 50 candidates far from the training set and from each other
chosen = farthest_point_sampling(new, 50, start=None, selected=old)
write("add.xyz", [candidates[i] for i in chosen])

pca = principal_components(old, count=2)
pca.ratio  # fraction of the variance on each component
with plot.style():
    fig, ax = plot.figure()
    ax.scatter(*pca.transform(new).T, s=4, color="0.75", label="candidates")
    ax.scatter(*pca.projection.T, s=4, label="train")
    ax.scatter(*pca.transform(new[chosen]).T, s=10, label="chosen")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend()
    plot.save(fig, "images/selection", formats=("png",))
```

![Frames chosen by farthest point sampling](images/selection.png)

*Map of silicon frames, described by the universal MIRAP model of size S. The training set
(blue) consists of slightly perturbed diamond crystals. The 200 candidates (gray) form four
groups, whose atoms are displaced by 0.05 to 0.4 Å, from top to bottom. The strains of the
first group spread it sideways. Of the 50 chosen frames, 40 come from the group with the
largest displacements, which is farthest from the training set, and 5, 1 and 4 from the
other groups.*

With NEP and SOAP, `structure_descriptors` works on many frames at the same time, one on
each [thread](../structures/parallelism.md). With other models it takes one frame after the
other.

## Parameters

| Function | Parameters |
|---|---|
| `structure_descriptors(frames, calculator)` | the frames, and an object with a method `descriptors(system)`, such as [MIRAP](../simulation/potentials/mirap.md), [NEP](../simulation/potentials/nep.md) or [SOAP](soap.md) |
| `farthest_point_sampling(points, count, *, start=0, selected=None)` | `points`: the (M, D) candidates. `count`: how many to choose. `start`: the index of the first one to choose, or `None` for the one farthest from `selected`. `selected`: (K, D) points that you already have |
| `principal_components(points, count=2)` | `points`: two or more (M, D) points. `count`: the number of components to keep, at most D |

If you pass `selected`, also set `start=None`. Otherwise the first candidate is always
chosen, even if it is close to a frame that you have.

The points can be descriptors of frames or of atoms, or any other features.

## Results

`structure_descriptors` returns an (F, D) array. `farthest_point_sampling` returns the int64
indices of the chosen points, in the order in which they were chosen. `principal_components`
returns a `PrincipalComponents`:

| Attribute | Meaning |
|---|---|
| `projection` | (M, count) coordinates of the points along the components |
| `components` | (count, D) unit vectors by decreasing variance, each with its largest entry positive |
| `variance` | (count,) variance along each component |
| `ratio` | (count,) fraction of the total variance |
| `mean` | (D,) mean of the points |
| `transform(points)` | coordinates of other points along the same components |

## Errors

`farthest_point_sampling` raises `InvalidParameter` when

- `points` is not (M, D), or contains values that are not finite;
- `count` is outside 0 to M, or `start` is not the index of a point;
- `count` is larger than the number of points that differ from each other and from
  `selected`;
- `start=None` is given without `selected`.

`principal_components` raises `InvalidParameter` when there are fewer than two points, a
value is not finite, or `count` is outside 1 to D.

## Definition

After the first point, farthest point sampling always chooses the point whose distance to
the nearest point already chosen, or in `selected`, is largest:

$$
i_{k+1} = \arg\max_i \min_{j \in S_k} \lVert \mathbf{x}_i - \mathbf{x}_j \rVert ,
$$

where $\mathbf x_i$ are the points, $S_k$ the points chosen after $k$ steps together with
`selected`, and $i_{k+1}$ the next one. The chosen points therefore spread over the whole
set.

The principal components are the eigenvectors of the covariance of the $M$ points,
$\frac{1}{M-1} \sum_i (\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^\mathsf{T}$,
where $\bar{\mathbf x}$ is their mean. They are sorted by decreasing eigenvalue, which is
the variance along the component.
