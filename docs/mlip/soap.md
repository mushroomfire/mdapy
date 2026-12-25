# SOAP descriptors

To compare atomic environments, you need numbers that describe them. `SOAP` computes such a
vector for each atom, the smooth overlap of atomic positions. The vector stays the same when
you rotate or move the structure or reorder its atoms, and it needs no model.

Because it needs no trained model, you can use SOAP from the start, to [choose
frames](selection.md) or to draw a map of a set. The descriptors of a MIRAP or NEP model
serve the same purpose. The values are those of SOAP in DScribe with its default Gaussian
radial functions.

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.mlip import SOAP, principal_components, structure_descriptors
from mdapy.visualization import plot

soap = SOAP(["Cu"], cutoff=5.0, n_max=8, l_max=6, sigma=0.5)
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
soap.descriptors(copper).shape  # (108, 252): one row per atom
soap.dimension  # 252

# twenty frames each of fcc, hcp and bcc copper, shaken and strained
rng = np.random.default_rng(0)
cells = {
    "fcc": build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)),
    "hcp": build_crystal("hcp", 2.556, elements="Cu", repeat=(4, 3, 3)),
    "bcc": build_crystal("bcc", 2.87, elements="Cu", repeat=(4, 4, 4)),
}
frames, names = [], []
for name, cell in cells.items():
    for _ in range(20):
        box = mp.Box(cell.box.matrix @ (np.eye(3) + rng.normal(0, 0.01, (3, 3))))
        strained = cell.with_box(box, scale_positions=True)
        noise = rng.normal(0, rng.uniform(0.05, 0.1), (len(cell), 3))
        frames.append(strained.with_columns(positions=strained["positions"] + noise))
        names.append(name)

points = structure_descriptors(frames, soap)  # the mean of the atoms of each frame
# the length of SOAP grows with the density; unit vectors compare the shapes
points /= np.linalg.norm(points, axis=1, keepdims=True)
pca = principal_components(points, count=2)
with plot.style():
    fig, ax = plot.figure()
    for name in cells:
        mine = np.array(names) == name
        ax.scatter(*pca.projection[mine].T, s=8, label=name)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend()
    plot.save(fig, "images/soap", formats=("png",))
```

![Frames of three structures by their SOAP](images/soap.png)

*Sixty frames of copper, twenty of each structure, on the first two principal components of
their SOAP. The atoms are displaced by 0.05 to 0.1 Å and the boxes strained by about 1 %.
The vector of a frame is the mean over its atoms, divided by its length. The hcp frames lie
apart from the others, and the fcc frames lie next to the bcc frames.*

## Parameters

`SOAP(species, cutoff=5.0, *, n_max=8, l_max=6, sigma=0.5, crossover=True)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `species` | sequence of str | | | the elements. Every atom must be one of them. List all elements of your set, so that the vectors of all its frames can be compared |
| `cutoff` | float64 | 5.0 | Å | the cutoff of the radial functions, above 1 Å |
| `n_max` | int32 | 8 | | the number of radial functions |
| `l_max` | int32 | 6 | | the highest degree of the spherical harmonics, at most 20 |
| `sigma` | float64 | 0.5 | Å | the width of the Gaussian on each neighbor |
| `crossover` | bool | `True` | | whether to keep the products of the densities of two different elements. Without them the length of the vector grows with the number of elements, and with them about as its square |

`descriptors(system, *, neighbors=None, progress=None, cancel=None)` computes the
descriptors of a system with an `element` column. You can pass a [neighbor
list](../structures/neighbor.md) that you already have, if it extends at least to `reach`.

The property `reach` is `cutoff` plus 3.72 `sigma`, the distance over which the Gaussian of
a neighbor decays to a thousandth. The property `dimension` is the number of values per
atom.

## Results

`descriptors` returns a (N, `dimension`) float64 array, the power spectrum of each atom. The
values are ordered by pair of species, then by degree l, then by pair of radial functions.
The species are in the order of their atomic numbers, and each pair occurs once. Within one
species, each pair of radial functions also occurs once.

With one element there are (n_max (n_max + 1) / 2) (l_max + 1) values. With S elements there
are (S n_max)(S n_max + 1) / 2 (l_max + 1), or without `crossover` S times the number for
one element.

DScribe's `SOAP` gives the same values in the same order with the same `species`, `n_max`,
`l_max` and `sigma`, and with `r_cut` equal to `cutoff`. For `crossover=False`, pass it
`compression={"mode": "crossover"}`.

**Compare unit vectors.** The values grow with the number of neighbors within the cutoff, so
a denser structure has a longer vector. If you divide the vectors by their lengths, as
above, you compare the shapes of the environments. The dot product of two such vectors is
the usual SOAP kernel.

## Errors

`SOAP` raises `InvalidParameter` when

- `species` is empty, or contains an unknown element or one element twice;
- `cutoff` is not above 1 Å, or `sigma` is not positive;
- `n_max` is below 1, or `l_max` is outside 0 to 20;
- there are so many radial functions within so short a cutoff that they are linearly
  dependent.

`descriptors` raises `MissingProperty` when the system has no `element` column, and
`InvalidParameter` when an atom is of an element that is not in `species`.

## Definition

Around atom i, each neighbor of element Z carries a Gaussian of width σ, and so does the
atom itself if it is of this element. Their sum is the density of the element:

$$
\rho^Z_i(\mathbf r) = \sum_{j \in Z,\; r_{ij} < r_\text{cut} + 3.72\sigma} e^{-|\mathbf r - \mathbf r_{ij}|^2 / 2\sigma^2}.
$$

The sum runs over the atoms $j$ of element $Z$ at the vectors $\mathbf r_{ij}$ from atom
$i$, of length $r_{ij}$. $r_\text{cut}$ is `cutoff` and $\sigma$ is `sigma`. The density is
expanded in radial functions $g_{nl}$, with $n$ from 1 to `n_max`, and in the real spherical
harmonics $Y_{lm}$ of degree $l$ up to `l_max`. With $\hat{\mathbf r}$ the direction of
$\mathbf r$, the coefficients are

$$
c^Z_{nlm} = \int g_{nl}(r)\, Y_{lm}(\hat{\mathbf r})\, \rho^Z_i(\mathbf r)\, d\mathbf r.
$$

The power spectrum of the elements $Z_1$ and $Z_2$ and the radial functions $n$ and $n'$ is

$$
p^{Z_1 Z_2}_{n n' l} = \pi \sqrt{\frac{8}{2l + 1}} \sum_{m=-l}^{l} c^{Z_1}_{nlm}\, c^{Z_2}_{n'lm}.
$$

The radial functions of each $l$ are combinations of `n_max` Gaussians
$r^l e^{-\alpha_k r^2}$. The exponents $\alpha_k$ are chosen so that the Gaussians decay to
a thousandth at `n_max` distances from 1 Å to `cutoff`. Löwdin's symmetric
orthonormalization makes the combinations orthonormal. The integrals over r then have a
closed form, so MDAPY does not approximate any integral.

## See also

- [Choosing frames](selection.md) uses the descriptors in `structure_descriptors`,
  `farthest_point_sampling` and `principal_components`.
- [NEP](../simulation/potentials/nep.md) and [MIRAP](../simulation/potentials/mirap.md) have
  a method `descriptors` too.

!!! quote "Please cite"
    [Bartók, Kondor and Csányi (2013)](../reference/references.md#bartok2013); for these
    conventions, [Himanen et al. (2020)](../reference/references.md#himanen2020).
