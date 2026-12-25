# Coverage of descriptor space

A model is reliable only for atomic environments like those in its training set. Two numbers
tell you how much a set covers, and you can compute them before you have labels or a model:

- `entropy` measures how varied the environments of a set are.
- `information_gain` measures how new the environments of other structures are to the set.

Both come from the QUESTS method. `QUESTS` computes the descriptor that the method was made
for, from the distances of each atom to its nearest neighbors and the distances between
these neighbors.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.mlip import QUESTS, entropy, information_gain, perturb
from mdapy.visualization import plot

quests = QUESTS()  # 32 nearest neighbors within 5 Å
fcc = build_crystal("fcc", 4.05, elements="Al", repeat=(3, 3, 3))
bcc = build_crystal("bcc", 3.24, elements="Al", repeat=(4, 4, 4))
hcp = build_crystal("hcp", 2.86, elements="Al", repeat=(4, 3, 3))


def descriptors(frames):
    """The descriptors of the atoms of all frames, one after the other."""
    return np.concatenate([quests.descriptors(frame) for frame in frames])


# three training sets of 40 frames, shaken and strained by up to 3 %
mixed = zip(
    perturb(fcc, 14, displacement=0.2, seed=2),
    perturb(bcc, 14, displacement=0.2, seed=3),
    perturb(hcp, 14, displacement=0.2, seed=4),
)
sets = {
    "fcc, 0.05 Å": perturb(fcc, 40, displacement=0.05, seed=0),
    "fcc, 0.2 Å": perturb(fcc, 40, displacement=0.2, seed=1),
    "fcc, bcc, hcp, 0.2 Å": [frame for three in mixed for frame in three][:40],
}
# new structures: bcc shaken by 0.1 Å
new = descriptors(perturb(bcc, 5, displacement=0.1, seed=5))

bins = np.arange(-6, 35, 0.5)  # nats
with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    for name, frames in sets.items():
        counts = range(1, len(frames) + 1)
        left.plot(
            counts, [entropy(descriptors(frames[:n])) for n in counts], label=name
        )
        gain = information_gain(new, descriptors(frames))
        right.hist(gain, bins=bins, histtype="step", label=name)
    left.set_xlabel("Frames")
    left.set_ylabel("Entropy (nats)")
    left.legend()
    right.axvline(0, color="0.6", lw=0.8)
    right.set_xlabel("Information gain of the new atoms (nats)")
    right.set_ylabel("Atoms")
    plot.save(fig, "images/coverage", formats=("png",))
```

![Entropy of three training sets and information gain of new structures](images/coverage.png)

*Three training sets of aluminium, each of 40 frames with 72 to 128 atoms. Left: entropy of
the first frames of each set. With fcc shaken by 0.05 Å it levels off near 1.4 nats, because
each new frame repeats the environments of the others. With fcc shaken by 0.2 Å it reaches
about 4.7, and with bcc and hcp added 5.3. Right: information gain of the atoms of new
frames, bcc shaken by 0.1 Å, for each set. A value above zero means that the environment is
new to the set. This is so for every atom with the two fcc sets, and for none with the set
that contains bcc.*

## Definition

**Descriptor.** Take the k = `num_neighbors` nearest neighbors j of atom i that are closer
than the cutoff r<sub>c</sub>, nearest first. They give the two parts of the descriptor:

$$
x^{(1)}_j = \frac{w(r_{ij})}{r_{ij}},
\qquad
x^{(2)}_s = \frac{1}{k} \sum_j \left[ \frac{\sqrt{w(r_{ij}) w(r_{il})}}{r_{jl}} \right]_{(s)},
\qquad
w(r) = \left( 1 - \frac{r^2}{r_c^2} \right)^2
$$

Here [·]<sub>(s)</sub> is the s-th largest value over the other neighbors l of i, for s = 1
… k − 1. If an atom has fewer than k neighbors within the cutoff, the missing ones give
zeros. The descriptor has 2k − 1 values and does not depend on the elements.

**Entropy and information gain.** Take N points x<sub>i</sub>, such as the descriptors of
all atoms of a training set, and put a Gaussian of bandwidth h on each. The entropy H of the
set and the information gain δH of another point y are

$$
H = -\frac{1}{N} \sum_{i=1}^{N} \ln \left[ \frac{1}{N} \sum_{j=1}^{N} e^{-|x_i - x_j|^2 / 2h^2} \right],
\qquad
\delta H(y) = -\ln \sum_{j=1}^{N} e^{-|y - x_j|^2 / 2h^2}
$$

**How to read H.** It is zero when all points are the same, and ln N when no two of them are
close. It grows while new points fill new regions, and levels off when they fall among the
earlier ones. It can also fall a little, because points added among others raise the density
there.

**How to read δH.** It is negative for a point among the points of the set. Away from them
it is positive and grows with the square of the distance to the nearest one. The authors of
QUESTS found that the errors of a model grow with the δH of the environments relative to its
training set, so δH > 0 shows where a model extrapolates. The fraction of the atoms with δH
≤ 0 is what QUESTS calls the overlap of two sets.

**Bandwidth.** QUESTS chose 0.015 Å⁻¹ for its descriptor with a cutoff of 5 Å and 32
neighbors. Other descriptors, such as [SOAP](soap.md), have other units and need a bandwidth
of their own. You can compare entropies and gains only when they were computed with the same
descriptor and the same bandwidth.

## Parameters

`QUESTS(cutoff=5.0, num_neighbors=32)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | 5.0 | Å | the cutoff r<sub>c</sub>, above zero |
| `num_neighbors` | int32 | 32 | | the number k of nearest neighbors, at least 1 |

`descriptors(system, *, neighbors=None, progress=None, cancel=None)` computes the
descriptors of a system. You can pass a [neighbor list](../structures/neighbor.md) that you
already have, if it extends at least to `cutoff`. The property `dimension` is the number of
values per atom, 2 `num_neighbors` − 1.

`entropy(points, bandwidth=0.015, *, progress=None, cancel=None)` and
`information_gain(points, reference, bandwidth=0.015, *, progress=None, cancel=None)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `points` | (N, D) float64 | | the points. For `entropy` these are, for example, the descriptors of the atoms of a training set, and for `information_gain` those of new structures |
| `reference` | (K, D) float64 | | the points to compare with, such as the descriptors of the atoms of a training set |
| `bandwidth` | float64 | 0.015 | the width h of the Gaussians, in the units of the points |

The time grows with N² for `entropy` and with NK for `information_gain`, because every point
is compared with every reference point. The work is shared by
[threads](../structures/parallelism.md).

## Results

| Call | Type | Unit | Meaning |
|---|---|---|---|
| `descriptors(system)` | (N, dimension) float64 | Å⁻¹ | the k values of x<sup>(1)</sup>, nearest first, then the k − 1 of x<sup>(2)</sup>, largest first |
| `entropy(points)` | float64 | nats | the entropy H of the points |
| `information_gain(points, reference)` | (N,) float64 | nats | δH of each point relative to the reference |

The values are those of the [QUESTS package](https://github.com/dskoda/quests) of the
authors, with these differences:

- **Far from all reference points**, `information_gain` of MDAPY stays finite. QUESTS gives
  infinity when all Gaussians are smaller than the smallest double.
- **Neighbors at the same distance.** In a perfect crystal the k-th neighbor and the next
  one can be equally far, and the second part of the descriptor depends on which of them is
  taken. MDAPY goes by the number of the atom and then by the periodic image, and QUESTS by
  the order of its search, so the values can differ. In shaken structures, such as those of
  training sets, this does not happen.
- **Boxes that are periodic along some directions only.** MDAPY counts the periodic images
  along these directions. QUESTS treats such a box as not periodic at all.
- **Rounding.** QUESTS rounds the fractional coordinates of the atoms to 12 digits, and
  MDAPY does not.

## Errors

- `QUESTS` raises `InvalidParameter` when `cutoff` is not a finite number above zero, or
  `num_neighbors` is not an integer of at least 1.
- `descriptors` raises `InvalidParameter` when the neighbor list was built for other
  positions or does not extend to `cutoff`.
- `entropy` and `information_gain` raise `InvalidParameter` when an array is not (N, D) with
  at least one point, contains values that are not finite, or has another D than the other
  array. They also raise it when `bandwidth` is not above zero.

!!! quote "Please cite"
    [Schwalbe-Koda et al. (2025)](../reference/references.md#schwalbe-koda2025)

## See also

- [Uncertainty and novelty](uncertainty.md) measures the distance of a frame from a training
  set, and how much several models disagree about it.
- [Choosing frames](selection.md) picks the frames that differ most from a set.
- [Generated structures](generation.md) and [Perturbed structures](perturbation.md) make
  structures that a set lacks.
