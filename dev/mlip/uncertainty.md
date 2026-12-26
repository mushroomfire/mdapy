# Uncertainty and novelty

A model gives you energies and forces for any structure, also for those far from everything
it has learned. Two measures find such frames without labels, so that you can choose the
ones worth a DFT calculation:

- `committee` computes how much several models disagree about a frame. They can be MIRAP
  models that were trained with different seeds, or models of different kinds.
- `novelty` computes how far a frame is from all frames of the training set. The distance is
  measured between descriptors, such as [SOAP](soap.md).

<!-- files: ../examples/crconi -->
```python
import numpy as np
from mdapy.calculators import EAM, MIRAP
from mdapy.io import read
from mdapy.mlip import SOAP, committee, novelty, structure_descriptors
from mdapy.visualization import plot

sqs = read("SQS.xyz")  # 108 atoms of CrCoNi
rng = np.random.default_rng(1)


def shaken(amplitude, missing=0):
    """The alloy with its atoms shaken, and some atoms taken away."""
    moved = sqs.with_columns(
        positions=sqs["positions"] + rng.normal(0, amplitude, (len(sqs), 3))
    )
    keep = np.ones(len(sqs), dtype=bool)
    keep[rng.choice(len(sqs), missing, replace=False)] = False
    return moved.filter(keep)


train = [shaken(a) for a in np.linspace(0.02, 0.08, 20)]
candidates = {
    "shaken as the training set": [shaken(0.05) for _ in range(10)],
    "shaken more": [shaken(a) for a in np.linspace(0.12, 0.2, 10)],
    "with vacancies": [shaken(0.05, missing=4) for _ in range(10)],
}

soap = SOAP(["Cr", "Co", "Ni"], cutoff=5.0, n_max=6, l_max=4)
known = structure_descriptors(train, soap)
models = [MIRAP("mirap.txt.xz"), EAM.zhou(["Cr", "Co", "Ni"])]
with plot.style():
    fig, ax = plot.figure()
    for name, frames in candidates.items():
        distance = novelty(structure_descriptors(frames, soap), known)
        spread = committee(frames, models).max_force  # eV/Å, the largest of each frame
        ax.scatter(distance, spread, s=10, label=name)
    ax.set_xlabel("distance from the training set (SOAP)")
    ax.set_ylabel("largest spread of the forces (eV/Å)")
    ax.legend()
    plot.save(fig, "images/uncertainty", formats=("png",))
```

![Novelty and committee spread of candidate frames](images/uncertainty.png)

*Thirty candidate frames of CrCoNi. The training set is the alloy with atoms displaced by
0.02 to 0.08 Å, and the committee consists of a MIRAP and an EAM potential. For frames like
those of the training set, both measures are small. For frames with larger displacements,
both are larger. Frames with vacancies are far from the training set, although the two
models agree about them.*

As the frames with vacancies show, one measure can miss what the other finds, so use both
when you can. To choose among the frames that are far from the training set, use [farthest
point sampling](selection.md).

## Parameters

| Function | Parameters |
|---|---|
| `committee(frames, calculators)` | `frames`: the frames. `calculators`: two or more models, which can be any MDAPY calculators |
| `novelty(points, reference=None)` | `points`: (M, D) points, such as the descriptors of frames. `reference`: (K, D) points to measure from, such as the descriptors of a training set. Without `reference`, each point is measured from the other points, and repeated frames have the distance zero |

`novelty` shares its work among [threads](../structures/parallelism.md). `committee` works
on many frames at the same time with NEP models and with MIRAP models on the GPU, and on one
after the other with the rest, as [`predict`](errors.md) does.

## Results

`committee` returns a `CommitteeResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `atoms` | (F,) int64 | | the number of atoms of each frame |
| `energy` | (F,) float64 | eV/atom | the standard deviation of the energy per atom over the models |
| `forces` | (A,) float64 | eV/Å | for each atom of all frames, one frame after the other: how far the forces of the models are from their mean force, as a root mean square over the models |
| `max_force` | (F,) float64 | eV/Å | the largest value of `forces` in each frame, which DP-GEN calls the model deviation |

`novelty` returns a (M,) float64 array, the Euclidean distance of each point from the
nearest point of `reference`.

## Errors

- `committee` raises `InvalidParameter` when there are fewer than two models or no frames.
- `novelty` raises `InvalidParameter` when the arrays are not (M, D) and (K, D) with the
  same D, or when there is no other point to measure from.

## See also

- [Errors of a model](errors.md) compares a model with labels, if you have them.
- [Coverage of descriptor space](coverage.md) measures how new each atom of a frame is, and
  not the frame as a whole.
- [Active learning](active-learning.md) chooses, labels and trains in rounds.
