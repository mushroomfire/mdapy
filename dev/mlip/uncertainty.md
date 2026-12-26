# Uncertainty and novelty

A model gives you energies and forces for any structure, also for those far from everything
it has learned. Three measures find such frames without labels, so that you can choose the
ones worth a DFT calculation:

- `committee` computes how much several models disagree about a frame. They can be MIRAP
  models that were trained with different seeds, or models of different kinds.
- `novelty` computes how far a frame is from all frames of the training set. The distance is
  measured between descriptors, such as [SOAP](soap.md).
- `ActiveSet` computes the [extrapolation grade](#the-extrapolation-grade), which tells how
  new each atom is to a MIRAP model. It needs the frames that the model was trained on.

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

## The extrapolation grade

A MIRAP model describes the environment of an atom by a set of numbers in which its energy
is linear. For each element, an `ActiveSet` selects environments of the
training set that span as large a volume as possible in these numbers. The grade of an atom
is the largest coefficient when its environment is written in the selected ones. Up to 1 it
lies among them, and above 1 it lies outside
([Podryabinkin and Shapeev, 2017](../reference/references.md#podryabinkin2017);
[Lysogorskiy et al., 2023](../reference/references.md#lysogorskiy2023)).

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP
from mdapy.io import read_trajectory
from mdapy.mlip import ActiveSet

model = MIRAP("alloy/mirap.txt", device="cuda")
with read_trajectory("train.xyz") as frames:  # what the model was trained on
    active = ActiveSet.build(frames, model)
active.save("active-set.npz")  # ActiveSet.load("active-set.npz", model) reads it

with read_trajectory("runs.xyz") as frames:
    runs = list(frames)
print(active.grades(runs).frames)  # a grade for each frame
new = [runs[k] for k in active.choose(runs, 60)]  # at most 60 to label
```

- **A limit near 1 is not sharp.** Many sets of environments span nearly the same volume,
  and `seed` and rounding decide which one is found. Between two such sets, the grade of a
  frame differs by some ten percent, and for a few frames by up to about half. Use a limit
  several times larger than 1.
- **It detects new environments**, but not a wrong energy of a known one. Its scale differs
  from model to model, so compare it with the errors on some labeled frames first.
- **An active set belongs to one model file.** Give `build` all frames that the model has
  seen. For a fine-tuned model, these include the frames of the model it started from.
  Frames that you leave out count as new.

`ActiveSet` works with MIRAP models of the sizes S, M, L and XL without magnetic moments, on
an NVIDIA GPU. It has not been tested on AMD GPUs. For MIRAP-X, use `mirap extrapolation`
of the program [mirap](https://mushroomfire.github.io/mirap/). [Active
learning](active-learning.md#the-choice-of-frames) can use the grade in its rounds.

## Parameters

| Function | Parameters |
|---|---|
| `committee(frames, calculators)` | `frames`: the frames. `calculators`: two or more models, which can be any MDAPY calculators |
| `novelty(points, reference=None)` | `points`: (M, D) points, such as the descriptors of frames. `reference`: (K, D) points to measure from, such as the descriptors of a training set. Without `reference`, each point is measured from the other points, and repeated frames have the distance zero |
| `ActiveSet.build(frames, model, *, seed=0)` | `frames`: the training frames. `model`: a `MIRAP` with `device="cuda"`. `seed`: chooses the atoms from which the selection starts |
| `ActiveSet.load(path, model)` | `path`: a file written by `save`. `model`: the model it was built for |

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

An `ActiveSet` has these methods and attributes:

| Name | Type | Meaning |
|---|---|---|
| `grades(frames)` | `Grades` | the grades of frames, see below |
| `choose(frames, count)` | list of int32 | the indices of at most `count` frames, beginning with the highest grade. A frame is skipped if its grade is no longer above `tolerance` once the frames chosen before it belong to the set |
| `save(path)` | | writes the set to an `.npz` file |
| `elements` | tuple of str | the elements of the training frames |
| `ranks` | dict | the number of selected environments of each element |
| `converged` | bool | whether no training atom has a grade above `tolerance` |
| `tolerance` | float64 | 1.01 |

`Grades` has these attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `frames` | (F,) float64 | the highest grade among the atoms of each frame |
| `atoms` | (A,) float64 | the grade of each atom of all frames, one frame after the other: the larger of `inside` and `outside`, and infinite for an element without training atoms |
| `inside` | (A,) float64 | the largest coefficient of the atom |
| `outside` | (A,) float64 | the part of the environment that the training set does not span at all, relative to the largest such part of a training atom |

## Errors

- `committee` raises `InvalidParameter` when there are fewer than two models or no frames.
- `novelty` raises `InvalidParameter` when the arrays are not (M, D) and (K, D) with the
  same D, or when there is no other point to measure from.
- `ActiveSet` raises `InvalidParameter` when the model is not on the GPU or has no grades
  here, when there are no frames, or when the file belongs to another model. It raises
  `MemoryError` when the GPU has too little memory.

## See also

- [Errors of a model](errors.md) compares a model with labels, if you have them.
- [Coverage of descriptor space](coverage.md) measures how new each atom of a frame is, and
  not the frame as a whole.
- [Active learning](active-learning.md) chooses, labels and trains in rounds.

!!! quote "Please cite"
    The extrapolation grade:
    [Podryabinkin and Shapeev (2017)](../reference/references.md#podryabinkin2017) and
    [Lysogorskiy et al. (2023)](../reference/references.md#lysogorskiy2023).
