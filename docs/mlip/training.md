<!-- needs: gpu -->
# Training a model

`train_mirap` trains a [MIRAP](../simulation/potentials/mirap.md) potential on frames with
energies, forces and virials, on one NVIDIA GPU and without PyTorch. It follows the recipe of
[mirap](https://github.com/mushroomfire/mirap) and reads its input files. Take mirap itself for
what is [not there yet](#what-is-not-there-yet), and [Active learning](active-learning.md) to let
a loop choose the frames.

A small model of aluminium, with an EAM potential in the place of DFT:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP
from mdapy.mlip import perturb, train_mirap
from mdapy.visualization import plot

teacher = EAM.zhou(["Al"])
frames = []
for k, a in enumerate(np.linspace(3.85, 4.25, 9)):
    crystal = build_crystal("fcc", a, elements="Al", repeat=2)  # 32 atoms
    for frame in perturb(crystal, 40, displacement=0.15, strain=0.03, seed=k):
        label = teacher.compute(frame, ("energy", "forces", "virial"))
        frames.append(
            frame.with_columns(forces=label.forces).with_info(
                energy=label.energy, virial=label.virial
            )
        )

training = train_mirap(
    "al",  # the folder of the training
    frames,
    valid=0.1,  # a tenth is held out for the errors
    preset="S",
    epochs=40,
    settings={"model": {"mole_experts": False}},  # one element needs no experts
)
print(training.errors["valid"])
potential = MIRAP(training.model, device="cuda")

with plot.style():
    fig, ax = plot.figure("single")
    for part in ("train", "valid"):
        ax.semilogy(
            training.table["epoch"], training.table[f"{part}_forces_mae"], label=part
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean absolute force error (eV/Å)")
    ax.legend()
    plot.save(fig, "images/training", formats=("png",))
```

![The force errors of the training and the validation frames against the epoch](images/training.png)

*The mean absolute force errors of the frames trained on and of those held out, after each
epoch.*

## The frames

`train`, `valid` and `test` are lists of `System` or the path of an extended XYZ file. Labels are

- the info `energy`, in eV;
- the column `forces`, (N, 3) in eV/Å;
- the info `virial`, (3, 3) in eV, or else `stress`, (3, 3) in GPa; in an extended XYZ file
  the stress is in eV/Å³, and is converted.

A frame may lack any of them, and then adds nothing to that part of the loss. The info
`weight`, up to 100, is the weight of the frame in the loss. Energies far from zero are no
problem: a reference energy of each element is fitted before the first step, again after each
epoch, and at the end on all frames of the training.
[Checking frames](checks.md) finds the labels that would spoil a model.

With `valid` a number, that share of `train` is held out, evenly over the sets of elements and
the sizes. Frames of at most 4 atoms, and kinds with fewer than 20 frames, all stay in the
training.

## Parameters

`train_mirap(folder, train, valid, *, ...)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `folder` | str or path | | | the folder of the training, made if it is not there |
| `train` | list of `System`, or path | | | the frames to train on |
| `valid` | list of `System`, path or float64 | 0.1 | | the frames the errors are computed on after each epoch, or the share of `train` held out for them |
| `test` | list of `System`, or path | `None` | | frames for the errors of the final model |
| `preset` | str | `"M"` | | the size of the model, `"S"`, `"M"`, `"L"`, `"XL"` or `"X"`: from the fastest to the most accurate; `"XL"` has a message layer, `"X"` is [MIRAP-X](../simulation/potentials/mirap.md#mirap-x), with equivariant ones |
| `elements` | sequence of str | `None` | | the elements of the model; by default those of the frames. With `start`, those that `mirap.txt` keeps, [below](#starting-from-another-model) |
| `cutoff_radial` | float64 | 6 | Å | the cutoff of the distances |
| `cutoff_angular` | float64 | 5 | Å | the cutoff of the angles |
| `epochs` | int32 | 100 | | how often each frame is used |
| `batch_size` | int32 | 8 | | the frames of a step |
| `batch_atoms` | int32 | `None` | | about how many atoms a step has, in place of `batch_size` |
| `lr` | float64 | 4e-3, or 3e-4 with `start` | | the learning rate after the first epoch |
| `lr_min` | float64 | 2e-6 | | the learning rate at the end |
| `start` | path | `None` | | the model to start from, [below](#starting-from-another-model); by default new parameters |
| `max_hours` | float64 | `None` | h | ends before the epoch that would not fit in this time from the call, [below](#going-on-after-a-stop) |
| `seed` | int32 | 0 | | of the share held out, the first parameters and the order of the frames |
| `settings` | path or dict | `None` | | an input file of `mirap train`, or its tables, [below](#an-input-file-of-mirap) |
| `log` | bool | `True` | | print a line for each epoch |
| `progress` | callable | `None` | | called as `progress(done, total)` with the steps |
| `cancel` | `CancelToken` | `None` | | stops the training; the same call goes on from its last checkpoint |

### An input file of mirap

`settings` takes the TOML file of a `mirap train`, or a dict of its tables `"model"` and
`"train"`, for the keys that have no parameter above. A key is given once, there or as a
parameter:

<!-- skip-test -->
```python
train_mirap("run", settings="input.toml")  # the frames are in the file too
train_mirap(
    "run-2",
    frames,
    preset="M",  # to be given when there is a table "model"
    settings={
        "model": {"mole_experts": False},
        "train": {"lambda_e": 20.0, "stage2_start": 0.67, "eval_every": 5},
    },
)
```

Keys that only tell how mirap runs, such as `compile` or `device`, are ignored. A key whose
value MDAPY cannot follow is an error that names it. The meaning of the keys is in
[mirap's documentation](https://mushroomfire.github.io/mirap/).

### Short distances

At distances shorter than those of its training frames a network extrapolates, also with the
repulsion of ZBL added to it. With `zbl_takeover` each pair of elements has a window of distances,
below which the network sees the same distance for every pair of atoms, so that only ZBL changes there.
It is off by default. Where a model is wrong at short distances, first add frames that have such
distances; the takeover is for data that cannot be extended.

<!-- skip-test -->
```python
train_mirap("run", frames, preset="M", settings={"model": {"zbl_takeover": "auto"}})
```

| Key of `"model"` | Value |
|---|---|
| `zbl_takeover` | `"auto"`: the windows come from the training frames, and each ends where fewer than 10 pairs of its elements are closer, or at 0.3 of the sum of the covalent radii. `[x_in, x_out]`: this window for all elements, in units of the sum of the covalent radii. `False`: none. It needs `zbl`, which the presets have |
| `zbl_takeover_pairs` | windows in Å for some pairs of elements in place of these, such as `{"H-O": [0.6, 0.7]}` |
| `zbl_takeover_cap` | with `"auto"`, the largest end of a window between bonded elements, in units of the sum of the covalent radii; by default 1.0 for up to 20 elements and 0.6 for more |

The log and `input.toml` have the windows, and the log the number of training pairs that are closer than
the ends of their windows. For windows that you give, it warns when a pair of elements has 10 or more
of them. The network cannot correct ZBL for these pairs, and what ZBL misses of their labels disturbs
its other terms: move the window to shorter distances then, or take `"auto"`.

MIRAP-X cannot be trained with a takeover yet: `zbl_takeover` with `preset="X"` is an error.

## Results

`train_mirap` returns a `MIRAPTraining`:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `model` | str | | the path of the model file, for [`MIRAP`](../simulation/potentials/mirap.md) and, but for X, `pair_style mirap/kk` of LAMMPS |
| `finished` | bool | | `False` when `max_hours` ended it: the same call goes on |
| `errors` | dict | eV per atom, eV/Å, GPa | of `"train"`, `"valid"` and `"test"` the errors of the final model: `energy_rmse`, `energy_mae`, `forces_rmse`, `forces_mae`, `stress_rmse`, `stress_mae` |
| `table` | polars.DataFrame | as `errors` | a row for each epoch: `epoch`, `lr`, `loss`, and the errors as `train_energy_rmse` or `valid_forces_mae` |
| `elements` | tuple of str | | the elements of the model |
| `frames` | dict | | the number of frames of each set |

[`predict`](errors.md) gives the errors frame by frame.

### The folder

| File | Holds |
|---|---|
| `mirap.txt` | the model of the last checkpoint, and at the end the final one |
| `training.npz` | the last checkpoint: the parameters and all that is needed to go on, or to start another training from |
| `loss.out` | the errors of each epoch, as mirap writes them: meV per atom, meV/Å, GPa |
| `train.log` | the lines printed |
| `input.toml` | every setting, as an input of `mirap train` |
| `result.json` | how the training ended, and the errors of the final model |

## Starting from another model

`start` trains a model further on new frames, for a fine-tuning. It takes the `training.npz` of
another training, or a released model of mirap in this form, from
[version 1.1 of MIRAP_models](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1):

<!-- skip-test -->
```python
# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.1/mirap-m-omat.npz
train_mirap("cu-ni", "cu_ni.xyz", start="mirap-m-omat.npz", epochs=30)
train_mirap("cu-ni-2", "more.xyz", start="cu-ni/training.npz", epochs=30)
```

The size, the cutoffs and the other settings of the model come from `start`; one given that
differs is an error. The parameters and the scaling of the features are kept, and the optimizer
and the learning rate begin anew, the rate from 3e-4 unless `lr` is given. `mirap.txt` alone
cannot be started from: its tables do not hold the parameters.

A model that you trained with mirap itself is converted by mirap 1.2.0 or newer:

```bash
mirap export model.pt --training model.npz
```

A model with a [ZBL takeover](#short-distances), such as the released ones of MPtrj and SPICE, needs a mirap
newer than 1.2.0 for this. It keeps its windows, which cannot be changed, and no model can be given
some here. A MIRAP-X of mirap cannot be started from yet: train it further with mirap. One that
`train_mirap` trained can be, by its `training.npz`.

- **Energies.** The reference energy of each element is fitted to the frames before the first
  step, since labels of other DFT settings differ mostly by an energy for each element. The log
  lists the changes. It warns of elements in fewer than 10 frames, and says when the frames cannot
  tell the references apart, as when all have one composition.
- **Elements.** `mirap.txt` has only the elements of the training frames, so that
  [`MIRAP`](../simulation/potentials/mirap.md) refuses the others: their energies would still be
  those of the old labels while the rest of the model has changed. `elements` keeps more, with a
  warning. `training.npz` has all elements of `start`, for a later training.
- **Old frames.** New frames alone let the model forget what it knew elsewhere. To keep it, put
  frames of the old kind in the same list; those of other DFT settings go in without `energy`.
  Give `valid` as new frames then: a share would be drawn from the old ones too.
- **Few frames.** With a few hundred frames, watch the force errors of `valid` in the log: when
  they rise while those of `train` still fall, the model learns the frames by heart. Train again
  for fewer steps then, with smaller `epochs`.
- **Is it worth it?** Fine-tuning is not always better than training from scratch: with a few
  hundred frames the forces may gain and the energies lose. Compare the two on frames held out.

The same call on the same folder goes on by itself: `start` is for the beginning of a training
and no restart.

## Going on after a stop

The same call goes on from the last checkpoint, written after every epoch, as if it had not been
stopped: with the same build of MDAPY and the same type of GPU, two trainings of the size S, M, L
or XL with the same input give the same model to the last bit, stopped or not. On another type
of GPU, or with another version of MDAPY or CUDA, the models differ a little. Two equal
trainings of X always differ a little: the threads of the GPU add to shared sums in no fixed
order, and the rounding changes with the order. So a job of a
cluster that reaches its time limit is submitted again as it is. With `max_hours` it ends by
itself before the epoch that would not fit, but for the first of a call. Reading the frames
counts; the last fit of the energy references and the final errors come after the time and take
about as long as an epoch: set `max_hours` lower than the limit of the job by two epochs or
more. When the training has ended, the call returns its result at once.

The folder belongs to one training: other frames or settings, the number of epochs among
them, or another `start` are an error. `max_hours` and `log` may change.

## Memory

The memory of the GPU grows with the atoms of a step, their neighbors and the size of the
model. A training over the periodic table with steps of 30 000 atoms, about 50 neighbors each
within 6 Å, takes about 1.2 GiB for S, 2.1 GiB for M, 3 GiB for L and 4 GiB for XL. When a step
does not fit, take a smaller `batch_size` or `batch_atoms`.

X takes far more: 14 GiB for a training on metals with steps of 32 frames, 2000 atoms on
average. It keeps as many intermediate values as the free memory holds and computes the others
again, so a smaller GPU trains the same model in more time. The variable of the environment
`MDAPY_MIRAP_KEEP`, 0 to 1, lowers the share it keeps, for a GPU that other programs share.

The frames stay in the memory of the computer, with the vectors to the neighbors within
`cutoff_radial` of all their atoms: 16 bytes for each, so about 0.8 GB for a million atoms with
50 neighbors.

## What is not there yet

- **Several GPUs**: a training runs on one.
- **AMD GPUs**: the training has not been tested on them.
- **Other models of mirap**: several message layers in XL, other channels, degrees or heads of X,
  magnetic models and models with charges.
- **Extrapolation grades**, by which [active learning](active-learning.md#training-with-mirap) can choose frames.

[mirap](https://mushroomfire.github.io/mirap/) does all of these.

## Errors

- `InvalidParameter`: there is no GPU, or no GPU part of MDAPY (`pip install "mdapy[cuda12]"`);
  a setting is not valid, or only mirap has it; no frame has a label; the folder holds a training
  of other frames or settings; no training can start from `start`, or its model has other
  settings or lacks an element of the frames.
- `CalculationFailed`: the loss is no longer finite. Look at the labels, or lower `lr`.
- `Cancelled`: `cancel` was set.
- `MemoryError`: a step does not fit in the memory of the GPU; the message tells what was asked
  for and what is free. Take a smaller `batch_size` or `batch_atoms`.

!!! quote "Please cite"
    MIRAP: [Wu et al. (2026)](../reference/references.md#wu2026mirap).
