<!-- needs: gpu -->
# Training a model

If you have structures with known energies and forces, usually from DFT, `train_mirap`
turns them into a [MIRAP](../simulation/potentials/mirap.md) potential. You need one
NVIDIA or AMD [GPU](../getting-started/installation.md#on-a-gpu), but not PyTorch. On an
NVIDIA GPU, install MDAPY with `pip install "mdapy[cuda12-vendor]"`, because the training
uses [NVIDIA's cuBLAS](../getting-started/installation.md#nvidias-libraries-for-the-dft).

You may not have to start from nothing:

- **Is a ready-made model good enough?** The [universal MIRAP
  models](../simulation/potentials/mirap.md) cover 89 elements. Test one on your material
  first.
- **Do you have only a few frames, or a model of a similar material?** [Continue the
  training of that model](#starting-from-another-model) on your frames.
- **Otherwise, train from scratch**, as in the example below. If you do not know yet which
  structures to compute, [Active learning](active-learning.md) can choose them for you.

The training follows the recipe of [mirap](https://github.com/mushroomfire/mirap) and reads
its input files. [A few things that mirap can do](#what-is-not-there-yet) are still missing
here. The times of two large trainings are in [Performance](../performance/mirap-training.md).

The example trains a small model of aluminum. To keep it quick, an EAM potential computes
the energies, forces and virials that would normally come from DFT:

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

*The mean absolute force error after each epoch, for the training frames and for the
validation frames, which the training does not use.*

## The frames

Pass the frames as a list of `System` or as the path of an extended XYZ file. The labels
of a frame are

- the info `energy`, in eV;
- the column `forces`, (N, 3) in eV/Å;
- the info `virial`, (3, 3) in eV, or instead `stress`, (3, 3) in GPa. In an extended XYZ
  file the stress is in eV/Å³, and MDAPY converts it.

A frame does not need all of them: a missing label is left out of the loss. To give a frame
more or less influence, set its info `weight` to a number above 0 and up to 100 (1 by
default).

You can use the total energies of a DFT code as they are, however large. MDAPY fits a
reference energy for each element and subtracts it. It repeats the fit after each epoch, and
at the end on all training frames. Wrong labels do more harm, so
[check the frames](checks.md) before you train.

If `valid` is a number, MDAPY sets aside this share of `train` to measure the errors. It
takes the same share from every combination of elements and size, where the sizes are up to 4
atoms, 5 to 15, and more. All frames of at most 4 atoms, and all groups of fewer than 20
frames, stay in the training. If less than
half of the share could be set aside in this way, the frames are drawn at random from all
of them.

## Parameters

`train_mirap(folder, train, valid, *, ...)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `folder` | str or path | | | the folder to write the training to; it is created if needed |
| `train` | list of `System`, or path | | | the frames to train on |
| `valid` | list of `System`, path or float64 | 0.1 | | the validation frames, on which the errors are computed after each epoch, or the share of `train` to set aside for this |
| `test` | list of `System`, or path | `None` | | frames on which only the final model is tested |
| `preset` | str | `"M"` | | the size of the model, from the fastest to the most accurate: `"S"`, `"M"`, `"L"`, `"XL"`, which has a message layer, or `"X"`, which is [MIRAP-X](../simulation/potentials/mirap.md#mirap-x) with its equivariant message layers |
| `elements` | sequence of str | `None` | | the elements of the model, by default those of the frames. With `start`, the elements to keep in `mirap.txt`: see [below](#starting-from-another-model) |
| `cutoff_radial` | float64 | 6 | Å | the cutoff of the distances |
| `cutoff_angular` | float64 | 5 | Å | the cutoff of the angles |
| `epochs` | int32 | 100 | | the number of times that every frame is used |
| `batch_size` | int32 | 8 | | the number of frames in a training step |
| `batch_atoms` | int32 | `None` | | the approximate number of atoms in a step, instead of `batch_size` |
| `lr` | float64 | 4e-3, or 3e-4 with `start` | | the learning rate after the first epoch |
| `lr_min` | float64 | 2e-6 | | the learning rate at the end |
| `start` | path | `None` | | a trained model to [start from](#starting-from-another-model), instead of random parameters |
| `max_hours` | float64 | `None` | h | the time limit, counted from the call. The training [stops](#going-on-after-a-stop) before an epoch that would not fit |
| `seed` | int32 | 0 | | seed of the random numbers: they decide which frames are set aside, the first parameters and the order of the frames |
| `settings` | path or dict | `None` | | an [input file of `mirap train`](#an-input-file-of-mirap), or its tables |
| `log` | bool | `True` | | whether to print the log, which has a line for each epoch. `train.log` is written in any case |
| `progress` | callable | `None` | | a function called as `progress(done, total)` with the number of steps |
| `cancel` | `CancelToken` | `None` | | stops the training; the same call continues from the last checkpoint |

### An input file of mirap

The program mirap has more settings than `train_mirap` has parameters. Pass the others
through `settings`, either as the TOML file of a `mirap train` or as a dict with its
tables `"model"` and `"train"`. Give each setting in one place only, there or as a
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

MDAPY ignores keys that only affect how mirap runs, such as `compile` or `device`. If it
cannot follow the value of a key, it raises an error that names the key. All keys are
explained in [mirap's documentation](https://mushroomfire.github.io/mirap/).

### Short distances

A network can only extrapolate to distances shorter than those in its training frames, even with
the ZBL repulsion added to it. If your model is wrong there, first add frames that contain such
distances. Where the data cannot be extended, let ZBL take over:

<!-- skip-test -->
```python
train_mirap("run", frames, preset="M", settings={"model": {"zbl_takeover": "auto"}})
```

Each pair of elements then has a window of distances. Below it, the network sees one fixed
distance whatever the true one is, so that only ZBL still changes. The option is off by default.

| Key of `"model"` | Value |
|---|---|
| `zbl_takeover` | `"auto"` takes the windows from the training frames. Each ends where fewer than 10 pairs of its elements are closer, but not below 0.3 times the sum of their covalent radii. `[x_in, x_out]` is one window for all elements, in units of that sum. `False` turns the takeover off. The option needs `zbl`, which all presets have |
| `zbl_takeover_pairs` | windows in Å for single pairs of elements, such as `{"H-O": [0.6, 0.7]}`, in place of the ones above |
| `zbl_takeover_cap` | with `"auto"`, the largest end of a window between elements that bond, in units of the sum of the covalent radii. The default is 1.0 for up to 20 elements and 0.6 for more |

The windows are written to the log and to `input.toml`, and the log counts the training pairs
closer than the end of their window. The network cannot correct ZBL for those pairs, and the
difference between ZBL and their labels then disturbs the rest of the model. The log therefore warns
if one of your own windows contains 10 or more pairs. In that case, move the window to shorter
distances or use `"auto"`.

MIRAP-X does not support the takeover yet, so `zbl_takeover` with `preset="X"` is an error.

## Results

`train_mirap` returns a `MIRAPTraining`:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `model` | str | | the path of the model file, for [`MIRAP`](../simulation/potentials/mirap.md) and, except for X, `pair_style mirap/kk` of LAMMPS |
| `finished` | bool | | `False` when `max_hours` stopped the training; the same call continues it |
| `errors` | dict | eV per atom, eV/Å, GPa | the errors of the final model for each of `"train"`, `"valid"` and `"test"`: `energy_rmse`, `energy_mae`, `forces_rmse`, `forces_mae`, `stress_rmse`, `stress_mae`. With more than 50 000 training frames, those of `"train"` are computed on 50 000 of them, drawn at random |
| `table` | polars.DataFrame | as `errors` | a row for each epoch, or with the setting `eval_every` for every so many epochs, with `epoch`, `lr`, `loss` and the errors, named like `train_energy_rmse` or `valid_forces_mae` |
| `elements` | tuple of str | | the elements of the model |
| `frames` | dict | | the number of frames of each set |

To see the errors of single frames, use [`predict`](errors.md).

### The folder

| File | Contents |
|---|---|
| `mirap.txt` | the model of the last checkpoint, and at the end the final one |
| `training.npz` | the last checkpoint: everything needed to continue, or to start another training from this model |
| `loss.out` | the rows of `table` in the units of mirap: meV per atom, meV/Å, GPa |
| `train.log` | the log, also with `log=False` |
| `input.toml` | all settings, as an input file of `mirap train` |
| `result.json` | how the training ended, and the errors of the final model |

## Starting from another model

When you have only a few frames, or already have a model of a similar material, you can
continue the training of that model on your own frames. This is called fine-tuning. Pass as
`start` the `training.npz` of an earlier training, or one of the released models of mirap,
which [version 1.1 of
MIRAP_models](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1) has in the
same form:

<!-- skip-test -->
```python
# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.1/mirap-m-omat.npz
train_mirap("cu-ni", "cu_ni.xyz", start="mirap-m-omat.npz", epochs=30)
train_mirap("cu-ni-2", "more.xyz", start="cu-ni/training.npz", epochs=30)
```

The new model has the size, the cutoffs and the other settings of `start`; it is an error
to give a different value for one of them. It also begins with the parameters of `start`
and the scaling of its features. The optimizer and the learning rate begin anew, the
latter at 3e-4 unless you give `lr`.

You cannot start from a `mirap.txt`, because its tables do not contain the parameters. If
you trained a model with mirap itself, convert it with mirap 1.2.0 or newer:

```bash
mirap export model.pt --training model.npz
```

You can also start from a model with a [ZBL takeover](#short-distances), such as the released
ones of MPtrj and SPICE. Converting such a model needs a mirap newer than 1.2.0. The model keeps its
windows. They cannot be changed, and a model without them cannot be given any.

mirap's own MIRAP-X models still have to be fine-tuned with mirap. A MIRAP-X model that
`train_mirap` trained can be fine-tuned here, from its `training.npz`.

A few points decide whether fine-tuning works:

- **Compare it with training from scratch.** Fine-tuning is not always better. With a few
  hundred frames the forces may improve while the energies get worse, so test both models on
  frames that neither has seen.
- **Watch for overfitting.** With a few hundred frames, look at the force errors in the log.
  If the error of `valid` rises while that of `train` still falls, train again with fewer
  `epochs`.
- **Add old frames if the model should keep what it knew.** Trained on new frames only, it
  gets worse everywhere else. Put frames of the old kind into the same list, without
  `energy` if they come from other DFT settings. Then pass new frames as `valid`, because
  a share of `train` would contain old ones too.
- **Check the reference energies.** Labels from different DFT settings differ mostly by a
  constant energy per element, so MDAPY fits the reference energies to your frames before
  the first step and lists the changes in the log. The log warns of elements that occur in
  fewer than 10 frames, and says when the frames cannot separate the elements, for example
  because all have the same composition.
- **Keep the right elements.** `mirap.txt` contains only the elements of your frames, so
  [`MIRAP`](../simulation/potentials/mirap.md) refuses all others. This protects you:
  their energies would still follow the old labels while the rest of the model has
  changed. You can keep more with `elements`, and get a warning. `training.npz` always has
  all the elements of `start`, for later trainings.

To continue a fine-tuning that stopped, repeat the same call, `start` included. To train the
result further on other frames, use another folder, as in the second call above.

## Going on after a stop

A training that was stopped, for example by the time limit of a cluster, does not start
again from zero. Repeat the same call, or submit the same job again: it continues from the
last checkpoint, which is written after every epoch. If the training had already ended, the
call returns the result at once.

On a cluster, set `max_hours` so that the training stops by itself before the epoch that
would no longer fit. It counts from the call, including the time to read the frames, and at least one epoch is
always run. The last fit of the reference energies and the final errors come after this
time and take about as long as an epoch, so make `max_hours` at least two epochs shorter
than the limit of the job.

A folder belongs to one training. If you change the frames, `start` or any setting, also the
number of epochs, the call raises an error; only `max_hours` and `log` may change.

Stopping does not change the result. With the same build of MDAPY and the same type of GPU,
the same input gives the same model to the last bit, for the sizes S, M, L and XL. With
another type of GPU, or another version of MDAPY or CUDA, the models differ slightly. Two
equal trainings of X always differ slightly, because the threads of the GPU add up shared
sums in a changing order, and the rounding depends on this order.

## Memory

The GPU memory depends on the size of the model, the number of atoms in a step and how many
neighbors they have. For a training over the periodic table, with steps of 30 000 atoms and
about 50 neighbors each within 6 Å, it is

| Size | GPU memory |
|---|---:|
| S | 1.2 GiB |
| M | 2.1 GiB |
| L | 3 GiB |
| XL | 4 GiB |

If a step does not fit, make `batch_size` or `batch_atoms` smaller.

X needs far more. A training on metals, with steps of 32 frames and 2000 atoms on average,
took 14 GiB. MDAPY keeps as many intermediate values as the free memory holds and computes
the others again, so a smaller GPU can train the same model in more time. If other programs
share the GPU, lower the share that MDAPY keeps with the environment variable
`MDAPY_MIRAP_KEEP`, from 0 to 1.

The frames themselves stay in the memory of the computer, together with the vectors to all
neighbors within `cutoff_radial`. Each vector takes 16 bytes, so a million atoms with 50
neighbors need about 0.8 GB.

## What is not there yet

[mirap](https://mushroomfire.github.io/mirap/) can do all of the following, and MDAPY not
yet:

- training on several GPUs;
- other models: several message layers in XL, other numbers of channels, degrees or heads in
  X, magnetic models, models with charges, and X with `zbl_takeover`.

## Errors

| Error | When |
|---|---|
| `RuntimeError` | cuBLAS is missing. Install it with `pip install "mdapy[cuda12-vendor]"` |
| `InvalidParameter` | there is no GPU, or MDAPY has no [GPU part](../getting-started/installation.md#on-a-gpu) |
| | a setting is not valid, or only mirap has it |
| | no frame has a label |
| | the folder contains a training with other frames or settings |
| | `start` is not a model to start from, has other settings than those given, or lacks an element of the frames |
| `CalculationFailed` | the loss is no longer finite. Check the labels, or lower `lr` |
| `Cancelled` | `cancel` was set |
| `MemoryError` | a step does not fit in the GPU memory; the message says how much was asked for and how much is free. Make `batch_size` or `batch_atoms` smaller |

!!! quote "Please cite"
    MIRAP: [Wu et al. (2026)](../reference/references.md#wu2026mirap).
