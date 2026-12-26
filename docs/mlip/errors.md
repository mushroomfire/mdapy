# Errors of a model

How well does a model reproduce the energies and forces it should have learned? `predict`
computes them for a list of frames and compares them with the labels, for example those from
DFT. You get the root mean square errors over all frames, a table with the errors of each
frame, and the frames with the largest errors.

The model can be any MDAPY calculator, such as [MIRAP](../simulation/potentials/mirap.md) or
[EAM](../simulation/potentials/eam.md), or an ASE calculator through
[`from_ase_calculator`](../simulation/potentials/ase-calculators.md). To keep this example
quick, an EAM potential computes the labels:

<!-- files: ../examples/crconi -->
```python
import numpy as np
from mdapy.calculators import EAM, MIRAP
from mdapy.io import read, write
from mdapy.mlip import predict
from mdapy.visualization import plot

# thirty frames of the CrCoNi alloy, shaken more and more, labeled by the
# EAM of Zhou as a training set would be by DFT
eam = EAM.zhou(["Cr", "Co", "Ni"])
sqs = read("SQS.xyz")  # 108 atoms
rng = np.random.default_rng(0)
shaking = np.linspace(0.02, 0.2, 30)
frames = []
for amplitude in shaking:
    shaken = sqs.with_columns(
        positions=sqs["positions"] + rng.normal(0, amplitude, (len(sqs), 3))
    )
    label = eam.compute(shaken, ("energy", "forces", "virial"))
    frames.append(
        shaken.with_columns(forces=label.forces).with_info(
            energy=label.energy, virial=label.virial
        )
    )

# a MIRAP model of CrCoNi, trained on DFT, against those labels
result = predict(frames, MIRAP("mirap.txt.xz"))
result.rmse()  # {"energy": eV/atom, "forces": eV/Å, "virial": eV/atom}
table = result.table()  # the errors of each frame
worst = result.worst(5)  # the five frames of the largest force errors
write("worst.xyz", [frames[k] for k in worst])

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    plot.parity(
        result.forces[:, 0].ravel(),
        result.forces[:, 1].ravel(),
        ax=left,
        label="forces",
        unit="eV/Å",
    )
    right.plot(shaking, table["force_rmse"], "o")
    right.set_xlabel("shaking (Å)")
    right.set_ylabel("force error of the frame (eV/Å)")
    plot.save(fig, "images/errors", formats=("png",))
```

![Forces of a MIRAP model against labels of an EAM](images/errors.png)

*Left: each force component of all atoms in the thirty frames, predicted by MIRAP and as
labeled by the EAM. Right: root mean square force error of each frame against the size of
the displacements. The errors are large because this model learned from DFT and not from the
EAM, and they grow with the displacements, above all where two atoms come very close.
`worst` picks the frames with the largest errors, here mostly those at the right end.*

Look at the worst frames first. Either the model has not learned such structures, or [the
labels are wrong](checks.md).

With a NEP model, `predict` works on many frames at the same time, one on each
[thread](../structures/parallelism.md). With a MIRAP model on the GPU (`device="cuda"`) it
computes many frames at once there, in the precision of the calculator, and the numbers
agree with those of `compute` to rounding. In all other cases it takes one frame after the
other: with other models, with MIRAP on the processor, with magnetic models and MIRAP-X, and
for frames of more than 512 atoms. The [committee](uncertainty.md) works in the same way.

## Output files of GPUMD and torchnep

GPUMD writes the labels and the predictions to files when it trains a NEP model, and
torchnep does so when it trains or predicts. `read_gpumd` reads these files and does not
compute anything:

<!-- skip-test -->
```python
from mdapy.mlip import read_gpumd

result = read_gpumd("nep_folder")  # energy_train.out, force_train.out, ...
result.rmse()
test = read_gpumd("nep_folder", "test")  # with test.xyz

# torchnep: predict_dataset("nep.txt", "data/all.xyz", "predicted")
other = read_gpumd("predicted", xyz="data/all.xyz")
```

## Parameters

| Function | Parameters |
|---|---|
| `predict(frames, calculator)` | `frames`: the frames with their labels, which are the info `energy` and `virial` (eV) and the column `forces` (eV/Å), as in extended XYZ training sets. `calculator`: the model |
| `read_gpumd(directory, kind="train", *, xyz=None)` | `directory`: the folder with `energy_train.out`, `force_train.out` and `virial_train.out`. `kind`: `"test"` reads the files of the test set instead. `xyz`: the extended XYZ file of the frames, from which MDAPY takes their numbers of atoms, by default `train.xyz` (or `test.xyz`) in the folder |
| `Predictions.worst(count, *, by="force_rmse")` | `count`: how many frames. `by`: the column of `table()` that ranks them, which is `energy_error` (by its absolute value), `force_rmse`, `force_max_error` or `virial_rmse` |

## Results

`predict` and `read_gpumd` return a `Predictions`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `atoms` | (F,) int64 | | the number of atoms of each frame |
| `energy` | (F, 2) float64 | eV/atom | the label and the prediction of each frame. The label is NaN if the frame has none |
| `forces` | (A, 2, 3) float64 | eV/Å | the label and the prediction of the force on each atom, for all frames one after the other. The label is NaN if the frame has none |
| `virial` | (F, 2, 3, 3) float64 | eV/atom | the label and the prediction of the virial of each frame. Either is NaN where it is missing, for example with a model that does not compute virials |
| `frame_of_atom` | (A,) int64 | | the number of the frame to which each atom of `forces` belongs |

Its methods summarize the errors:

- `rmse()` returns a dict with the root mean square errors over all frames with labels:
  `energy` in eV/atom, `forces` in eV/Å over the force components, and `virial` in eV/atom
  over its six independent components, as GPUMD and the training of MIRAP count them. If a
  prediction is not a finite number, the error is infinite.
- `table()` returns a [polars](https://pola.rs) DataFrame with one row for each frame. Its
  columns are `frame`, `atoms`, `energy` (the label per atom), `energy_error`, `force_rmse`,
  `force_max_error` (the largest error of a component) and `virial_rmse`.
- `worst(count)` returns the numbers of the frames with the largest errors, the largest
  first. Frames whose prediction is not finite come before all others.

**Energies from different sources.** The energies of two potentials, or of DFT codes with
other reference energies, differ mainly by a constant for each atom of an element. The mean
energy error then tells you nothing about the model, and neither does the `energy` of
`rmse()`, which contains this constant. Compare the errors of the forces, and how much the
energy errors scatter among frames of the same composition.

## Errors

- `predict` raises `InvalidParameter` when there are no frames. It passes on the errors of
  the model for frames that the model cannot compute.
- `read_gpumd` raises `InvalidParameter` when `kind` is neither `"train"` nor `"test"`, a
  file cannot be read or has another number of columns, or the files do not belong to the
  frames of the XYZ file.
- `worst` raises `InvalidParameter` when `by` is not one of the four columns above.

## See also

- [Uncertainty and novelty](uncertainty.md) finds frames that a model has not learned,
  without labels.
- [Validation](validation.md) checks the properties that a model gives, not only its
  energies and forces.
- [Choosing frames](selection.md) picks new frames for a training set.
