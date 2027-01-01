# Machine-learned potentials

Read this before using, training or testing one.

## Use

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP, NEP

potential = MIRAP("mirap-m-omat.txt.xz")  # a universal model of 89 elements
potential = NEP("nep.txt", device="cuda")  # a model of GPUMD, on the GPU
potential.elements, potential.cutoff
```

MDAPY ships no model files. Universal MIRAP models are downloaded from
`https://github.com/mushroomfire/MIRAP_models/releases`: `simulation/potentials/mirap.md`.
A universal model is a good start and still needs a check against DFT for the property at hand.

## Frames and labels

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.io import read_trajectory, write
from mdapy.mlip import check_frames, perturb, predict

teacher = EAM.zhou(["Cu"])  # in the place of a DFT
cell = build_crystal("fcc", 3.615, elements="Cu", repeat=(2, 2, 2))
frames = perturb(cell, 20, displacement=0.05, strain=0.03, seed=1)
labelled = [
    teacher.compute(frame, ("energy", "forces", "virial")).attach(frame)
    for frame in frames
]
table = check_frames(labelled)  # overlaps, net forces, labels left out
assert not table["too_close"].any() and table["has_virial"].all()
write("train.xyz", labelled)

with read_trajectory("train.xyz") as reference:
    errors = predict(list(reference), teacher)
errors.rmse()  # {"energy": eV/atom, "forces": eV/Å, "virial": eV/atom}
```

- A labelled frame has the info `energy` in eV and `virial` (3, 3) in eV, and the column
  `forces` in eV/Å. The virial of MDAPY is −volume × stress, with stress positive in tension.
  Labels from elsewhere may have the other sign: check one compressed cell.
- All labels come from the same DFT settings. One set with two cutoffs or functionals teaches
  the model their difference.
- Shaken crystals alone do not make a potential: add what the simulation will meet, such as
  liquids, surfaces, defects, other volumes. `mlip/index.md` shows the loop,
  `mlip/active-learning.md` lets it run by itself.

## Train and test

`mdapy.mlip.train_mirap("folder", "train.xyz", valid=0.1)` trains on a GPU, NVIDIA or
AMD, with the GPU part of MDAPY; the result has `.model`, the file for `MIRAP(...)`, and `.errors`. See `mlip/training.md`.

- A model that is wrong at short distances needs frames that have them. Only where the data cannot be
  extended: `settings={"model": {"zbl_takeover": "auto"}}`, with `preset` given.
- Test on frames that are not in the training set nor cut from the same trajectory.
- A small force error does not prove a potential. Compute lattice constant, elastic constants,
  defect energies and phonons against the DFT, `mdapy.mlip.Validation` does it, and run
  dynamics at the highest temperature of interest.
- Outside its training data a model gives numbers without a warning. `committee`, `novelty`, and
  `ActiveSet` for a MIRAP model and its training frames: `mlip/uncertainty.md`.

## Choosing and covering frames

| What | Function (`mdapy.mlip`) | Page |
|---|---|---|
| new structures without a model or DFT | `generate_structures`, giving `GeneratedStructures` | `mlip/generation.md` |
| atomic descriptors | `SOAP`, `QUESTS`, `structure_descriptors` | `mlip/soap.md`, `mlip/coverage.md` |
| how much a set covers | `entropy`, `information_gain` | `mlip/coverage.md` |
| pick frames to label | `farthest_point_sampling`, `principal_components` | `mlip/selection.md` |
| errors of a NEP model from the output of GPUMD | `read_gpumd`, giving `Predictions` | `mlip/errors.md` |
| loop on a cluster | `ActiveLearning`, `Slurm` | `mlip/active-learning.md` |
| extrapolation grades of frames | `ActiveSet`, giving `Grades` | `mlip/uncertainty.md` |

`mlip.Validation` compares, for each model, the quantities of `mdapy.mlip.checks`: `frames`,
`equation_of_state`, `elastic`, `phonons`, `quasi_harmonic`, `vacancy`, `vacancy_migration`,
`interstitial`, `surface`, `stacking_fault`, `grain_boundary`, `formation`, `swap`,
`phase_order`, `compression`, `approach`, `dynamics`, `melting_point`, `hugoniot`; `Check` and
`Quantity` make your own (`mlip/validation.md`). The sets `METALS`, `ALLOYS`, `SEMICONDUCTORS`
list usual checks.
