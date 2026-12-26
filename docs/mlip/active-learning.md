# Active learning

`ActiveLearning` improves a [MIRAP](../simulation/potentials/mirap.md) potential in rounds:
it labels frames, trains a model with [`train_mirap`](training.md) on an NVIDIA GPU, runs
molecular dynamics with that model, and labels frames of these runs next. It takes a script
of functions that would be written anyway, in this process or as jobs of a cluster, and goes
on where it was stopped. No other program is needed; that of [mirap](#training-with-mirap)
can train in its place. For a set that is made once, without a model, see
[Generated structures](generation.md); to choose from frames that are there, see
[Choosing frames](selection.md).

A potential for aluminium, with the labels of MDAPY's [DFT](../dft/dft.md):

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT, MIRAP
from mdapy.mlip import ActiveLearning, generate_structures
from mdapy.simulation import MolecularDynamics

box = build_crystal("fcc", 4.04, elements="Al", repeat=3)  # 108 atoms


def label():  # what computes the labels
    return DFT(600.0, pseudopotentials={"Al": "Al.upf"}, kspacing=0.15)


def explore(model, start):  # the frames of a run with a model
    state = start.info
    with MolecularDynamics(start, MIRAP(model, device="cuda"), timestep=0.002) as md:
        md.velocities(state["temperature"], seed=state["seed"])
        yield from md.iterate(
            50_000,
            save_every=500,
            ensemble="npt",
            temperature=state["temperature"],
            pressure=0.0,
        )


loop = ActiveLearning(
    "al",  # the folder that holds everything
    initial=lambda: (
        generate_structures("Al", 200, volume=(8.3, 33.2), seed=0).structures
    ),
    starts=[box.with_info(temperature=t) for t in (300, 600, 900, 1500)],
    explore=explore,
    label=label,
    train={"model": {"preset": "M", "mole_experts": False}},
)
loop.run()
print(loop.table)  # the errors of each round
potential = MIRAP(loop.model())  # the last model
```

`train` holds the [`settings`](training.md#an-input-file-of-mirap) of `train_mirap`: a dict of
the tables `"model"` and `"train"`, or a TOML file with them, such as the input of a `mirap train`.
Without it the loop trains the size M with the defaults. Set `mole_experts` to `False` for one
element or a few: every size of MIRAP otherwise has 8 experts for different compositions.
Everything else that `train_mirap` takes goes there too:

<!-- skip-test -->
```python
train = {
    "model": {
        "preset": "M",  # to be given when there is a table "model"
        "cutoff_radial": 6.0,
        "cutoff_angular": 5.0,
        "mole_experts": False,
    },
    "train": {"valid_ratio": 0.1, "batch_size": 16, "stage2_start": 0.67},
}
```

The training set and the number of epochs are the loop's. A tenth of the frames is held out for
the validation errors unless `valid_ratio` or `valid_xyz` says otherwise.

## What a round does

1. **Label.** `label` gives a calculator, which computes energy, forces and virial of each new
   frame. A label that fails, such as a field that does not converge, is left out and counted;
   for magnetic cells give the calculator [`rescue=True`](../dft/scf.md#rescuing-a-field).
2. **Train.** A new model on all labelled frames, for the same number of optimizer `steps`
   in each round: `epochs` follows from the frames that are not held out.
3. **Explore.** `explore` runs from each of `starts`. A run ends early, and is counted as
   broken, when two atoms come closer than `closest` allows, when the atoms are hotter than
   `hottest`, when the volume per atom leaves half to twice that of its start, or when MDAPY
   raises an error, as for a force that is not
   finite. Its frames before that are kept. They are looked at as they are saved: what goes
   wrong between two saved frames is seen at the second. Raise `hottest` for shocked or
   laser-heated matter. To end a run for another reason, let
   `explore` return.
4. **Choose.** Up to `labels` of these frames are drawn at random. With
   [mirap](#training-with-mirap) a share of them can be chosen by their extrapolation grade.
5. **Measure.** The chosen frames are labelled, and the errors of the model on them, which it
   was not trained on, go into the [table](#the-table). They join the training set of
   the next round.

The loop ends when the errors on the random frames plus their standard error are within
`target` in two rounds in a row, in which no run was broken; when
no frame is new; or after `rounds`. It says which. Run again with a larger `rounds` or another
`target`, the same script goes on.

The first frames matter: a model trained on a handful can hold the atoms in a wrong state for a
whole run, at a usual distance and temperature, and such frames would be labelled. Give
`initial` some hundred frames that cover the volumes and the disorder of the runs, and look at
`chosen.csv` and at the largest forces of the new labels after the first round.

## On a cluster

With `slurm=` each step becomes jobs, and the process of the script only submits them and
waits. A test set, energies of free atoms and a target:

<!-- skip-test -->
```python
import numpy as np

from mdapy.mlip import Slurm, perturb


def cells(seed):  # fcc from 85 to 120 % of the volume, and generated cells
    fcc, frames = build_crystal("fcc", 4.04, elements="Al", repeat=2), []
    for k, v in enumerate(np.linspace(0.85, 1.20, 15)):
        cell = fcc.with_box(fcc.box.matrix * v ** (1 / 3), scale_positions=True)
        frames += perturb(cell, 10, displacement=0.1, strain=0.03, seed=100 * seed + k)
    made = generate_structures("Al", 200, volume=(8.3, 33.2), seed=seed)
    return [*frames, *made.structures]


loop = ActiveLearning(
    "al",
    initial=lambda: cells(0),
    test=lambda: cells(1)[::4],
    starts=[box.with_info(temperature=t) for t in (300, 600, 900, 1500)],
    explore=explore,
    label=label,
    train={"model": {"preset": "M", "mole_experts": False}},
    atom_energies={"Al": -59.64},  # of the free atom, with the same pseudopotential
    target={"energy": 0.003, "forces": 0.05},  # eV per atom, eV/Å
    slurm=Slurm(explore="gpu.sh", label="gpu.sh", train="gpu.sh", tasks=4),
)
loop.run()
print(loop.table)
```

`gpu.sh` is a job script as you write it for your cluster, with the line
`{command}` where the work goes. The runs, the labels and the training may have a script each:

```bash
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4 --mem=30G --time=04:00:00
source /path/to/envs/mdapy/bin/activate
{command}
```

Start the script where `sbatch` works, in the folder of its files, and leave it running, such
as in `tmux`, or in a long job on a processor. It asks `squeue` every `poll` seconds
and needs neither a GPU nor much of a processor, but for the errors of a round, which it
computes itself. It may be killed at any time and started again.

- **Every job runs this script again**, up to `run()`, which does the part of the job and
  ends the process there. What stands above `run()` is executed in every job: keep long
  calculations inside `initial` and `test`, which run once. What follows `run()`, as
  `print(loop.table)`, is not reached in a job.
- `tasks` jobs share the labels, or the runs, of a round as one array. A result is kept as
  soon as it is there, so a job at its time limit loses only what it was at. What a job left
  undone, through a time limit, a node or preemption, goes into the next one.
- A training is one job with one GPU. It goes on from its checkpoint, written after every epoch,
  in the next job, so its time limit may be shorter than the training, but not than an epoch.
- Choose the time limit of the jobs well above the time of one run and of one label: either
  starts from its beginning in the next job, is [given up](#errors) after three, and a run
  gives none of its frames before it ends.
- The loop looks only at jobs whose names it made, `mdapy-` with a number of its folder, and
  cancels none. To stop a loop, end the process and cancel its jobs with `scancel`.
- Where a process may not live for days, call `loop.step()` in place of `run()`, from a
  short job or `cron`: it takes in what the jobs have done, submits the next and returns.

### The rounds of aluminium

This script, but for the training, which was that of [mirap](#training-with-mirap) with
`max_grade=10`, reached its target after three rounds, in 10 hours with the waiting for the queue.
It was killed twice on the way and started again, the second time with `labels=20`, to spend less
on the last round:

| Round | Training frames | New labels | Energy, random (meV per atom) | Forces, random (eV/Å) | Forces, 1500 K (eV/Å) |
|---:|---:|---:|---:|---:|---:|
| 0 | 350 | 60 | 2.4 ± 0.6 | 0.051 ± 0.019 | 0.089 |
| 1 | 410 | 60 | 0.7 ± 0.1 | 0.020 ± 0.006 | 0.042 |
| 2 | 470 | 20 | 0.5 ± 0.1 | 0.027 ± 0.008 | 0.038 |

No label failed, and no run was broken or went beyond `max_grade`. The first 60 labels more
than halve the errors; the next 60 change little. The error of all random frames even rises in the last round,
though that of no run does by more than 3 %: 9 of its 20 frames happen to come from the
liquid at 1500 K, where the forces are largest, against 8 of 60 in the round before.

The picture is made from the files of the loop:

<!-- skip-test -->
```python
from pathlib import Path

import polars as pl

from mdapy.visualization import plot

temperature = pl.DataFrame({"run": [0, 1, 2, 3], "T": [300, 600, 900, 1500]})
colors = ["#86b6ef", "#2a78d6", "#104281"]  # a round each, light to dark
rms = (pl.col("force_rmse") ** 2).mean().sqrt()

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    for k, file in enumerate(sorted(Path("al").glob("round-*/chosen.csv"))):
        frames = pl.read_csv(file).join(temperature, on="run")
        runs = frames.group_by("T").agg(rms).sort("T")
        left.plot(
            runs["T"], runs["force_rmse"], "o-", color=colors[k], label=f"round {k}"
        )
        right.plot(frames["grade"], frames["force_rmse"], "o", color=colors[k])
    left.set(xlabel="temperature of the run (K)", ylabel="force error (eV/Å)")
    right.set(xlabel="extrapolation grade", ylabel="force error of a frame (eV/Å)")
    left.set_ylim(0, None)
    right.set_ylim(0, None)
    left.legend()
    plot.save(fig, "images/active-learning", formats=("png",))
```

![Force errors of the three rounds against the temperature of the run and against the grade](images/active-learning.png)

*Left: the force error of each model on the random frames of its own runs. Right: the same
frames one by one. In round 0 the frames of the liquid lie above grade 1 and have the largest
errors; once such frames are in the training set, all lie below 1, and there the
grade says little about the error.*

**The test set did not get better**, and shows what the loop does not learn. The errors of its
38 cells of fcc and of its 50 generated cells, 43 of them dense and 7 with vacuum around them
(energy in meV per atom, forces in eV/Å):

| Round | fcc cells | Dense generated cells | With vacuum |
|---:|---:|---:|---:|
| 0 | 0.8, 0.006 | 28, 0.21 | 161, 0.47 |
| 1 | 1.1, 0.007 | 28, 0.22 | 160, 0.50 |
| 2 | 1.3, 0.007 | 29, 0.22 | 183, 0.57 |

The generated cells are of any packing, with 8.3 to 33.2 Å³ per atom, and with vacuum
they are slabs or clusters; the energy error of the last column is mostly that of one cluster of three atoms. Runs
at zero pressure from fcc never visit such states, so no round adds frames like them. This
model is one for fcc aluminium and its liquid near zero pressure; for shocks, surfaces or other phases,
let runs start there as well.

**Longer training did not help either.** The last model trained again on the same frames, with twice
the steps: 0.7 meV per atom and 0.030 eV/Å on the 20 random frames instead of 0.5 and
0.027, and 58 meV per atom and 0.127 eV/Å on the whole test set instead of 55 and 0.133. One
training of each does not tell such differences from chance, but 20,000 steps are enough here.

The jobs of the loop took 19.0 GPU-hours on V100 GPUs: 3.9 for the 438 labels of the first frames and the test
set, of 2 to 32 atoms, 13.9 for the 140 labels of 108 atoms, 0.8 for the three trainings,
and 0.3 for the twelve runs, the grades and the start. As the labels cost nearly everything, small
cells in `starts` save the most.

## Parameters

`ActiveLearning(folder, *, ...)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `folder` | str or path | | | the folder of the loop, made if it is not there |
| `initial` | function | | | gives the frames of the first training; called once |
| `starts` | sequence of `System` | | | the structures the runs start from, one run each in every round; what `explore` needs to know, such as a temperature, is in their `info` |
| `explore` | function | | | `explore(model, start)` gives the frames of a run, normally as a generator; `model` is the path of the model file, and the `info` of `start` also holds `round`, `run` and `seed`, a positive number that no other run has |
| `label` | function | | | gives the calculator of the labels; a function because a DFT cannot be made where there is no GPU |
| `train` | dict, str or path | `None` | | the `settings` of [`train_mirap`](training.md#an-input-file-of-mirap), without `train_xyz` and `epochs`; by default those of its own. With `mirap` its [input file](#training-with-mirap) |
| `test` | function | `None` | | gives frames that are labelled but never trained on; called once |
| `labels` | int32 | 60 | | the most frames to label in a round |
| `random` | float64 | 1 | | the share of them drawn at random; the others are [chosen by their grade](#the-choice-of-frames), which needs `mirap` |
| `closest` | float64 | 0.5 | | two atoms closer than this fraction of the sum of their covalent radii end a run, as in [`check_frames`](checks.md) |
| `hottest` | float64 | 10000 | K | atoms hotter than this end a run, by the `velocities` of its frames where they have them |
| `max_grade` | float64 | `None`; 10 with `mirap` | | a run gives no frames after its first of a higher grade, which needs `mirap`; `None`, only with `random=1`, for a [loop without grades](#without-grades) |
| `target` | dict | `None` | eV per atom, eV/Å | the errors of `"energy"` and `"forces"`, or one of them, at which the loop ends; it needs two `starts` or more, whose runs tell how certain the errors are |
| `rounds` | int32 | 10 | | the most rounds |
| `steps` | int32 | 20000 | | the optimizer steps of each training |
| `atom_energies` | dict | `None` | eV | an energy of each element that is taken off the labels in the training set; the labels in the folder stay as computed |
| `weight` | function | `None` | | `weight(frame)` gives the weight of a labelled frame in the training, up to 100; 1 for each by default |
| `mirap` | str | `None` | | the command mirap, such as its path in another environment, to [train with it](#training-with-mirap) |
| `slurm` | `Slurm` | `None` | | the job scripts; without it everything runs in this process, one after the other |

`Slurm(*, ...)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `explore` | str or path | `"gpu.sh"` | | the job script of the runs, and of `initial` and `test` |
| `label` | str or path | `"gpu.sh"` | | the job script of the labels |
| `train` | str or path | `"gpu.sh"` | | the job script of the training, and of the grades |
| `tasks` | int32 or dict | 1 | | how many jobs share the runs or labels of a round, or a dict of it for `"explore"` and `"label"` |
| `poll` | float64 | 300 | s | the time between two looks at the queue |

## Results

| Name | Type | Meaning |
|---|---|---|
| `run()` | | runs the loop to its end, or goes on with it |
| `step()` | bool | does the next step; whether the loop has ended |
| `table` | polars.DataFrame | the rounds that have ended, [below](#the-table) |
| `rounds_done` | int32 | how many they are |
| `model(round=-1)` | str | the model file of a round, by default the last trained |
| `frames(round=None)` | list of `System` | the labelled frames without those of `test`: all, or those the model of a round was trained on; `kind` in their `info` is `"initial"`, `"random"` or `"grade"` |

What a property makes of the rounds needs no more than a loop over them, such as
`[vacancy_formation_energy(box, MIRAP(loop.model(k))) for k in range(loop.rounds_done)]`.

### The table

| Column | Unit | Meaning |
|---|---|---|
| `round` | | the round, from 0 |
| `frames`, `atoms` | | of the training set |
| `random_energy`, `random_forces` | eV per atom, eV/Å | root mean square errors on the random frames |
| `random_energy_error`, `random_forces_error` | eV per atom, eV/Å | their standard errors |
| `chosen_energy`, `chosen_forces` | eV per atom, eV/Å | the errors on the frames chosen by grade, with `random` below 1 |
| `test_energy`, `test_forces` | eV per atom, eV/Å | the errors on the frames of `test` |
| `rank` | | the rank correlation of the grade and the force error of the new frames |
| `runs`, `broken` | | the runs, and those that ended early |
| `beyond` | | the runs that went above `max_grade` |
| `cut` | | the share of all saved frames that came after such a frame, from which nothing is chosen |
| `labels`, `failed` | | the new frames with labels, and those whose label failed |

The **random** frames measure the model: they are a fair sample of the runs up to where
these were cut, not of whole runs. While `beyond` and `broken` are not zero, the errors say
nothing about what came after. The start of a run is not among them. The **chosen** frames were
taken because the model was unsure of them, so their errors are larger. As the frames of
one run resemble each other, the standard error counts runs, not frames; with few runs it is
too small, by about a tenth with 15 and a quarter with 5.

These errors hold for the states that `explore` visits and for no others. Signs that a
loop learns the wrong thing are random errors no smaller than the chosen ones, a `rank` near
zero, and errors on the test set that stand still while the random ones fall. The last word
is that of properties computed with the same DFT, as in
[A potential from MDAPY's DFT](../examples/dft-potential.md).

### The folder

```text
al/
  initial.xyz  test.xyz  settings.json  calculator.json  loop.log
  round-000/
    to-label.xyz         the frames to label
    labels/00017.xyz     a file for each label, or 00017.failed with the reason
    train/               train.xyz, train.json with the settings, and the folder of train_mirap;
                         the file trained tells that mirap.txt is the final model
    runs/0007.xyz        the frames of a run, and 0007.json with why it ended
    grade/               which frames were chosen, and with mirap their grades
    chosen.csv           the chosen frames: grade, run, closest pair, volume, errors
    errors.json          the row of the table
    jobs/                the job scripts as submitted, and what the jobs printed
  round-001/ ...
```

A file that is there is whole and is not computed again; to repeat something, delete its
file and those that followed from it. `starts`, `explore`, `labels`, `random`, `max_grade`, `target`,
`rounds` and `train` may be changed between two starts of the script and hold from the
next step on; a training that has written its first checkpoint keeps its settings, unless you delete its folder
`train`. The calculator, `atom_energies` and what trains, `train_mirap` or mirap, may not. All columns and `info` of the
labelled frames are kept in the training sets, such as magnetic moments.

## Training with mirap

With `mirap=`, the command of the program [mirap](https://github.com/mushroomfire/mirap)
(`pip install pymirap`) or its path in another environment, that program trains. Take it for
what `train_mirap` [does not have yet](training.md#what-is-not-there-yet), such as magnetic
models, for the tuning of a universal model, which the loop leaves to mirap, and for
extrapolation grades. `train` is then its input
file, without `train_xyz`, `epochs`, `resume` and `out_dir`, which the loop writes:

```toml
[model]
preset = "M"
type_names = ["Al"]
cutoff_radial = 6.0
cutoff_angular = 5.0
mole_experts = false

[train]
valid_ratio = 0.1
batch_size = 16
lr = 1e-3
lr_min = 1e-6
stage2_start = 0.67
compile = true
```

<!-- skip-test -->
```python
loop = ActiveLearning(
    "al-mirap",
    initial=lambda: cells(0),
    starts=[box.with_info(temperature=t) for t in (300, 600, 900, 1500)],
    explore=explore,
    label=label,
    train="input.toml",
    mirap="/path/to/envs/mirap/bin/mirap",
    slurm=Slurm(explore="gpu.sh", label="gpu.sh", train="mirap.sh", tasks=4),
)
```

`mirap.sh` is a job script that activates the environment of mirap, which need not have MDAPY.
Any other key of mirap passes through. To tune a universal model rather than train a new
one, give `init_from = "mirap-m-omat.pt"` in `[train]` and no table `[model]`: each round
then starts from that model.

After the runs, mirap grades their frames, in a job of its own. A run gives frames up to and
including its first above `max_grade`, by default 10: beyond it the model may drive the atoms to
states that no real material visits. The share `random` of the `labels` is drawn from these
frames whatever their grade; the others are taken from the highest grade down, each only if it is
still new after those taken before it. When fewer are new, fewer are labelled. A `target`
then also asks that no run went beyond `max_grade`.

## The choice of frames

mirap's extrapolation grade writes the environment of an atom in the basis of a set of
environments of the training set, chosen to span the largest volume, separately for each
element: up to 1 it lies among them, above 1 outside, and infinite for an element without training atoms
([Podryabinkin and Shapeev, 2017](../reference/references.md#podryabinkin2017);
[Lysogorskiy et al., 2023](../reference/references.md#lysogorskiy2023)). The grade of a frame is
that of its worst atom. It tells new environments; it does not tell a wrong energy of a
known one. Its scale depends on the model and its training, so that no `max_grade` fits all:
`loop.log` lists the errors of each round by grade, and `chosen.csv` those of each frame.
Raise the limit when the frames just above it still have small errors, and lower it when
frames below it are far off.

**Random or by grade.** With `random=0.25` three quarters of the frames are chosen by their
grade. It did not make a better model than frames drawn at random where we compared them:
liquids and glasses of Al-Zr-Cu with labels of an [EAM potential](../simulation/potentials/eam.md),
five rounds of up to 40 labels, five loops of each kind that share the first model, tier S, errors on 300 other cells:

| Frames | Forces (eV/Å) | Energy (meV per atom) |
|---|---:|---:|
| before the first round | 0.0607 ± 0.0011 | 16.5 ± 3.4 |
| at random | 0.0242 ± 0.0005 | 8.1 ± 1.7 |
| three quarters by grade | 0.0242 ± 0.0004 | 8.4 ± 2.0 |

So all are drawn at random by default, which also measures the errors on more frames. But the
energy surface of an EAM potential is much simpler than that of DFT, so this comparison may not
show what a better choice gives with DFT labels.

### Without grades

Without `mirap`, or with `max_grade=None`, there are no grades and no job for them: the frames to label are drawn from all
frames of the runs, which only `closest`, `hottest`, the volume and errors end early. `rank`, `beyond` and `cut`
are then empty in the table, the log lists no errors by grade, and `target` asks only that no
run was broken. The limit of the grade protects when the first model is weak: in a loop for aluminium that
began with 40 frames, the first frames above grade 10 had force errors of 0.6 to 1.4 eV/Å, and one
of these runs went on to twice its volume.

## Errors

- `InvalidParameter`: a parameter that is not valid, a job script without `{command}`, a
  key in `train` that is the loop's or that `train_mirap` does not have, `max_grade` or `random` below 1 without
  `mirap`, no GPU for the training, a calculator or `atom_energies` other than those of the first labels, a loop
  that began with the other of `train_mirap` and mirap, or another process at work in the folder.
- `CalculationFailed`: more than a fifth of the labels of a round failed, no run gave a frame,
  the training ended with an error, or three jobs in a row did nothing. The message holds the error or the end of
  the output. After the cause is mended, the same script goes on.
- `MemoryError`: a step of the training does not fit in the memory of the GPU, in this process; from a
  job it comes as `CalculationFailed` with the same message. Give a smaller `batch_size` or `batch_atoms` in `train`,
  and delete the folder `train` of the round if it holds `training.npz`.

A label, or a run, that was started three times and never ended is given up, as one
that takes its process down. A preemption is not counted when Slurm queues the same job
again, as `#SBATCH --requeue` asks for; it is counted when the job is cancelled for it.

!!! quote "Please cite"
    The grade and the choice by it:
    [Podryabinkin and Shapeev (2017)](../reference/references.md#podryabinkin2017) and
    [Lysogorskiy et al. (2023)](../reference/references.md#lysogorskiy2023); MIRAP:
    [Wu et al. (2026)](../reference/references.md#wu2026mirap).
