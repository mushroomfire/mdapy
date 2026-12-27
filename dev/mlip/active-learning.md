# Active learning

A potential is reliable only for structures like those it was trained on, and before the
first simulation you rarely know which ones will occur. `ActiveLearning` lets the potential
find them itself. In each round it trains a [MIRAP](../simulation/potentials/mirap.md)
model, runs molecular dynamics with it, and computes the labels of some frames from these
runs, usually with DFT. The next round trains on these frames too.

You write a few functions, such as one that runs the dynamics, and `ActiveLearning` does the
rest, on your own computer or as jobs of a cluster. If the script stops, start it again and
it continues. The training uses [`train_mirap`](training.md) on an NVIDIA or AMD GPU, so you
need no other program. If you prefer, the program [mirap](#training-with-mirap) can train
instead.

Two other pages may fit better. [Generated structures](generation.md) describes how to make
a training set at once, without a model. [Choosing frames](selection.md) describes how to
select from frames that you already have.

The example makes a potential for aluminum, with labels from MDAPY's [DFT](../dft/dft.md):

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

`train` contains the [`settings`](training.md#an-input-file-of-mirap) of `train_mirap`. You
can give a dict with the tables `"model"` and `"train"`, or a TOML file with these tables,
such as an input file of `mirap train`. Without `train`, the loop trains the size M with the
default settings. For one element or a few, set `mole_experts` to `False`. Otherwise every
size of MIRAP has 8 experts, which are meant for many different compositions.

All other settings of `train_mirap` go there too:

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

The loop itself sets the training frames and the number of epochs. With `train_mirap` it
sets a tenth of the frames aside for the validation errors, unless you give another
`valid_ratio`, between 0 and 1, or a `valid_xyz`.

## What a round does

1. **Label.** The calculator from `label` computes the energy, forces and virial of each new
   frame. If this fails, for example because a DFT calculation does not converge, the frame
   is left out and counted. For magnetic cells, give the calculator
   [`rescue=True`](../dft/scf.md#rescuing-a-field).
2. **Train.** A new model is trained on all labeled frames. Every round uses the same
   number of optimizer `steps`, and MDAPY computes the number of epochs from it.
3. **Explore.** `explore` runs once from each structure in `starts`, with the new model.
4. **Choose.** Up to `labels` frames of these runs are drawn at random. If you ask for it,
   a part of them is chosen by their [extrapolation grade](#the-choice-of-frames) instead.
5. **Measure.** The chosen frames are labeled. The model has not been trained on them, so
   its errors on them show how good it is, and they go into the [table](#the-table). In the
   next round these frames belong to the training set.

**When a run is broken.** A poor model can drive the atoms into impossible states. A run
ends early, and is counted as broken, when

- two atoms come closer than `closest` allows;
- the atoms are hotter than `hottest`, which you should raise for shocked or laser-heated
  matter;
- the volume per atom falls below half or rises above twice that of the start;
- MDAPY raises an error, for example because a force is not finite.

The frames before that point are kept. MDAPY checks only the saved frames, so it notices a
problem at the next one that is saved. If a run should end for another reason, let `explore`
return.

**When the loop ends.** The loop ends after `rounds`, or earlier when it reaches the
`target`. For this, the errors on the random frames plus their standard errors must be
within `target` in two rounds in a row, and no run of these rounds may be broken. A `target`
needs at least two structures in `starts`, because the standard error compares the runs with
each other. You can give the same structure twice, as each run has its own seed. With
`random=0` it also ends when it finds no new frame. The log says why the loop ended. To
continue, run the same script with a larger `rounds` or another `target`.

**Choose the first frames with care.** A model trained on a handful of frames can hold the
atoms in a wrong state for a whole run, although their distances and temperature look
normal. The loop would then label such frames. So let `initial` return a few hundred frames
that cover the volumes and the disorder of the runs. After the first round, look at
`chosen.csv` and at the largest forces of the new labels.

## On a cluster

With `slurm` each step runs as jobs, and your script only submits them and waits. This
example also uses a test set, the energies of free atoms and a target:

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

`gpu.sh` is a job script as you would write it for your cluster, with a line `{command}` in
the place of the work. The runs, the labels and the training can each have their own script:

```bash
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4 --mem=30G --time=04:00:00
source /path/to/envs/mdapy/bin/activate
{command}
```

Start the Python script in the folder of its files, on a machine where `sbatch` works. Keep
it running, for example in `tmux` or in a long job without a GPU. Every `poll` seconds it
asks `squeue` about its jobs. It needs no GPU and little processor time, except when it
computes the errors of a round. You can stop it at any time and start it again.

- **Every job runs this script again**, up to `run()`. There it does its part and ends. All
  lines before `run()` are therefore executed in every job, so put long calculations into
  `initial` and `test`, which are called only once. Lines after `run()`, such as
  `print(loop.table)`, are not reached in a job.
- **Number of jobs.** `tasks` jobs share the labels of a round, and likewise the runs, as
  one job array. Each result is stored as soon as it is ready. If a job ends early, because
  of its time limit, a failed node or a preemption, the next job does what is left.
- **Time limit of the training.** A training is one job with one GPU. It writes a checkpoint
  after every epoch, and the next job continues from there. The time limit may therefore be
  shorter than the training, but not shorter than an epoch.
- **Time limit of runs and labels.** Set it well above the time of one run and of one label.
  If either is interrupted, the next job starts it from the beginning, and after three
  attempts it is [given up](#errors). An interrupted run gives no frames.
- **Stopping the loop.** End the script and cancel its jobs with `scancel`. The loop never
  cancels a job itself. Its jobs have names that begin with `mdapy-` and a number for the
  folder, and it does not touch any others.
- **If no process may run for days**, call `loop.step()` instead of `run()`, from a short
  job or from `cron`. It takes in the finished results, submits the next jobs and returns.

### The rounds of aluminum { #the-rounds-of-aluminium }

We ran this script with [mirap](#training-with-mirap) for the training and `max_grade=10`.
It reached the target after three rounds, in 10 hours including the time in the queue. We
stopped it twice on the way and started it again, the second time with `labels=20` to spend
less on the last round:

| Round | Training frames | New labels | Energy, random (meV per atom) | Forces, random (eV/Å) | Forces, 1500 K (eV/Å) |
|---:|---:|---:|---:|---:|---:|
| 0 | 350 | 60 | 2.4 ± 0.6 | 0.051 ± 0.019 | 0.089 |
| 1 | 410 | 60 | 0.7 ± 0.1 | 0.020 ± 0.006 | 0.042 |
| 2 | 470 | 20 | 0.5 ± 0.1 | 0.027 ± 0.008 | 0.038 |

No label failed, no run was broken, and none went beyond `max_grade`. The first 60 new
labels more than halve the errors, and the next 60 change little. In the last round the
force error of all random frames even rises. This comes from the draw. By chance, 9 of its
20 frames come from the liquid at 1500 K, where the forces are largest. In the round before
it was only 8 of 60. The error of no single run rises by more than 3 %.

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

*Left: the force error of each model on the random frames of its own runs, for each
temperature. Right: the force error of the same frames, one by one, against their
extrapolation grade. In round 0 the frames of the liquid have grades above 1 and the largest
errors. Once such frames are in the training set, all grades are below 1, and there the
grade says little about the error.*

**The errors on the test set did not improve.** This shows what the loop does not learn. The
test set has 38 cells of fcc and 50 generated cells, of which 43 are dense and 7 have vacuum
around them. Each entry gives the energy error in meV per atom and the force error in eV/Å:

| Round | fcc cells | Dense generated cells | With vacuum |
|---:|---:|---:|---:|
| 0 | 0.8, 0.006 | 28, 0.21 | 161, 0.47 |
| 1 | 1.1, 0.007 | 28, 0.22 | 160, 0.50 |
| 2 | 1.3, 0.007 | 29, 0.22 | 183, 0.57 |

The generated cells have any packing, with 8.3 to 33.2 Å³ per atom. Those with vacuum are
slabs or clusters, and most of their energy error comes from a single cluster of three
atoms. Runs that start from fcc at zero pressure never reach such states, so no round adds
frames like them. This model is therefore good for fcc aluminum and its liquid near zero
pressure. If you need shocks, surfaces or other phases, let some runs start there.

**Longer training did not help either.** We trained the last model again on the same frames
with twice the number of steps. On the 20 random frames the errors were 0.7 meV per atom and
0.030 eV/Å, instead of 0.5 and 0.027. On the whole test set they were 58 meV per atom and
0.127 eV/Å, instead of 55 and 0.133. With one training of each kind, such small differences
can be chance, but 20,000 steps are enough here.

**The labels cost the most.** The jobs took 19.0 GPU-hours on V100 GPUs:

- 13.9 hours for the 140 labels of 108 atoms;
- 3.9 hours for the 438 labels of the first frames and the test set, with 2 to 32 atoms;
- 0.8 hours for the three trainings;
- 0.3 hours for the twelve runs, the grades and the start.

So you save most with small cells in `starts`. On the GPU, however, a box must stay
[thicker than the cutoff plus the skin](../simulation/gpu.md), 7 Å with the default MIRAP
cutoff of 6 Å. For smaller cells leave out `device="cuda"` in `explore`: a run of 32 atoms is
short on the processor too.

## Parameters

`ActiveLearning(folder, *, ...)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `folder` | str or path | | | the folder of the loop; it is created if needed |
| `initial` | function | | | returns the frames of the first training; called once |
| `starts` | sequence of `System` | | | the structures from which the runs start, one run each in every round. Put what `explore` needs to know, such as a temperature, into their `info` |
| `explore` | function | | | `explore(model, start)` gives the frames of a run, normally as a generator. `model` is the path of the model file. The `info` of `start` also contains `round`, `run` and `seed`, a positive number that is different for every run |
| `label` | function | | | returns the calculator of the labels. It is a function because a DFT calculator cannot be made on a machine without a GPU |
| `train` | dict, str or path | `None` | | the `settings` of [`train_mirap`](training.md#an-input-file-of-mirap), without `train_xyz` and `epochs`; by default the defaults of `train_mirap`. With `mirap`, its [input file](#training-with-mirap) |
| `test` | function | `None` | | returns frames that are labeled but never used for training; called once |
| `labels` | int32 | 60 | | the largest number of frames to label in a round |
| `random` | float64 | 1 | | the share of these frames that is drawn at random. The others are [chosen by their grade](#the-choice-of-frames) |
| `closest` | float64 | 0.5 | | a run ends when two atoms are closer than this fraction of the sum of their covalent radii, as in [`check_frames`](checks.md) |
| `hottest` | float64 | 10000 | K | a run ends when its atoms are hotter than this. The temperature comes from the `velocities` of the frames, if they have them |
| `max_grade` | float64 | `None`; 10 with `mirap` or with `random` below 1 | | the frames of a run after the first with a higher [grade](#the-choice-of-frames) are not used. `None` gives a [loop without grades](#without-grades) and is possible only with `random=1` |
| `target` | dict | `None` | eV per atom, eV/Å | the errors of `"energy"` and `"forces"`, or of one of them, at which the loop ends. It needs at least two `starts` |
| `rounds` | int32 | 10 | | the largest number of rounds |
| `steps` | int32 | 20000 | | the number of optimizer steps of each training |
| `atom_energies` | dict | `None` | eV | an energy for each element, which is subtracted from the labels in the training set. The labels in the folder stay as computed |
| `weight` | function | `None` | | `weight(frame)` returns the weight of a labeled frame in the training, above 0 and up to 100; by default every weight is 1 |
| `mirap` | str | `None` | | the command mirap, for example its path in another environment, to [train with it](#training-with-mirap) |
| `slurm` | `Slurm` | `None` | | the job scripts. Without them everything runs in this process, one step after the other |

`Slurm(*, ...)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `explore` | str or path | `"gpu.sh"` | | the job script for the runs, and for `initial` and `test` |
| `label` | str or path | `"gpu.sh"` | | the job script for the labels |
| `train` | str or path | `"gpu.sh"` | | the job script for the training and the grades |
| `tasks` | int32 or dict | 1 | | the number of jobs that share the runs or the labels of a round, or a dict with a number for `"explore"` and for `"label"` |
| `poll` | float64 | 300 | s | the time between two looks at the queue |

## Results

An `ActiveLearning` has these methods and attributes:

| Name | Type | Meaning |
|---|---|---|
| `run()` | | runs the loop to its end, or continues it |
| `step()` | bool | does the next step, and returns whether the loop has ended |
| `table` | polars.DataFrame | a row for each finished round, [see below](#the-table) |
| `rounds_done` | int32 | the number of finished rounds |
| `model(round=-1)` | str | the path of the model of a round, by default the last trained one |
| `frames(round=None)` | list of `System` | the labeled frames without those of `test`: all of them, or those that the model of a round was trained on. `kind` in their `info` is `"initial"`, `"random"` or `"grade"` |

To see how a property changes from round to round, compute it with each model, for example
`[vacancy_formation_energy(box, MIRAP(loop.model(k))) for k in range(loop.rounds_done)]`.

### The table

| Column | Unit | Meaning |
|---|---|---|
| `round` | | the round, counted from 0 |
| `frames`, `atoms` | | the size of the training set |
| `random_energy`, `random_forces` | eV per atom, eV/Å | root mean square errors on the random frames |
| `random_energy_error`, `random_forces_error` | eV per atom, eV/Å | their standard errors |
| `chosen_energy`, `chosen_forces` | eV per atom, eV/Å | the errors on the frames chosen by their grade, if `random` is below 1 |
| `test_energy`, `test_forces` | eV per atom, eV/Å | the errors on the frames of `test` |
| `rank` | | the rank correlation between the grade and the force error of the new frames |
| `runs`, `broken` | | the number of runs, and how many of them ended early |
| `beyond` | | the number of runs that went above `max_grade` |
| `cut` | | the share of all saved frames that came after such a frame and are not used |
| `labels`, `failed` | | the number of new frames with labels, and of those whose label failed |

**Which errors to look at.** The errors on the random frames measure the model, because
these frames are a fair sample of the runs. If runs were broken or went beyond `max_grade`,
they are a sample only of the parts before that, and the errors say nothing about what came
later. The start of a run is not among the frames. Frames chosen by grade have larger
errors, because they were chosen where the model was unsure.

**How certain they are.** The frames of one run resemble each other, so for the standard
error a whole run counts as one sample. With few runs it is too small, by about a tenth with
15 runs and by a quarter with 5.

**What they do not tell.** The errors hold only for the states that `explore` visits. The
following can be signs that the loop learns the wrong thing:

- the errors on the random frames are not smaller than those on the frames chosen by grade;
- `rank` is close to zero;
- the errors on the test set stay the same while the random ones fall.

A test set can also contain frames far from everything that `explore` visits. These do not
improve even in a good loop, as in the [example above](#the-rounds-of-aluminium).

The final test is always a comparison of properties with the same DFT, as in [A potential
from MDAPY's DFT](../examples/dft-potential.md). [Validation](validation.md) can do it for
you.

### The folder

```text
al/
  initial.xyz  test.xyz  settings.json  calculator.json  loop.log
  round-000/
    to-label.xyz         the frames to label
    labels/00017.xyz     a file for each label, or 00017.failed with the reason
    train/               train.xyz, train.json with the settings, and the folder of train_mirap;
                         the file trained tells that mirap.txt is the final model;
                         with grades, active-set.npz is the active set
    runs/0007.xyz        the frames of a run, and 0007.json with why it ended
    grade/               which frames were chosen, and their grades if there are any
    chosen.csv           the chosen frames: grade, run, closest pair, volume, errors
    errors.json          the row of the table
    jobs/                the job scripts as submitted, and what the jobs printed
  round-001/ ...
```

If a file is there, it is complete and will not be computed again. To repeat a step, delete
its file and all files that were made from it.

You can change `starts`, `explore`, `labels`, `random`, `max_grade`, `target`, `rounds` and
`train` between two starts of the script. The changes take effect from the next step on. A
training that has already written a checkpoint keeps its settings, unless you delete its
folder `train`. You cannot change the calculator, `atom_energies`, or whether `train_mirap`
or mirap trains.

The training sets keep all columns and all `info` of the labeled frames, such as magnetic
moments.

## Training with mirap

The program [mirap](https://github.com/mushroomfire/mirap) (`pip install pymirap`) can do
the training instead of `train_mirap`. You need it for three things:

- models that `train_mirap` [cannot train yet](training.md#what-is-not-there-yet), such as
  magnetic models;
- fine-tuning a universal model, which the loop can do only with mirap;
- [extrapolation grades](#the-choice-of-frames) of MIRAP-X models.

Pass its command as `mirap`, or its path if it is in another environment. `train` is then an
input file of mirap, without `train_xyz`, `epochs`, `resume` and `out_dir`, which the loop
sets:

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

`mirap.sh` is a job script that activates the environment of mirap, where MDAPY does not
have to be installed. The input file can contain any other key of mirap. To fine-tune a
universal model, write `init_from = "mirap-m-omat.pt"` into `[train]` and leave out the
table `[model]`. Every round then starts from that model.

With `mirap`, the loop computes grades unless you give `max_grade=None`, and mirap computes
them.

## The choice of frames

By default the frames to label are drawn at random, and no grades are computed. The loop
computes extrapolation grades if you give `max_grade`, `random` below 1, or `mirap`:

- **`max_grade`** limits the runs. Beyond a certain grade the model may drive the atoms into
  states that no real material reaches. The loop therefore uses the frames of a run only up
  to the first one above `max_grade`, and includes this one. If you give only `random` below
  1 or `mirap`, the limit is 10.
- **`random` below 1** chooses by grade. The loop draws the share `random` of the `labels`
  from these frames, whatever their grade. It fills the rest with the frames of the highest
  grades, and skips a frame if one chosen before makes it no longer new. A round can
  therefore have fewer than `labels` new frames.

With grades, the loop reaches its `target` only if no run went beyond `max_grade`. The
grades are computed after the runs, in a job of their own.

The extrapolation grade tells how new the environment of an atom is to the model. For each
element, some environments of the training set are selected that together span as large a
volume as possible. They are the active set. An environment with a grade up to 1 lies among
them, and one above 1 lies outside. For an element without training atoms the grade is
infinite. The method is described by [Podryabinkin and Shapeev,
2017](../reference/references.md#podryabinkin2017) and [Lysogorskiy et al.,
2023](../reference/references.md#lysogorskiy2023).

The grade of a frame is the highest grade among its atoms. It detects new environments, but
it cannot detect a wrong energy of a known one. To compute grades without a loop, use
[`ActiveSet`](uncertainty.md#the-extrapolation-grade).

**The right `max_grade`** depends on the model and its training. To find it, look at the
errors by grade in `loop.log`, and at those of each frame in `chosen.csv`. Raise the limit
if the frames just above it still have small errors, and lower it if frames below it have
large ones. Do not set it close to 1, because the grade
[is not sharp there](uncertainty.md#the-extrapolation-grade).

**Random or by grade?** We compared both for liquids and glasses of Al-Zr-Cu, with labels
from an [EAM potential](../simulation/potentials/eam.md). With `random=0.25`, three quarters
of the frames are chosen by their grade. For each choice we ran five loops with models of
the size S and five rounds of up to 40 labels. Each loop had a first model of its own, and
both choices used the same five first models. These are the errors on 300 other cells, with
the standard error over the five loops:

| Frames | Forces (eV/Å) | Energy (meV per atom) |
|---|---:|---:|
| before the first round | 0.0607 ± 0.0011 | 16.5 ± 3.4 |
| at random | 0.0242 ± 0.0005 | 8.1 ± 1.7 |
| three quarters by grade | 0.0242 ± 0.0004 | 8.4 ± 2.0 |

The choice by grade did not give a better model. The default is therefore to draw all frames
at random, which also gives more frames to measure the errors on. The energy surface of an
EAM potential is much simpler than that of DFT, so with DFT labels the choice by grade may
still have an advantage that this comparison does not show.

### Without grades

This is the default without `mirap`. With `mirap`, give `max_grade=None`. The frames to
label are then drawn from all frames of the runs. Only `closest`, `hottest`, the volume and
errors can end a run early, and to reach the `target` it is enough that no run was broken.
In the table, `rank`, `beyond` and `cut` are empty, and the log does not list errors by
grade.

The limit of the grade helps when the first model is weak. In a loop for aluminum that
began with 40 frames, the first frames above grade 10 had force errors of 0.6 to 1.4 eV/Å,
and one of these runs went on to twice its volume.

## Errors

`InvalidParameter` is raised when

- a parameter is not valid, or a job script has no `{command}`;
- `train` contains a key that the loop sets, or one that `train_mirap` does not have;
- `random` is below 1 and `max_grade` is `None`;
- grades of a MIRAP-X model are asked for without `mirap`;
- there is no GPU for the training;
- the calculator or `atom_energies` are not those of the first labels;
- the loop began with mirap and should continue with `train_mirap`, or the other way round;
- another process is working in the folder.

`CalculationFailed` is raised when

- more than a fifth of the labels of a round failed, and at least three;
- no run gave a frame;
- the training ended with an error;
- three jobs in a row did nothing.

Its message contains the error or the end of the output. Remove the cause and start the same
script again, and it continues.

`MemoryError` is raised when a training step does not fit into the GPU memory. If the
training runs as a job, you get `CalculationFailed` with the same message. Give a smaller
`batch_size` or `batch_atoms` in `train`. If the folder `train` of the round already
contains `training.npz`, delete this folder.

If a label or a run was started three times and never finished, the loop gives it up,
because it probably crashes the process that computes it. A preemption does not count as an
attempt if Slurm puts the same job back into the queue, which `#SBATCH --requeue` asks for.
It does count if Slurm cancels the job.

!!! quote "Please cite"
    The grade and the choice by it:
    [Podryabinkin and Shapeev (2017)](../reference/references.md#podryabinkin2017) and
    [Lysogorskiy et al. (2023)](../reference/references.md#lysogorskiy2023); MIRAP:
    [Wu et al. (2026)](../reference/references.md#wu2026mirap).
