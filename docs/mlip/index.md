---
hide:
  - toc
---

# Machine-learned potentials

A machine-learned interatomic potential (MLIP) learns energies and forces from
quantum-mechanical calculations. It is much faster than they are, and usually closer to them
than a classical potential. MDAPY's main MLIP is [MIRAP](../simulation/potentials/mirap.md).
Here you find how to get a model, how to make the data that it learns from, and how to find
out how far you can trust it.

**Start here:** If a ready-made model covers your elements, download it as
[MIRAP](../simulation/potentials/mirap.md) describes and test it on your material. To make a
model of your own, follow [A potential from DFT](../examples/dft-potential.md), which goes
through all the steps for aluminum.

<div class="grid cards overview" markdown>

-   [![The force errors of the training and the validation frames against the epoch](images/training.png)](#training-a-model)

    **[Three ways to a model](#training-a-model)**

    Take a ready-made model, fine-tune it, or train one from scratch.

-   [![The displacements of the atoms of perturbed structures, in three styles](images/perturbation.png)](#making-structures)

    **[Making structures](#making-structures)**

    Shake and strain crystals, or generate small cells without any model.

-   [![The net force of each frame of a set, one frame far above the others](images/checks.png)](#labelling-and-checking)

    **[Labeling and checking](#labelling-and-checking)**

    Compute energies and forces with DFT, and find frames that would spoil a model.

-   [![Candidate frames on a map of their descriptors, the chosen ones far from the training set](images/selection.png)](#choosing-frames)

    **[Choosing frames](#choosing-frames)**

    Pick the frames that add most to a training set, or let a model find them in rounds.

-   [![The spread of a committee of models against the distance of a frame from the training set](images/uncertainty.png)](#measuring-a-model)

    **[Measuring a model](#measuring-a-model)**

    Compute its errors, find where it is unsure, and check the properties of crystals.

</div>

## Three ways to a model { #training-a-model }

<div class="features" markdown>

- **[Use a ready-made one](../simulation/potentials/mirap.md)** The universal MIRAP models
  cover 89 elements in five sizes. You need no data and no training. `MIRAP`
- **[Fine-tune one](training.md#starting-from-another-model)** Continue the training of a
  model on your own frames, when you have only a few, or when a universal model is not
  accurate enough for your material. `train_mirap(..., start=...)`
- **[Train one from scratch](training.md)** Train a MIRAP model on your own frames alone, on
  one NVIDIA or AMD [GPU](../getting-started/installation.md#on-a-gpu). `train_mirap`

</div>

## The loop of a training set

For the second and the third way you need a training set: structures with their energies and
forces. It usually grows in a loop:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
flowchart LR
    Make["<b>make and check</b><br/>perturb<br/>generate_structures<br/>check_frames"]
    Label["<b>label</b><br/>DFT · VASP<br/>a universal MIRAP"]
    Choose["<b>choose</b><br/>SOAP · entropy<br/>farthest_point_sampling"]
    Train["<b>train</b><br/>train_mirap<br/>mirap"]
    Measure["<b>measure and use</b><br/>predict<br/>molecular dynamics"]
    Find["<b>find what it<br/>does not know</b><br/>committee · novelty"]
    Make --> Label --> Choose --> Train --> Measure --> Find
    Find -- "new structures to label" --> Label
```

Each turn of the loop adds the frames about which the last model knew least. You can stop
when the errors on new frames are as small as those on the training set and small enough for
your purpose. The next three sections lead to the tools for each step. [Active
learning](active-learning.md) runs the whole loop for you.

## Making structures

<div class="features" markdown>

- **[Perturbed structures](perturbation.md)** Copies of a structure with random
  displacements of the atoms and random strains of the box. `perturb`
- **[Generated structures](generation.md)** Small cells of random shape, size and
  composition, made without a model. `generate_structures`
- **[Running molecular dynamics](../simulation/running.md)** In Simulation: frames at
  different temperatures and under load. `MolecularDynamics`

</div>

## Labeling and checking { #labelling-and-checking }

The energies, forces and virials of the frames are called their labels.

<div class="features" markdown>

- **[The DFT calculator](../dft/dft.md)** In DFT: compute labels with the plane-wave DFT of
  MDAPY. `DFT`
- **[The VASP calculator](../simulation/potentials/vasp.md)** In Simulation: run VASP from
  MDAPY, one frame at a time. `VASP`
- **[Training sets from VASP](vasp.md)** Collect the ionic steps of finished VASP
  calculations from their OUTCAR files. `read_trajectory`
- **[Checking frames](checks.md)** Find atoms that overlap, forces that do not sum to zero,
  and missing labels. `check_frames`

</div>

## Choosing frames

<div class="features" markdown>

- **[SOAP descriptors](soap.md)** Describe the surroundings of each atom by a vector, for
  any structure. `SOAP`
- **[Coverage of descriptor space](coverage.md)** Measure how much a set covers, and what
  new frames add to it. `entropy`, `information_gain`, `QUESTS`
- **[Farthest point sampling](selection.md)** Choose the frames that differ most from those
  you have, and draw a map of all. `farthest_point_sampling`, `principal_components`
- **[Active learning](active-learning.md)** Let a model run molecular dynamics, label frames
  from these runs and train again, on one computer or as jobs of a cluster.
  `ActiveLearning`, `Slurm`

</div>

## Measuring a model

<div class="features" markdown>

- **[Errors of a model](errors.md)** Compare a model with the labels, frame by frame, or
  read the output files of GPUMD. `predict`, `read_gpumd`
- **[Uncertainty and novelty](uncertainty.md)** Find the frames about which a model is
  unsure, without any labels. `committee`, `novelty`, `ActiveSet`
- **[Validation](validation.md)** Compare phases, elastic constants, defects and phonons
  with a reference, each within a tolerance, and add checks of your own. `Validation`,
  `checks`

</div>

## Files and other programs { #what-comes-out }

**Training sets** are lists of `System` with their energies, forces and virials, and you can
pass them to `train_mirap` as they are. Written as extended XYZ files, they can also be read
by mirap, GPUMD and most other programs. [Generated training sets for
aluminum](../examples/aluminium-training.md) compares several ways to make them.

**Models** of MIRAP work like any other potential in [simulations](../simulation/index.md)
and in the calculation of [properties](../properties/index.md), on the processor or the GPU.
A universal model can also compute labels when you have no DFT at hand.

**Other programs** can train models for MDAPY too. The [NEP
calculator](../simulation/potentials/nep.md) reads the models of
[torchnep](https://github.com/mushroomfire/torchnep) and of the program `nep` of
[GPUMD](https://gpumd.org). Many others work through their [ASE
calculators](../simulation/potentials/ase-calculators.md).
