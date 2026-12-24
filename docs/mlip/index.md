---
hide:
  - toc
---

# Machine-learned potentials

This part builds the training sets of machine-learned interatomic potentials and
measures the models trained on them. MDAPY makes the structures, labels them with its
[DFT](../dft/index.md) or with VASP, chooses the ones worth keeping and compares a model
with the labels. It also [trains](training.md) the model on an NVIDIA GPU, with the recipe
of [mirap](https://github.com/mushroomfire/mirap), and the model is read by the
[MIRAP](../simulation/potentials/mirap.md) calculator, MDAPY's main machine-learned
potential.

**Start here:** [A potential from DFT](../examples/dft-potential.md) goes around the whole
loop below for aluminium, and [Active learning](active-learning.md) runs the loop by
itself, on a cluster too. To use a model that is there, such as a universal one of 89
elements, go to [MIRAP](../simulation/potentials/mirap.md).

<div class="grid cards overview" markdown>

-   [![The displacements of the atoms of perturbed structures, in three styles](images/perturbation.png)](#making-structures)

    **[Making structures](#making-structures)**

    Crystals shaken and strained, or cells generated without a model.

-   [![The net force of each frame of a set, one frame far above the others](images/checks.png)](#labelling-and-checking)

    **[Labelling and checking](#labelling-and-checking)**

    Energies and forces from DFT, and the frames that would spoil a model.

-   [![Candidate frames on a map of their descriptors, the chosen ones far from the training set](images/selection.png)](#choosing-frames)

    **[Choosing frames](#choosing-frames)**

    The frames that add most to a training set.

-   [![The spread of a committee of models against the distance of a frame from the training set](images/uncertainty.png)](#measuring-a-model)

    **[Measuring a model](#measuring-a-model)**

    Errors against labels, uncertainty without them, and the properties of crystals.

</div>

## The loop of a training set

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

Each turn of the loop adds the frames the last model knew least about, until its errors
on new frames are as small as those on the set it was trained on.

<div class="features" markdown>

- **[Active learning](active-learning.md)** Goes around the loop by itself to improve a
  MIRAP potential, here or as jobs of a cluster. `ActiveLearning`, `Slurm`

</div>

## Making structures

<div class="features" markdown>

- **[Perturbed structures](perturbation.md)** Copies of a structure, the atoms displaced
  and the box strained at random. `perturb`
- **[Generated structures](generation.md)** Small cells of random shape, size and
  composition, without a model. `generate_structures`
- **[Running molecular dynamics](../simulation/running.md)** In Simulation: frames at
  temperatures and under loads. `MolecularDynamics`

</div>

## Labelling and checking

<div class="features" markdown>

- **[The DFT calculator](../dft/dft.md)** In DFT: energies, forces and virials from plane
  waves. `DFT`
- **[The VASP calculator](../simulation/potentials/vasp.md)** In Simulation: VASP run from
  MDAPY, one frame at a time. `VASP`
- **[Training sets from VASP](vasp.md)** The ionic steps of finished calculations, from
  their OUTCAR files. `read_trajectory`
- **[Checking frames](checks.md)** Atoms that overlap, forces that do not sum to zero,
  labels that are missing. `check_frames`

</div>

## Choosing frames

<div class="features" markdown>

- **[SOAP descriptors](soap.md)** The surroundings of each atom as a vector, for any
  structures; [MIRAP](../simulation/potentials/mirap.md) models give descriptors too. `SOAP`
- **[Coverage of descriptor space](coverage.md)** How much a set covers, and what new
  frames add to it. `entropy`, `information_gain`, `QUESTS`
- **[Farthest point sampling](selection.md)** The frames most unlike those already chosen,
  and a map of all. `farthest_point_sampling`, `principal_components`

</div>

## Training a model

<div class="features" markdown>

- **[Training a model](training.md)** A MIRAP potential from frames with energies, forces
  and virials, on one NVIDIA GPU. `train_mirap`

</div>

## Measuring a model

<div class="features" markdown>

- **[Errors of a model](errors.md)** Against labels, frame by frame; the output of GPUMD
  too. `predict`, `read_gpumd`
- **[Uncertainty and novelty](uncertainty.md)** The frames a model is unsure of, without
  labels. `committee`, `novelty`
- **[Validation](validation.md)** Phases, elastic constants, defects and phonons against a
  reference, each with a tolerance, and checks of your own. `Validation`, `checks`

</div>

## What comes out

Training sets are lists of `System` frames with their energies, forces and virials,
which `train_mirap` takes as they are. Written as extended XYZ files they are the format of
mirap, GPUMD and most other programs. [Generated training sets for aluminium](../examples/aluminium-training.md)
compares ways of making them.

A trained MIRAP model is read by the [MIRAP calculator](../simulation/potentials/mirap.md),
which runs [molecular dynamics](../simulation/index.md) and computes
[properties](../properties/index.md) as any potential does, on the processor or the GPU. A
universal MIRAP model also labels structures where no DFT is at hand. Other programs train
too, such as [torchnep](https://github.com/mushroomfire/torchnep) or the `nep` of
[GPUMD](https://gpumd.org), whose models the
[NEP calculator](../simulation/potentials/nep.md) reads; still others come through their
[ASE calculators](../simulation/potentials/ase-calculators.md).
