# Machine-learned potentials

This part builds the training sets of machine-learned interatomic potentials and
measures the models trained on them. MDAPY makes the structures, labels them with its
[DFT](../dft/index.md) or with VASP, checks the frames, chooses the ones worth keeping,
and compares a model with the labels. The training itself is done by
[mirap](https://github.com/mushroomfire/mirap) (`pip install pymirap`), and the model comes
back to MDAPY as the [MIRAP](../simulation/potentials/mirap.md) calculator, MDAPY's main
machine-learned potential, for molecular dynamics, properties and descriptors. A universal
MIRAP model of 89 elements also labels structures where no DFT is at hand. Other programs
train too, such as [torchnep](https://github.com/mushroomfire/torchnep) or the `nep` of
[GPUMD](https://gpumd.org), whose models MDAPY reads as [NEP](../simulation/potentials/nep.md).

**Start here:** [A potential from DFT](../examples/dft-potential.md) goes around the whole
loop below for aluminium; [Generated training sets for aluminium](../examples/aluminium-training.md)
compares ways of making the structures. [Active learning](active-learning.md) runs the loop by
itself, on a cluster too.

## The loop of a training set

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TB
    Make["<b>make structures</b><br/>perturb · generate_structures · frames of MD"]
    Check["<b>check</b><br/>check_frames"]
    Label["<b>label</b><br/>MDAPY's DFT · VASP · OUTCAR files · a universal MIRAP"]
    Choose["<b>choose</b><br/>SOAP · QUESTS · entropy · farthest_point_sampling"]
    Train["<b>train</b><br/>outside MDAPY: mirap"]
    Measure["<b>measure</b><br/>predict · read_gpumd"]
    Use["<b>use</b><br/>MIRAP in molecular dynamics and properties"]
    Find["<b>find what it does not know</b><br/>committee · novelty"]
    Make --> Check --> Label --> Choose --> Train --> Measure --> Use --> Find
    Find -- "new structures to label" --> Label
    classDef outside stroke-dasharray: 6 4
    class Train outside
```

Each turn of the loop adds the frames the last model knew least about, until its errors
on new frames are as small as those on the set it was trained on. The dashed box is the
step MDAPY leaves to mirap. `ActiveLearning` goes around the loop by itself.

## What it can do

| To | Use | Page |
|---|---|---|
| **Making structures** | | |
| copies of a structure with its atoms displaced and its box strained at random | `perturb` | [Perturbed structures](perturbation.md) |
| small cells of random shape, size and composition, without a model | `generate_structures` | [Generated structures](generation.md) |
| frames along molecular dynamics, at temperatures and under loads | `MolecularDynamics` | [Running molecular dynamics](../simulation/running.md) |
| **Labelling and checking** | | |
| energies, forces and virials from MDAPY's plane-wave DFT | `DFT` | [The DFT calculator](../dft/dft.md) |
| the ionic steps of VASP calculations, from their OUTCAR files | `read_trajectory` | [Training sets from VASP](vasp.md) |
| VASP run from MDAPY, one frame at a time | `VASP` | [The VASP calculator](../simulation/potentials/vasp.md) |
| frames whose atoms overlap or whose forces do not sum to zero | `check_frames` | [Checking frames](checks.md) |
| **Choosing frames** | | |
| descriptors of the environment of each atom | `SOAP`, `QUESTS`, `MIRAP.descriptors` | [SOAP descriptors](soap.md), [MIRAP](../simulation/potentials/mirap.md) |
| how much of descriptor space a set covers, and what new frames add to it | `entropy`, `information_gain` | [Coverage of descriptor space](coverage.md) |
| the frames most unlike those already chosen | `structure_descriptors`, `farthest_point_sampling` | [Choosing frames](selection.md) |
| **Measuring a model** | | |
| the errors of a model against labels, frame by frame | `predict`, `read_gpumd` | [Errors of a model](errors.md) |
| frames a model is unsure of, without labels | `committee`, `novelty` | [Uncertainty and novelty](uncertainty.md) |
| **The whole loop** | | |
| labels, training, molecular dynamics and the choice of frames in rounds, here or as jobs of a cluster | `ActiveLearning`, `Slurm` | [Active learning](active-learning.md) |

## What comes out

Training sets are lists of `System` frames with their energies, forces and virials,
written as extended XYZ files, the format mirap trains on and that of GPUMD and most
other programs. A trained MIRAP model is read by the
[MIRAP calculator](../simulation/potentials/mirap.md), which runs
[molecular dynamics](../simulation/index.md) and computes
[properties](../properties/index.md) as any potential does, on the processor or the GPU;
NEP models are read by the [NEP calculator](../simulation/potentials/nep.md), and other
models come through their [ASE calculators](../simulation/potentials/ase-calculators.md).
