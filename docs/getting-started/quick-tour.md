# Quick tour

This page shows the main parts of MDAPY on one small copper crystal: you build it, compute
its energy, relax it, heat it, and finally draw a polycrystal. Each block uses the
variables of the blocks before it, so run them in order, for example in a notebook. All of
them run on the CPU, except the one with the DFT, which needs a GPU. If you prefer to
learn step by step, start with [the lessons](learn/table.md).

## A system

Everything in MDAPY works on a `System`. It contains the simulation box and a table of the
atoms, with one row for each atom and one column for each quantity:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal

a = 3.615  # Å
system = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
len(system), system.box.volume  # 108 atoms, Å^3
```

See [Systems](../structures/system.md), [Topology](../structures/topology.md) and
[Simulation box](../structures/box.md).

## Files

`write` saves a system and `read` loads it again. The name of the file tells the format:

```python
from mdapy.io import read, write

write("copper.xyz", system)
back = read("copper.xyz")
np.abs(back["positions"] - system["positions"]).max()  # 0.0
```

See [Reading and writing files](../structures/io.md), and
[Trajectories](../structures/trajectory.md) for files with many frames.

## Neighbors

A neighbor list contains all pairs of atoms closer than a cutoff, here 3 Å. Most analyses
build one by themselves, but you can also use it directly:

```python
nl = mp.NeighborList.build(system, 3.0)
nl.counts  # 12 neighbors for every atom of fcc
nl.distances.min()  # a / sqrt(2)
```

See [Neighbor lists](../structures/neighbor.md).

## Energy and forces

A calculator computes the energy of a system and the forces on its atoms. Here it is an
embedded-atom potential for copper that comes with MDAPY:

```python
from mdapy.calculators import EAM

potential = EAM.zhou(["Cu"])
result = potential.compute(system, ("energy", "forces", "virial"))
result.energy / len(system)  # eV per atom
result.stress  # (3, 3) GPa
```

See [Calculators](../simulation/potentials/calculators.md) and
[EAM](../simulation/potentials/eam.md).

## Relaxation

`minimize` moves the atoms to the nearest minimum of the energy. To give it something to
do, the atoms are first displaced at random. With `cell="full"` the box relaxes too:

```python
from mdapy.simulation import minimize

rng = np.random.default_rng(0)
rattled = system.with_columns(
    positions=system["positions"] + rng.normal(scale=0.05, size=(108, 3))
)
relaxed = minimize(rattled, potential, cell="full")
relaxed.converged, relaxed.energy, relaxed.stress
write("relaxed.xyz", relaxed.system)  # with forces, energy and stress
```

See [Energy minimization](../simulation/minimize.md).

## A property

Most properties are one function that takes a structure and a calculator. These are the
elastic constants of copper:

```python
from mdapy.properties.elastic import elastic_constants

constants = elastic_constants(relaxed.system, potential)
constants.constants[:4, :4]  # GPa: C11 169, C12 122, C44 75
constants.bulk_modulus()  # GPa
```

See [Properties](../properties/index.md) and [Elastic
constants](../properties/elastic-constants.md).

## Molecular dynamics

Next, MDAPY's own engine heats the relaxed crystal to 300 K at zero pressure. The same
script runs on a GPU if you create the potential with `EAM.zhou(["Cu"], device="cuda")`
and have [the GPU part of MDAPY](installation.md#on-a-gpu):

```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(relaxed.system, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2000, ensemble="npt", temperature=300, pressure=0.0, thermo=100)
    md.thermo[["time", "temperature", "pressure"]].tail(3)  # ps, K, GPa
    warm = md.system  # the atoms at the end, with their velocities
```

See [Molecular dynamics](../simulation/index.md).

## Electrons

The plane-wave DFT computes the same crystal from its electrons. It is a calculator like
the potential above, so you can also give it to `minimize` or `elastic_constants`. This
block needs two things that the others do not: [the GPU part of
MDAPY](installation.md#on-a-gpu), and a pseudopotential for copper in the folder that
`MDAPY_PSEUDO_DIR` names. [A first calculation](../dft/first.md) explains where to get it.
To save time, the crystal is first reduced to its primitive cell:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

cell = primitive_cell(system)  # one atom
dft = DFT(800.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
dft.compute(cell, ("energy", "forces", "virial")).energy  # eV
bands = electronic_structure(cell, dft).band_structure("fcc")
```

## Analysis and pictures

The last block builds a polycrystal, finds its grain boundaries by common neighbor
analysis, and draws it with the ray tracer. The picture goes into the folder `images`, so
make this folder first, where you run Python (`mkdir images`):

```python
from mdapy.build import build_polycrystal
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("fcc", a, elements="Cu"), mp.Box(60.0), 6, seed=4
)
structures = CommonNeighborAnalysis().compute(grains)
structures.counts()  # fcc, and other at the boundaries
render(
    grains,
    "images/quick-tour.png",
    atoms=grains["positions"][:, 0] < 30,  # the half at x < 30 Å
    color=structures,
    width=900,
    height=600,
    legend=True,
)
```

![A polycrystal cut in half](images/quick-tour.png)

*Six grains of copper, cut in half. Atoms in the fcc structure are blue, and those of the
grain boundaries are white.*

See [Building structures](../structures/build/polycrystals.md), [Common neighbor
analysis](../analysis/cna.md) and [Rendering](../analysis/visualization/rendering.md).

## Where next

- **Learn step by step:** the eight [lessons](learn/table.md) lead from a first crystal to
  a crystal under load.
- **Compute electrons** on a GPU: [Density functional theory](../dft/index.md).
- **Build training sets** and train machine-learned potentials: [MLIP](../mlip/index.md).
- **Run simulations** under load, in shocks or in collision cascades:
  [Simulation](../simulation/index.md).
- **Compute the properties** of a material: [Properties](../properties/index.md).
- **Analyze your trajectories** from LAMMPS, VASP or other programs:
  [Analysis](../analysis/index.md).
