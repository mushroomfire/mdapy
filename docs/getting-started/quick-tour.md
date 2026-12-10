# Quick tour

This page builds a small copper crystal, writes and reads it, finds its
neighbors, computes its energy with a potential, relaxes it, runs molecular dynamics
with it, and draws a polycrystal. Every block runs as shown, in order. To learn step by step instead,
start with [the lessons](learn/table.md).

## A system

A `System` holds the atoms, as a table of columns, and the simulation box.

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal

a = 3.615  # Å
system = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
len(system), system.box.volume  # 108 atoms, Å^3
```

See [Systems](../structures/system.md), [Topology](../structures/topology.md) and [Simulation box](../structures/box.md).

## Files

```python
from mdapy.io import read, write

write("copper.xyz", system)
back = read("copper.xyz")
np.abs(back["positions"] - system["positions"]).max()  # 0.0
```

See [Reading and writing files](../structures/io.md) and, for a whole trajectory,
[Trajectories](../structures/trajectory.md).

## Neighbors

```python
nl = mp.NeighborList.build(system, 3.0)
nl.counts  # 12 neighbors for every atom of fcc
nl.distances.min()  # a / sqrt(2)
```

See [Neighbor lists](../structures/neighbor.md).

## Energy and forces

```python
from mdapy.calculators import EAM

potential = EAM.zhou(["Cu"])
result = potential.compute(system, ("energy", "forces", "virial"))
result.energy / len(system)  # eV per atom
result.stress  # (3, 3) GPa
```

See [Calculators](../simulation/potentials/calculators.md) and [EAM](../simulation/potentials/eam.md).

## Relaxation

The atoms are displaced at random, then the positions and the box relax to
the nearest minimum of the energy.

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

Properties take a structure and a calculator, one call each. The elastic constants of
copper:

```python
from mdapy.properties.elastic import elastic_constants

constants = elastic_constants(relaxed.system, potential)
constants.constants[:4, :4]  # GPa: C11 169, C12 122, C44 75
constants.bulk_modulus()  # GPa
```

See [Properties](../properties/index.md) and
[Elastic constants](../properties/elastic-constants.md).

## Molecular dynamics

MDAPY's own engine heats the relaxed crystal to 300 K at zero pressure; with
`EAM.zhou(["Cu"], device="cuda")` the same run goes on an NVIDIA GPU.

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

On a GPU, the plane-wave DFT computes the same crystal from its electrons, here in its
primitive cell; as a calculator it goes wherever the potential above went.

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

See [A first calculation](../dft/first.md).

## Analysis and pictures

A polycrystal, its grain boundaries found by common neighbor analysis and
drawn by the ray tracer:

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
    style="matte",
    width=900,
    height=600,
    legend=True,
)
```

![A polycrystal cut in half](images/quick-tour.png)

*Six grains of copper cut in half: fcc atoms green, grain boundaries white,
in the matte style.*

See [Building structures](../structures/build/polycrystals.md), [Common neighbor
analysis](../analysis/cna.md) and [Rendering](../analysis/visualization/rendering.md).

## Where next

- **Learn step by step:** the eight [lessons](learn/table.md), from a first crystal to a
  crystal under load.
- **Analyze your trajectories** from LAMMPS, VASP or elsewhere:
  [Analysis](../analysis/index.md).
- **Run simulations** under load, in shocks or cascades:
  [Simulation](../simulation/index.md).
- **Compute properties** of a material: [Properties](../properties/index.md).
- **Compute electrons** on a GPU: [Density functional theory](../dft/index.md).
- **Build training sets** for machine-learned potentials: [MLIP](../mlip/index.md).
