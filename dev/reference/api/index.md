# Python API

This reference is generated from the docstrings, which describe parameters, return values
and units. What each function computes, the formulas, examples and references are on the
page of each feature, listed in the opening of its part:
[Structures](../../structures/index.md), [Simulation](../../simulation/index.md),
[DFT](../../dft/index.md), [Properties](../../properties/index.md),
[Analysis](../../analysis/index.md) and [MLIP](../../mlip/index.md).

```python
import mdapy as mp
```

## Structures

- [Structures and files](structures.md)
- [Structure builder](build.md)
- [Interoperability](interop.md): `mdapy.interop`

## Simulation

- [Potentials](calculators.md): `mdapy.calculators`
- [Simulation](simulation.md): `mdapy.simulation`, energy minimization, minimum energy
  paths and molecular dynamics, and `mdapy.simulation.controls`

## DFT

- [`DFT`](calculators.md#density-functional-theory), the calculator, its parameters and
  `last`, on the page of the potentials
- [Electronic structure](properties/electronic.md): `electronic_structure` and its bands,
  densities of states and other results
- [Magnetism](properties/magnetism.md): `exchange` and `spiral_energies`, exchange
  interactions of a ferromagnet from spin spirals

## Properties

`mdapy.properties`, a module for each family of properties, by any method:

- [Defects](properties/defects.md): `mdapy.properties.defects`
- [Elastic constants](properties/elastic.md): `mdapy.properties.elastic`
- [Electronic structure](properties/electronic.md): `mdapy.properties.electronic`
- [Magnetism](properties/magnetism.md): `mdapy.properties.magnetism`
- [Phonons](properties/phonons.md): `mdapy.properties.phonons`
- [Transport](properties/transport.md): `mdapy.properties.transport`
- [Thermodynamics](properties/thermodynamics.md): `mdapy.properties.thermodynamics`

## Analysis

- [Structure identification](identification.md)
- [Local order](local-order.md)
- [Defects and deformation](defects.md)
- [Dynamics and trajectories](dynamics.md)
- [Binning and statistics](statistics.md)
- [Visualization](visualization.md): pictures and plots
- [Fitting](fitting.md)

## MLIP

- [MLIP](mlip.md): `mdapy.mlip`

## In every part

- [Threads, errors, elements and units](utilities.md)
