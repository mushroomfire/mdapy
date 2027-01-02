# Python API

These pages list the functions and classes of MDAPY with their parameters, return values and
units. They are generated from the docstrings of the code. To learn what a function computes and
how to use it, read the page of the feature, which contains the examples, the formulas and the
papers. The first page of each part leads you to it:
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
- [Monte Carlo](monte-carlo.md): `mdapy.simulation.monte_carlo`
- [Ranges of ions](ion-ranges.md): `mdapy.simulation.ion_ranges`, how deep fast ions go
- [Rate theory](rate-theory.md): `mdapy.simulation.rate_theory`, cluster dynamics of radiation
  defects

## DFT

- [`DFT`](calculators.md#density-functional-theory): the calculator, its parameters and its
  results `last`, on the page of the potentials
- [Electronic structure](properties/electronic.md): `electronic_structure`, with the bands, the
  densities of states and other results
- [Magnetism](properties/magnetism.md): `exchange` and `spiral_energies` for the exchange
  interactions of a ferromagnet from spin spirals, `spiralization` for its
  Dzyaloshinskii–Moriya interaction, and `spin_waves` for the magnons of any magnetic structure

## Properties

`mdapy.properties` has a module for each family of properties, whatever the method:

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
- [Electron microscopy](microscopy.md): `mdapy.analysis.microscopy`
- [X-ray images and EXAFS](xray.md): `mdapy.analysis.xray`
- [Atom probe tomography](atom-probe.md): `mdapy.analysis.atom_probe`
- [Defects and deformation](defects.md)
- [Dynamics and trajectories](dynamics.md)
- [Binning and statistics](statistics.md)
- [Visualization](visualization.md): pictures and plots
- [Fitting](fitting.md)

## MLIP

- [MLIP](mlip.md): `mdapy.mlip`

## In every part

- [Threads, errors, elements and units](utilities.md)
