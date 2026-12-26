# Pressure-temperature diagrams

`pressure_temperature_diagram` shows which phase of an element is stable at each pressure
and temperature. You give it the [free energies](free-energy.md) of the phases at several
pressures. At each temperature the phase with the lowest free energy is the stable one, and
where this phase changes there is a boundary.

The example is the melting line of copper from 0 to 20 GPa:

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import free_energy, pressure_temperature_diagram
from mdapy.visualization import plot

potential = EAM("Cu_mishin1.eam.alloy")
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu", repeat=(16, 16, 16)),
    potential,
    cell="full",
    max_stress=1e-4,
).system

# around where each pressure melts, not too far above it: a crystal must stay a crystal
windows = {0.0: (1100, 1600), 5.0: (1400, 1700), 10.0: (1600, 1900), 20.0: (1900, 2250)}
options = dict(switching=100, scan=300, repeats=2)
solid, liquid = [], []
for pressure, (low, high) in windows.items():
    temperatures = np.arange(low, high + 1.0, 25.0)
    solid.append(
        free_energy(crystal, potential, temperatures, pressure=pressure, **options)
    )
    liquid.append(
        free_energy(
            crystal,
            potential,
            temperatures[::-1],
            phase="liquid",
            pressure=pressure,
            equilibration=15,
            **options,
        )
    )

diagram = pressure_temperature_diagram({"fcc": solid, "liquid": liquid})
melting = diagram.boundaries[0]
melting.temperatures, melting.slope  # K, K/GPa
diagram.phase_at(10.0, 1650.0), diagram.phase_at(10.0, 1800.0)  # "fcc", "liquid"

with plot.style():
    fig, ax = plot.figure("single")
    plot.pressure_temperature(diagram, ax=ax)
    plot.save(fig, "images/pressure-temperature", formats=("png",))
```

![Melting temperature of copper against pressure, rising from 1326 K at 0 GPa to 2040 K at 20 GPa](images/pressure-temperature.png)

*Melting line of copper with the EAM potential of Mishin et al. and 16384 atoms. The melting
point is 1326 K at 0 GPa, 1526 K at 5 GPa, 1709 K at 10 GPa and 2040 K at 20 GPa, and the
slopes there are 43, 38, 35 and 31 K/GPa. These free energies were computed with the same
potential in LAMMPS. The [two-phase method](melting-point.md) with 16456 atoms gives 1326,
1525, 1708 and 2035 K.*

## Parameters

`pressure_temperature_diagram(phases, *, points=1001)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `phases` | mapping | | | the name of each phase, with a list of its free energies. Each is a `FreeEnergyResult` at one pressure |
| `points` | int32 | 1001 |  | the number of temperatures of the diagram, from the lowest temperature of the free energies to the highest |

**The temperatures.** At each pressure, choose temperatures around the boundary. A crystal
that is heated far above its melting point melts during the scan, and
[`free_energy`](free-energy.md) leaves those temperatures out with a warning. A free energy
is used only within its own temperatures. Where only one phase has a free energy, the
diagram shows that phase. A boundary needs the free energies of both phases on either side
of it.

**The pressures.** The boundary is searched along the temperature at each pressure. Some
boundaries, such as those between two solids, lie at nearly the same pressure at all
temperatures. For these the pressures must be close together.

**The accuracy.** For a liquid of 2048 atoms a single run has an error of about 0.25 meV per
atom, which is about 3 K here. Several `repeats` therefore help more than a long scan.

## Results

`pressure_temperature_diagram` returns a `PressureTemperatureDiagram`. All arrays are
read-only.

| Attribute or method | Type | Unit | Meaning |
|---|---|---|---|
| `phases` | tuple of str | | the names of the phases |
| `pressures` | (P,) float64 | GPa | the pressures |
| `temperatures` | (T,) float64 | K | the temperatures |
| `stable` | (P, T) int64 |  | the index in `phases` of the stable phase, or -1 where no free energy is known |
| `boundaries` | tuple of `PhaseBoundary` | | the boundary of each pair of phases |
| `phase_at(pressure, temperature)` | str or `None` | | the stable phase at the nearest pressure and temperature of the diagram, `None` where no free energy is known |

A `PhaseBoundary` has these attributes:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `first`, `second` | str | | the phase that is stable below the temperature of the boundary, and the one above it |
| `pressures` | (B,) float64 | GPa | the pressures |
| `temperatures` | (B,) float64 | K | the temperature of the boundary at each pressure |
| `latent_heat` | (B,) float64 | eV per atom | the change of the enthalpy from the first phase to the second |
| `volume` | (B,) float64 | Å³ per atom | the change of the volume from the first phase to the second |
| `slope` | (B,) float64 | K/GPa | the slope $\mathrm{d}T/\mathrm{d}P$ of the boundary, from the Clausius–Clapeyron relation |

`plot.pressure_temperature(result, *, ax=None, labels=True)` draws the boundaries and writes
the name of each phase where it is stable.

## Errors

`pressure_temperature_diagram` raises `InvalidParameter` when

- there are fewer than two phases, or none of them has a free energy;
- `points` is below 2;
- a free energy has no pressure, because it was computed at constant volume;
- one phase has two free energies at the same pressure.

## Definition

At each pressure $P$ and temperature $T$ the stable phase has the lowest Gibbs energy
$G(T, P)$. Two phases coexist where their Gibbs energies are equal. The slope of this
boundary follows the Clausius–Clapeyron relation,

$$
\frac{\mathrm{d}T}{\mathrm{d}P} = \frac{T \Delta V}{\Delta H},
$$

where $\Delta V$ and $\Delta H$ are the changes of the volume and the enthalpy from one
phase to the other.

!!! quote "Please cite"
    [Freitas et al. (2016)](../reference/references.md#freitas2016) for the free energies.
