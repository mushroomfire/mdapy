# Stacking faults at finite temperature

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there · [LAMMPS](../simulation/in-lammps.md)</p>

The energy of a stacking fault decides how far the partials of a dislocation split, and it
changes with temperature. `stacking_fault_free_energy` computes the free energy of a
stacking fault per area at each temperature that you give. It is the difference between the
[free energies](free-energy.md) of the crystal with and without the fault, both in a box of
the size that the crystal has at this temperature and pressure. For the energy at 0 K,
[`stacking_fault_energy`](defect-energies.md) is enough and much faster.

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.simulation import minimize
from mdapy.properties.defects import stacking_fault_free_energy

potential = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_mishin1.eam.alloy Cu", elements=["Cu"]
)
a = 3.615
layers = minimize(
    build_crystal(
        "fcc",
        a,
        elements="Cu",
        orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        repeat=(6, 10, 4),
    ),
    potential,
    cell="axes",  # keeps the plane normal to z, whatever the rounding of a potential
    max_stress=1e-3,
).system

result = stacking_fault_free_energy(
    layers,
    potential,
    [a * np.sqrt(6) / 6, 0, 0],  # 1/6 [11-2]
    [230, 460, 690, 920, 1150],
    repeats=8,
)
result.energy, result.error  # J/m²
```

## Compared with the harmonic part

A cheaper estimate uses only the [phonons](phonons.md) of a perfect and of a faulted cell.
The next example computes it for the same copper, with cells of 24 (111) layers that have
the volume per atom of the crystal at each temperature.

For classical atoms, the free energy of the vibrations is $k_BT\sum\ln(h\nu/k_BT)$ over all
modes with frequency $\nu$, where $h$ is the Planck constant, $k_B$ the Boltzmann constant
and $T$ the temperature. For two cells with the same number of atoms, the difference is
$k_BT$ times the difference of their sums of $\ln\nu$. The sums are averaged over a mesh of
wave vectors that does not contain Γ. At 0 K only the static energy of the fault remains.

<!-- skip-test -->
```python
from mdapy import units
from mdapy.build import slip
from mdapy.properties.phonons import phonons

grid = (np.arange(10) + 0.5) / 10
mesh = [[x, y, z] for x in grid for y in grid for z in (0.25, 0.75)]
harmonic = []
for temperature, volume in zip([0, *result.temperatures], [a**3 / 4, *result.volume]):
    side = (4 * volume) ** (1 / 3)  # the lattice constant at this temperature
    perfect = build_crystal(
        "fcc",
        side,
        elements="Cu",
        orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        repeat=(1, 1, 8),
    )
    faulted = slip(perfect, [side * np.sqrt(6) / 6, 0, 0])  # the box tilts with it
    energy, logs = [], []
    for cell in (perfect, faulted):
        cell = minimize(cell, potential, max_force=1e-5).system
        frequencies = phonons(cell, potential, supercell=(4, 7, 1)).frequencies(mesh)
        energy.append(potential.compute(cell).energy)
        logs.append(np.log(frequencies).sum(axis=1).mean())
    kt = units.BOLTZMANN * temperature
    area = perfect.box.matrix[0, 0] * perfect.box.matrix[1, 1]
    difference = energy[1] - energy[0] + kt * (logs[1] - logs[0])
    harmonic.append(difference / area * units.EV_PER_A2_TO_J_PER_M2)
```

The next lines draw both against the temperature:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    every = [0, *result.temperatures]
    ax.plot(every, 1e3 * np.array(harmonic), "--", color="0.6", label="harmonic")
    ax.plot(0, 1e3 * harmonic[0], "s", color="0.25", label="at rest")
    ax.errorbar(
        result.temperatures,
        1e3 * result.energy,
        1e3 * result.error,
        fmt="o",
        capsize=2,
        label="free energy",
    )
    ax.axhline(0.0, color="0.75", lw=0.5, zorder=0)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"Stacking fault energy (mJ/m$^2$)")
    ax.legend()
    plot.save(fig, "images/stacking-fault-temperature", formats=("png",))
```

![The stacking fault energy of copper with temperature](images/stacking-fault-temperature.png)

*The free energy of a stacking fault in copper against the temperature, from molecular
dynamics (points) and from phonons (dashed), with the EAM potential of Mishin et al., 1440
atoms and a fault of 684 Å². At rest the energy is 44 mJ/m². Up to about 500 K the two
agree. At higher temperatures the free energy falls more slowly than the harmonic part, and
at 1150 K they are 23 and −5 mJ/m². The harmonic part leaves out the anharmonic vibrations.*

## A reliable result

- **Use a wide fault.** The error of the free energy grows with the square root of the
  number of atoms, but the free energy of the fault grows with its area. A wider plane
  therefore gives a smaller relative error.
- **Look at `error` and `dissipation`**, above all near the melting point, where the error
  grows. A crystal of only 192 atoms of this copper gave ±7 mJ/m² at 1040 K and ±33 mJ/m² at
  1250 K.
- **The fault must be stable.** If the slip vector does not lead to a minimum of the energy,
  the crystal slides back during the run, and the result is lower than the energy at rest.
  This happens for a partial slip in a potential that has no stable stacking fault.

## Parameters

`stacking_fault_free_energy(crystal, potential, direction, temperatures, *, ...)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the relaxed crystal, periodic in every direction and with an `element` column. The plane of the fault must be normal to the Cartesian axis `axis`, for example fcc with z along [111] |
| `potential` | `Calculator` | | | the interaction: any calculator that gives energies, forces and virials. The dynamics run in MDAPY, or in LAMMPS for a [LAMMPS calculator](../simulation/potentials/lammps.md) |
| `direction` | (3,) float64 | | Å | the slip vector in the plane, such as a/6 [11-2] |
| `temperatures` | float64 or (T,) float64 | | K | the temperatures, above 0 |
| `height` | float64 | between the two layers nearest the middle | | the height of the fault, as a fractional coordinate along the box vector of `axis` |
| `axis` | int32 or str | `z` | | the Cartesian axis normal to the fault |
| `pressure` | float64 | 0 | GPa | the pressure |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | float64 | 10 | ps | the time of each equilibration |
| `switching` | float64 | 50 | ps | the time in which the crystal is changed into atoms on springs, and the time back |
| `repeats` | int32 | 4 | | the number of independent free energies of each crystal at each temperature |
| `max_force` | float64 | 1e-4 | eV/Å | the largest force left when the fault is relaxed at each size of the box |
| `max_steps` | int32 | 10000 | | the largest number of steps of each relaxation |
| `seed` | int32 | 1 | | the seed of the random numbers |
| `progress` | callable | `None` | | a function called as `progress(done, total)` with the number of steps |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which raises `Cancelled` |

## Results

The function returns a `FaultFreeEnergyResult`. Its arrays are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | the temperatures |
| `energy` | (T,) float64 | J/m² | the free energy of the fault per area |
| `error` | (T,) float64 | J/m² | the standard error, from the repeats; zero if there is only one |
| `area` | float64 | Å² | the area of the fault at the first temperature |
| `volume` | (T,) float64 | Å³ | the volume per atom of the crystal |
| `dissipation` | (T,) float64 | eV | half the difference between the work of the switching and that of the way back, per atom; the largest value over the runs. It is close to zero if the switching is slow enough |

## Definition

The free energy of the fault per area at the temperature $T$ is

$$
\gamma(T) = \frac{F_\mathrm{fault}(T) - F_\mathrm{crystal}(T)}{A},
$$

where $A$ is the area of the fault in the box. Both free energies are those that
[`free_energy`](free-energy.md) computes for solids. They belong to the same atoms in the
same box, except that the fault tilts one box vector. As in all molecular dynamics, the
atoms are classical.

## Errors

`stacking_fault_free_energy` raises

- `InvalidParameter` when an option is not valid, the plane is not normal to `axis`, the box
  is not periodic in every direction, `potential` is not a calculator, a relaxation does not
  converge, or the dynamics fail;
- `MissingProperty` when the crystal has no `element` column;
- `Cancelled` when you cancel it with `cancel`.

!!! quote "Please cite"
    [Frenkel and Ladd (1984)](../reference/references.md#frenkel1984) and
    [Freitas et al. (2016)](../reference/references.md#freitas2016) for the free
    energies; see also [Zhang et al. (2018)](../reference/references.md#zhang2018) on
    stacking faults at high temperature.
