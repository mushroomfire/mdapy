# Hugoniostat

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix nphug`</p>

A steady shock wave takes a material from a reference state (energy $E_0$, volume $V_0$,
pressure $P_0$) to a state on its Hugoniot:

$$
E - E_0 = \tfrac{1}{2}\,(P + P_0)\,(V_0 - V).
$$

`run(..., ensemble="nphug")` finds such a state for a pressure that you choose. A barostat
holds the crystal at this pressure, along one axis or along all three, while a thermostat
drives the energy to the Hugoniot. This is the method of `fix nphug` in LAMMPS [(Ravelo et
al. 2004)](../reference/references.md#ravelo2004).

Each run yields one point of the Hugoniot, with its temperature. The box is compressed
homogeneously, so the run contains no shock wave. To simulate the wave itself in a long
crystal, use a [piston](walls.md).

In this example copper, at 300 K and zero pressure at first, is compressed along z to 10–50
GPa, for 20 ps at each pressure:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=8)  # 2048 atoms
with MolecularDynamics(crystal, copper, timestep=0.001) as md:
    md.velocities(600, seed=1)
    md.run(10000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system
    md.run(0)
    ambient = md.thermo[-1]
reference = (ambient["total_energy"][0], ambient["volume"][0], 0.0)

points = []
for pressure in (10.0, 20.0, 30.0, 40.0, 50.0):
    with MolecularDynamics(warm, copper, timestep=0.001) as md:
        md.run(
            20000,
            ensemble="nphug",
            pressure=pressure,
            barostat="z",
            hugoniot=reference,
            thermostat_damping=0.1,
            barostat_damping=1.0,
        )
        late = md.thermo.filter(md.thermo["time"] >= 10.0)  # the last 10 ps
    points.append(
        (
            pressure,
            late["particle_velocity"].mean(),
            late["shock_velocity"].mean(),
            late["temperature"].mean(),
            late["hugoniot"].mean(),
        )
    )
```

Every run starts from the same crystal and uses the same reference state, passed as
`hugoniot`: the energy and volume of the warm crystal, and zero pressure. The velocities are
in Å/ps, and 10 Å/ps are 1 km/s:

<!-- skip-test -->
```python
import numpy as np

from mdapy.visualization import plot

pressure, particle, shock, temperature, distance = np.array(points).T
with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    a.plot(particle / 10, shock / 10, "o-")
    a.set(xlabel="Particle velocity (km/s)", ylabel="Shock velocity (km/s)")
    b.plot(pressure, temperature, "o-")
    b.set(xlabel="Pressure along z (GPa)", ylabel="Temperature (K)")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/hugoniostat", formats=("png",))
```

![The shock velocity of copper against the particle velocity, and its temperature against the pressure, on its Hugoniot along z](images/hugoniostat.png)

*Hugoniot of copper for compression along z. a: Shock velocity against particle velocity. b:
Temperature against pressure.*

**Shock velocity (a).** It rises from 4.6 to 5.4 km/s as the particle velocity rises from
0.25 to 1.07 km/s. At a particle velocity of 1 km/s the line between the last two points is
at 5.27 km/s. The front that a [piston](walls.md) at 1 km/s drove was 2 % slower, at 5.18
km/s.

**Temperature (b).** Up to 30 GPa the crystal stays elastic. Its shear stress, half the
difference between the pressure along z and the pressure across it, grows to 4.5 GPa. At 40
GPa stacking faults form, with 700 hcp atoms by [common neighbor
analysis](../analysis/cna.md), and the shear stress relaxes to 2.7 GPa. More of the energy
of the Hugoniot then goes into heat, and the temperature is 600 K instead of 450 K.

At every pressure the distance from the Hugoniot averages to less than 1.5 K.

## Parameters

The ensemble `"nphug"` of [`run` and `iterate`](running.md#running) uses these of their
parameters:

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `pressure` | float64 | | GPa | the pressure, a single value |
| `barostat` | str | `"iso"` | | which lengths of the box change. With `"iso"`, `"aniso"` and `"tri"` the pressure is the same along every axis, and the box changes alike along every axis, along each axis separately, or in any way. With `"x"`, `"y"` or `"z"` the box is compressed along one axis only; its first vector must then be along x and its second in the xy plane |
| `hugoniot` | (float64, float64, float64) | `None` | eV, Å³, GPa | the reference state: its internal energy, its volume and its pressure, which is the pressure along the axis when the barostat acts along one axis. `None` for the state at the start of the run |
| `thermostat_damping` | float64 | 100 time steps | ps | the damping time of the thermostat |
| `barostat_damping` | float64 | 1000 time steps | ps | the damping time of the barostat |

`thermo` records these columns in addition to the usual ones:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `hugoniot` | float64 | K | the distance from the Hugoniot: the missing energy, ½(P + P₀)(V₀ − V) + E₀ − E, divided by N_f k_B, where N_f is the number of degrees of freedom |
| `shock_velocity` | float64 | Å/ps | the velocity of a steady shock to this state, √((P − P₀)/(ρ₀ε)), where ε = 1 − V/V₀ and ρ₀ is the density of the reference; 0 as long as V is not smaller than V₀ or P is below P₀ |
| `particle_velocity` | float64 | Å/ps | the velocity of the matter behind the shock, ε times the shock velocity |

## How it acts

- **Barostat and thermostat.** The barostat is the one of `"nph"`, at one pressure. The
  thermostat is the Nosé–Hoover chain of `"nvt"`. At the start of each step its target
  temperature is set to the current temperature plus the distance from the Hugoniot, so the
  energy follows the Hugoniot as the box is compressed. When the barostat acts along one
  axis, P is the pressure along this axis. Otherwise it is the mean of the diagonal of the
  pressure tensor.
- **Energy.** E is the internal energy, including the kinetic energy of the atoms, so
  usually `total_energy`. For a [DFT with an
  `electron_temperature`](../dft/warm-dense-matter.md#with-the-hugoniostat) the energy is a
  free energy of hot electrons, and MDAPY subtracts its `entropy_term`. The forces and the
  pressure remain those of the free energy. The electrons keep the temperature that you
  gave, so the state is on the Hugoniot only if the mean temperature of the atoms equals it.
- **Several runs.** The masses of the thermostats and the barostat are computed from the
  temperature at the start of the run and then stay fixed. The reference state is the one at
  the start of the run, unless you pass `hugoniot`. If a run continues another one, pass the
  same `hugoniot` again.
- **Compression along one axis.** The other lengths of the box stay fixed, as in a plane
  shock. The crystal is compressed homogeneously, without a front. The pressure at which it
  starts to flow therefore depends on the size of the box and the length of the run. For the
  copper above it lies between 30 and 40 GPa.
- **In LAMMPS** the ensemble is `fix nphug` with `temp` and the barostat, and with
  `hugoniot` also `fix_modify ... e0 v0 p0`. These runs agree with those of MDAPY step by
  step.

## Errors

`run` and `iterate` raise `InvalidParameter` for `"nphug"` when

- the pressure is missing, or has a start and a stop;
- a temperature is given, or the thermostat is `"langevin"`, or the run has a `Langevin`, a
  [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics), a
  [`TwoTemperature`](two-temperature.md) or a [`Deposit`](deposition.md);
- the barostat is `"xy"`, or the box is not periodic in every direction;
- the barostat acts along one axis, and the first vector of the box is not along x or the
  second is not in the xy plane;
- a [`Hold` or a `Move`](controls.md) holds or moves atoms. A `movable` column is allowed;
- the calculator does not compute virials;
- the atoms have no temperature at the start, because the masses of the thermostat and
  barostat need one;
- `hugoniot` is not three finite numbers with a positive volume.

They also raise it when `hugoniot` is given to an ensemble other than `"nphug"` and
`"msst"`.
