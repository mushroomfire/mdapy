# Hugoniot of a shock

<p class="runs-on" markdown>**Runs on** the processor, from runs of [molecular dynamics](../simulation/running.md) of any calculator · [How it was checked](../dft/verification.md#the-hugoniot-of-a-shock)</p>

`shock_hugoniot` finds the states that a shock can produce in a material: the pressure, the
temperature and the velocities of the shock at each density. These states form the Hugoniot.
The function needs only finished equilibrium runs at constant volume and temperature, and no
simulation of a shock wave.

A steady shock leaves the material with an internal energy E, a volume V and a pressure P
that satisfy

$$
E - E_0 = \tfrac{1}{2} (P + P_0)(V_0 - V),
$$

where E₀, V₀ and P₀ belong to the state before the shock. At each volume you give runs at
two or more temperatures, and the function finds the temperature between them at which the
equation holds.

The runs do not depend on each other, so each can be a job of its own. They are points of
the equation of state and stay useful for any other initial state. This suits
[DFT](../dft/warm-dense-matter.md), where each run is expensive. With a classical or
machine-learned potential, the [Hugoniostat](../simulation/hugoniostat.md) finds a state at
a given pressure in a single run.

The example compresses copper, initially at 300 K and nearly zero pressure (0.2 GPa), to
four volumes:

<!-- skip-test -->
```python
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import shock_hugoniot
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])


def equilibrium(a, temperature):
    """The thermo of 256 atoms of lattice constant a at a temperature."""
    cell = build_crystal("fcc", a, elements="Cu", repeat=4)
    with MolecularDynamics(cell, copper, timestep=0.002) as md:
        md.velocities(2 * temperature, seed=1)
        md.run(2000, ensemble="nvt", temperature=temperature)
        equilibrated = len(md.thermo)
        md.run(10000, ensemble="nvt", temperature=temperature, thermo=10)
        return md.thermo[equilibrated:]


crystal = build_crystal("fcc", 3.645, elements="Cu", repeat=4)
cold = equilibrium(3.645, 300.0)
missing = 1.5 * units.BOLTZMANN * 300.0  # of the center of the atoms, which rests
before = (
    cold["total_energy"].mean() + missing,
    crystal.box.volume,
    cold["pressure"].mean()
    + 2 * missing / (3 * crystal.box.volume) * units.EV_PER_A3_TO_GPA,
)

temperatures, runs = [], []
for a, guesses in {
    3.50: (380.0, 480.0),
    3.42: (560.0, 700.0),
    3.34: (900.0, 1100.0),
    3.27: (1450.0, 1750.0),
}.items():
    for temperature in guesses:
        temperatures.append(temperature)
        runs.append(equilibrium(a, temperature))

shock = shock_hugoniot(crystal, before, temperatures, runs)
shock.pressure, shock.pressure_error  # GPa
shock.temperature, shock.temperature_error  # K
shock.shock_velocity / 10, shock.particle_velocity / 10  # km/s
shock.states  # a table of the runs
```

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.errorbar(shock.density, shock.pressure, yerr=shock.pressure_error, fmt="o-")
    left.set_xlabel("density (g/cm$^3$)")
    left.set_ylabel("pressure (GPa)")
    right.errorbar(
        shock.pressure, shock.temperature, yerr=shock.temperature_error, fmt="o-"
    )
    right.set_xlabel("pressure (GPa)")
    right.set_ylabel("temperature (K)")
    plot.save(fig, "images/shock-hugoniot-copper", formats=("png",))
```

![The Hugoniot of copper: pressure against density and temperature against pressure](images/shock-hugoniot-copper.png)

*Hugoniot of copper with an EAM potential, compressed equally along every axis. Left:
pressure against density. Right: temperature against pressure. The errors are smaller than
the symbols.*

The last column of the table checks these states with the
[Hugoniostat](../simulation/hugoniostat.md). It is the mean of three runs of 120 ps each,
which the example does not show.

| Density (g/cm³) | P (GPa) | T (K) | U<sub>s</sub> (km/s) | u<sub>p</sub> (km/s) | T of `"nphug"` at that P (K) |
|---|---|---|---|---|---|
| 9.844 | 18.61 | 430.8 ± 0.7 | 4.289 | 0.492 | 432.0 ± 0.4 |
| 10.552 | 36.34 | 627.1 ± 0.9 | 4.881 | 0.849 | 628.7 ± 0.4 |
| 11.328 | 59.93 | 999.1 ± 1.5 | 5.450 | 1.257 | 1000.1 ± 0.3 |
| 12.071 | 86.75 | 1580.5 ± 2.5 | 5.976 | 1.661 | 1580.2 ± 0.8 |

## Parameters

`shock_hugoniot(crystal, hugoniot, temperatures, runs, *, phases=None)`

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the atoms of the runs, for their number and masses. The volume does not matter |
| `hugoniot` | (float64, float64, float64) | | eV, Å³, GPa | the state before the shock: the internal energy E₀, the volume V₀ and the pressure P₀ of as many atoms as `crystal` has. The [`"nphug"`](../simulation/hugoniostat.md#parameters) ensemble takes the same values |
| `temperatures` | sequence of float64 | | K | the temperature of the thermostat in each run |
| `runs` | sequence of `polars.DataFrame` | | | the `thermo` of each run at constant volume, without its equilibration and with rows evenly spaced in time |
| `phases` | sequence of str | `None` | | the phase of each run, such as `"solid"` and `"liquid"`. The states of each phase are then found from its own runs only |

To keep a run, write it with `md.thermo.write_parquet("run.parquet")`, and read it back with
`polars.read_parquet`.

## Results

`shock_hugoniot` returns a `ShockHugoniot`. It has one state for each volume and phase, from
the largest volume to the smallest:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `volume`, `density` | (S,) float64 | Å³, g/cm³ | the volume of the cell and its density |
| `temperature`, `pressure` | (S,) float64 | K, GPa | the temperature and the pressure at which the equation holds |
| `energy` | (S,) float64 | eV | the internal energy of the cell there |
| `shock_velocity`, `particle_velocity` | (S,) float64 | Å/ps | the velocity of the shock, U<sub>s</sub> = V₀ √((P − P₀) / (M (V₀ − V))) with the mass M of the cell, and that of the material behind it, u<sub>p</sub> = U<sub>s</sub> (1 − V/V₀). They are NaN unless both the density and the pressure rise |
| `temperature_error`, `pressure_error`, `shock_velocity_error`, `particle_velocity_error` | (S,) float64 | as the values | the standard errors that come from the finite length of the runs |
| `curvature` | (S,) float64 | K | how far the temperature from a parabola through three runs is from that of a straight line between two. It is NaN with two runs |
| `phases` | tuple of str | | the phase of each state, each of them `None` if you gave no `phases` |
| `states` | `polars.DataFrame` | | one row for each run, with its means and their errors. `distance` is its energy minus that of the Hugoniot at its volume and pressure, in eV. `kinetic_missing` in eV and `correlation_time` in rows are explained below |

Where the runs at a volume do not enclose a state, its values are NaN.

## How it finds them

**The energy** of a run is the column `total_energy`. When the calculator has [electrons at
a temperature](../dft/warm-dense-matter.md), it is `internal_energy`.

**The kinetic energy.** In an `"nvt"` run the center of the atoms rests, so the kinetic
energy is that of 3N − 3 directions instead of 3N, and the pressure misses the same part. In
equilibrium the mean kinetic energy of N atoms is known: it is 3/2 N k<sub>B</sub>T at the
temperature of the thermostat. This value replaces the kinetic energy of the run in every
row, in the energy and in the pressure. `kinetic_missing` is what was added on average. The
E₀ and P₀ that you give must include this part as well, as in the example. In runs with
[path integrals](../simulation/pimd.md) the kinetic energy is an estimate of the quantum one
and is not replaced.

**The temperature.** With two runs the energy is interpolated by a straight line, and with
more by a parabola through the three nearest ones. The errors do not include that of the
interpolation. For the copper above at 60 GPa, runs at 800 and 1800 K gave a temperature 4 K
lower than runs at 900 and 1100 K. Choose temperatures close to the state, or give a third
one and see whether `curvature` is small enough.

**The errors** are computed from the autocorrelation time of each run. The energy and the
pressure are treated together, because they fluctuate together. A run that is shorter than
20 correlation times gives a warning.

**Two phases.** The energy jumps between a solid and a liquid, so a state that is found
between a run of each is neither. Give `phases` to keep them apart. When the runs at one
volume cross the Hugoniot more than once, a warning lists the states. The one that continues
those at the neighboring volumes is taken, or none when the neighbors do not decide.

**The pressure** is the mean over the three axes. This describes a liquid, or a solid
without strength. The [Hugoniostat along one axis](../simulation/hugoniostat.md) keeps the
shear stress.

## Errors

`shock_hugoniot` raises `InvalidParameter` when

- `hugoniot` is not three finite numbers with a positive volume;
- the numbers of runs, temperatures and phases differ, or a temperature is not positive;
- a run has fewer than two rows, its volume changes, or its kinetic energy belongs to
  another number of atoms than `crystal` has;
- two runs of one phase have the same volume and temperature.

It raises `MissingProperty` when a run lacks a column of `thermo`, or the crystal has
neither elements nor masses.

It warns when no state lies between the runs at a volume, and says whether to give higher or
lower temperatures. It also warns when the mean temperature of a run is not that of its
thermostat.
