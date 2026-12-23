# Hugoniot of a shock

<p class="runs-on" markdown>**Runs on** the processor, from runs of [molecular dynamics](../simulation/running.md) of any calculator · [How it was checked](../dft/verification.md#the-hugoniot-of-a-shock)</p>

A steady shock leaves behind it matter whose internal energy E, volume V and pressure P
satisfy, with E₀, V₀ and P₀ before it,

$$
E - E_0 = \tfrac{1}{2} (P + P_0)(V_0 - V).
$$

`mdapy.properties.thermodynamics.shock_hugoniot(crystal, hugoniot, temperatures, runs)`
finds these states, the Hugoniot, from finished runs in equilibrium: at each volume, runs
at two or more temperatures, between which it finds the one where the equation holds. The
runs are independent, each a job of its own if it is long, and stay useful whatever the
reference state: they are points of the equation of state. This is the way for
[DFT](../dft/warm-dense-matter.md), where each run is dear and its electrons are at one
temperature; with a classical or machine-learned potential the
[Hugoniostat](../simulation/hugoniostat.md) finds a state in one run at a given pressure.

Copper at 300 K and no pressure, compressed to four volumes:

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
missing = 1.5 * units.BOLTZMANN * 300.0  # of the centre of the atoms, which rests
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

*The Hugoniot of copper with an EAM potential, compressed alike along every axis. The errors
are smaller than the symbols.*

| Density (g/cm³) | P (GPa) | T (K) | U<sub>s</sub> (km/s) | u<sub>p</sub> (km/s) | T of `"nphug"` at that P (K) |
|---|---|---|---|---|---|
| 9.844 | 18.61 | 430.8 ± 0.7 | 4.289 | 0.492 | 432.0 ± 0.4 |
| 10.552 | 36.34 | 627.1 ± 0.9 | 4.881 | 0.849 | 628.7 ± 0.4 |
| 11.328 | 59.93 | 999.1 ± 1.5 | 5.450 | 1.257 | 1000.1 ± 0.3 |
| 12.071 | 86.75 | 1580.5 ± 2.5 | 5.976 | 1.661 | 1580.2 ± 0.8 |

The last column is the mean of three runs of 120 ps with the
[Hugoniostat](../simulation/hugoniostat.md), a check that the example does not show.

## Parameters

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the cell of the runs, at any volume: its number of atoms and their masses |
| `hugoniot` | (float64, float64, float64) | | eV, Å³, GPa | the state before the shock, as [`"nphug"`](../simulation/hugoniostat.md#parameters) takes it: the internal energy E₀, the volume V₀ and the pressure P₀ of as many atoms as `crystal` has |
| `temperatures` | sequence of float64 | | K | the temperature of the thermostat of each run |
| `runs` | sequence of `polars.DataFrame` | | | the `thermo` of each run without its equilibration, at constant volume, the rows evenly spaced in time |
| `phases` | sequence of str | `None` | | the phase of each run, such as `"solid"` and `"liquid"`: the states of each are found from its own runs |

A run kept with `md.thermo.write_parquet("run.parquet")` is read back with
`polars.read_parquet`.

## Results

`ShockHugoniot` holds a state for each volume (and phase), from the largest volume to the
smallest:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `volume`, `density` | (S,) float64 | Å³, g/cm³ | the volume of the cell and its density |
| `temperature`, `pressure` | (S,) float64 | K, GPa | where the equation holds |
| `energy` | (S,) float64 | eV | the internal energy of the cell there |
| `shock_velocity`, `particle_velocity` | (S,) float64 | Å/ps | U<sub>s</sub> = V₀ √((P − P₀) / (M (V₀ − V))) with the mass M of the cell, and u<sub>p</sub> = U<sub>s</sub> (1 − V/V₀) |
| `temperature_error`, `pressure_error`, `shock_velocity_error`, `particle_velocity_error` | (S,) float64 | as the values | standard errors from the length of the runs |
| `curvature` | (S,) float64 | K | how far the temperature of the parabola through three runs is from that of the line between the two about it; NaN with two |
| `phases` | tuple of str | | the phase of each state, `None` without `phases` |
| `states` | `polars.DataFrame` | | a row for each run: its means and their errors, `distance` (eV), the energy less that of the Hugoniot at its volume and pressure, `kinetic_missing` (eV) and `correlation_time` (rows) |

## How it finds them

- **The energy** of a run is the column `internal_energy` where its calculator has
  electrons at a temperature ([`entropy_term`](../dft/warm-dense-matter.md)), else
  `total_energy`.
- **The kinetic energy.** The centre of the atoms rests in a run of `"nvt"`, so its
  kinetic energy is that of 3N − 3 directions, and its pressure lacks the same part. In
  equilibrium the kinetic energy of N atoms is known, 3/2 N k<sub>B</sub>T at the temperature of
  the thermostat: it takes the place of that of the run at every row, in the energy and in the
  pressure. `kinetic_missing` is what this added, zero on average where the
  centre moves as well. The E₀ and P₀ given need it too, as above. The kinetic energy of
  [path integrals](../simulation/pimd.md) is an estimator of the quantum one and stays.
- **The temperature** is where the parabola in T through the three nearest runs crosses the
  Hugoniot, or a line with two. The errors do not include that of the line: in the
  copper above at 60 GPa, runs at 800 and 1800 K put the state 4 K lower than those at 900
  and 1100 K. Enclose the state closely, or give a third temperature and compare
  `curvature` with the error wanted.
- **The errors** come from the autocorrelation time of each run, those of energy and
  pressure together, as both move with the atoms. A run shorter than 20 correlation
  times warns.
- **Between two phases** the energy jumps: a state found between a run of the solid and one
  of the liquid is neither. Give `phases`. Where the runs of a volume cross the Hugoniot
  more than once, the state that goes on from the neighboring volumes is taken with
  a warning that lists all of them, or none, NaN, where the neighbors do not tell.
- **The pressure** is the mean of the three axes: that of a liquid, or of a solid without
  strength. The [Hugoniostat along one axis](../simulation/hugoniostat.md) keeps the shear stress.

## Errors

`InvalidParameter` for a `hugoniot` that is not three numbers with a positive volume, other numbers
of temperatures or phases than of runs, a run whose volume changes or that has the
kinetic energy of another number of atoms, and two runs of one phase at the same volume and
temperature; `MissingProperty` for a run without the columns of `thermo`, and a crystal
without elements or masses. A volume between whose runs there is no state gives NaN and a
warning that says whether to go up or down in temperature.
