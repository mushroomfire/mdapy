# Melting point

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there · [LAMMPS](../simulation/in-lammps.md)</p>

`melting_point` computes the melting point of a crystal with the two-phase method. A solid
and a liquid share a box in [molecular dynamics](../simulation/running.md) at constant
enthalpy and pressure. The interface between them moves until both have the same
temperature, which is the melting point. You give a first guess of the temperature. When one
phase takes over the box, the guess was too far off, and the function tries again with a
better one.

The example is copper with the EAM potential of Mishin et al., from a guess of 1000 K:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import melting_point

potential = EAM("Cu_mishin1.eam.alloy", device="cuda")  # the file of LAMMPS
# the cell of four atoms on the processor: it is too small for the lists of the GPU
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"),
    EAM("Cu_mishin1.eam.alloy"),
    cell="full",
    max_stress=1e-4,
).system

result = melting_point(crystal, potential, 1000.0)
result.temperature, result.error  # 1324 K, 1.2 K
result.attempts  # how the search went
```

Plot the temperature and the fraction of solid atoms along the last run, to see that neither
drifts any more:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(result.time, result.temperatures)
    top.axhline(result.temperature, color="0.6", lw=0.8)
    top.set_ylabel("Temperature (K)")
    bottom.plot(result.fraction_time, result.fractions)
    bottom.set_ylabel("Solid fraction")
    bottom.set_xlabel("Time (ps)")
    plot.save(fig, "images/melting-point", formats=("png",))
```

![Temperature and fraction of solid atoms in the last 500 ps of a box of solid and liquid copper](images/melting-point.png)

*Temperature and fraction of solid atoms in the last stretch of the last run, for 16456
atoms of copper. The gray line is the melting point, 1324 K. The runs from 1000 and 1150 K
froze. The run from 1322 K kept both phases, but its temperature still moved by more than 3
K between stretches after five of them. The next run, from 1326 K, was steady after two. All
this took 51 minutes on one V100.*

## How a run goes

The crystal is repeated to about `num_atoms` atoms, in a box that is three times as long
along its third vector as along the others. The interfaces lie across this vector. Each run
then has four steps:

1. The crystal is brought to the temperature and the pressure, and its mean box is taken.
2. One half is held still by a [`Hold`](../simulation/controls.md). The other half is melted
   at constant volume, at twice the temperature. If its atoms have not moved by about the
   distance between neighbors, it is heated further.
3. The melted half is cooled to the temperature and settles there.
4. The crystal is released. After a short run at constant temperature and pressure, both
   halves run at constant enthalpy, in stretches of the length `coexistence`. There are at
   least two stretches and at most five. The run ends when the temperature is steady, both
   within the last stretch and compared with the stretch before.

A run that melts started too hot, and one that freezes started too cold. The next guess is
then 15 % lower or higher. Once there is a bound on either side, it is halfway between them.
When both phases remain, but one fills less than a fifth of the box or the temperature still
drifts, the next run starts at the temperature that this one was heading for.

A solid atom is recognized by [the order that its bonds share](../analysis/steinhardt.md)
with those of its neighbors. The number of neighbors is that of the first shell of the
crystal, for example 12 in fcc and hcp, 14 in bcc and 4 in diamond.

## Parameters

`melting_point(crystal, potential, temperature, *, pressure=0.0, num_atoms=16000, repeat=None, timestep=0.001, equilibration=10.0, coexistence=500.0, tolerance=3.0, max_runs=8, barostat_damping=None, seed=1, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the relaxed crystal, with an `element` column, periodic in every direction. The interfaces lie across its third vector |
| `potential` | `Calculator` | | | any calculator of energies, forces and virials. The dynamics run in MDAPY, or in LAMMPS with a [LAMMPS calculator](../simulation/potentials/lammps.md) |
| `temperature` | float64 | | K | the first guess of the melting point |
| `pressure` | float64 | 0 | GPa | the pressure |
| `num_atoms` | int32 | 16000 | | about how many atoms the box holds |
| `repeat` | (3,) int32 | | | how often `crystal` is repeated along its vectors, instead of `num_atoms`. An odd third number is raised by one |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | float64 | 10 | ps | the duration of each stage before the phases meet |
| `coexistence` | float64 | 500 | ps | the duration of each stretch with the two phases |
| `tolerance` | float64 | 3 | K | the temperature is steady when it changes by no more than this, from the third quarter of a stretch to the last and from one stretch to the next. When twice the statistical error is larger, that counts instead |
| `max_runs` | int32 | 8 | | the largest number of runs |
| `barostat_damping` | float64 | 1000 time steps | ps | the damping time of the barostat |
| `seed` | int32 | 1 | | the seed of the random numbers, positive |
| `progress` | callable | `None` | | is called as `progress(done, total)` with the steps so far and the largest number that `max_runs` runs could take |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which then raises `Cancelled` |

### Size and time

In a small box the temperature and the interfaces fluctuate too much. In a large box heat
needs longer to cross it, so `coexistence` must be longer. With a slow potential you may
have to use fewer atoms or a shorter time than the defaults, and the results then scatter
more. For the copper above, runs from guesses of 1000, 1327 and 1700 K gave:

| Atoms | `coexistence` (ps) | Melting point (K) |
|---|---|---|
| 4000 | 100 | 1328, 1333, 1326 |
| 4000 | 500 | 1321, 1322, 1321 |
| 16000 | 100 | 1321, 1322, 1320 |
| 16000 | 500 | 1325, 1323, 1325 |

The [free energies](free-energy.md) of 16384 atoms cross at 1326 K. The `error` of a result
is the statistical error of a single run, and it can be smaller than the scatter in this
table. To learn how accurate a melting point is, repeat the calculation with another `seed`.

## Results

`melting_point` returns a `MeltingPointResult`. All arrays are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperature` | float64 | K | the melting point, which is the mean temperature over the second half of the last stretch |
| `error` | float64 | K | the standard error of this mean, from blocks of the stretch |
| `pressure` | float64 | GPa | the pressure |
| `attempts` | tuple of `MeltingAttempt` | | every stretch of every run, in order |
| `time` | (S,) float64 | ps | the time of the records of the last stretch, counted from the start of the run at constant enthalpy |
| `temperatures` | (S,) float64 | K | the temperature at these times |
| `pressures` | (S,) float64 | GPa | the pressure at these times |
| `fractions` | (F,) float64 | | the fraction of solid atoms, ten times in the last stretch |
| `fraction_time` | (F,) float64 | ps | the times of the fractions |
| `system` | `System` | | the atoms at the end, with a boolean column `solid` |

A `MeltingAttempt` describes one stretch:

- `start` is the temperature in K at which its run started.
- `outcome` is `"melted"`, `"frozen"` or `"coexisting"`.
- `temperature` is the mean temperature in K over its second half.
- `fraction` is the fraction of solid atoms at its end.
- `drift` is the change of the mean temperature in K from its third quarter to its last.

## Errors

`melting_point` raises `InvalidParameter` when

- an option is invalid, or `potential` is not a calculator;
- the box is not periodic in every direction;
- one half of the crystal does not melt, however hot;
- none of the `max_runs` runs ends with two phases at a steady temperature;
- the dynamics fail.

It raises `MissingProperty` for a crystal without an `element` column, and `Cancelled` when
it is cancelled.

!!! quote "Please cite"
    [Morris et al. (1994)](../reference/references.md#morris1994) for the method.
