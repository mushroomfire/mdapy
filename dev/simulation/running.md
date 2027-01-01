# Running molecular dynamics

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md)</p>

`MolecularDynamics` moves the atoms of a system in time. You give it a structure and a
[calculator](potentials/calculators.md) for the forces, tell it what temperature and
pressure to keep, and it returns the thermodynamic state along the way, the atoms at the
steps you ask for, and the system at the end.

The example below starts a copper crystal at 600 K, lets it settle at 300 K and zero
pressure (`"npt"`), and then runs it at 300 K in a fixed box (`"nvt"`):

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))  # 864 atoms

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, thermo=100)
    md.run(2500, ensemble="nvt", temperature=300, save_every=500)
    md.thermo  # polars DataFrame: step, time, temperature, energies, ...
    md.frames  # the atoms every 500 steps of the second run
    hot = md.system  # the atoms at the end, with velocities and images
```

`thermo` covers both runs, so one plot shows how the temperature and the lattice parameter
settle:

```python
from mdapy.visualization import plot

thermo = md.thermo
a = (thermo["volume"] / 216) ** (1 / 3)  # lattice parameter of the 6 x 6 x 6 cells
with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(thermo["time"], thermo["temperature"])
    top.set_ylabel("Temperature (K)")
    bottom.plot(thermo["time"], a)
    bottom.set_ylabel("Lattice parameter (Å)")
    bottom.set_xlabel("Time (ps)")
    for ax in (top, bottom):
        ax.axvline(10.0, color="0.5", linestyle="--")  # npt, then nvt
    plot.save(fig, "images/dynamics", formats=("png",))
```

![Temperature and lattice parameter in molecular dynamics](images/dynamics.png)

*The temperature and the lattice parameter of copper started at 600 K. Half of the kinetic
energy turns into potential energy at once, and the thermostat then keeps the temperature
at 300 K. The barostat expands the box from the lattice parameter at 0 K, 3.615 Å, to the
one at 300 K and zero pressure, 3.648 Å. After the dashed line the box is fixed (nvt).*

For a longer example, see [A copper cluster melting](../examples/cluster-melting.md), which
goes from the structure to the analysis.

To use another potential, change only the calculator. Here it is a universal
[MIRAP](potentials/mirap.md) model; any model that has an [ASE
calculator](potentials/ase-calculators.md) works in the same way:

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP

model = MIRAP("mirap-m-omat.txt.xz")
small = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
with MolecularDynamics(small, model, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="nvt", temperature=300, thermostat="langevin", seed=2)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, save_every=100)
```

## Where it runs

The calculator decides where the simulation runs. The calls stay the same.

- **On the processor**, unless you choose one of the two below. This suits systems from a
  few atoms to some hundred thousand. For larger ones, start the script with `mpirun` and
  [many processes](processes.md) share the system.
- **On the GPU**, with a potential made with `device="cuda"`. The whole simulation then
  stays on the card and can reach millions of atoms: see [On the GPU](gpu.md).
- **In LAMMPS**, with a [LAMMPS calculator](potentials/lammps.md). This gives you the
  potentials and fixes that MDAPY does not have: see [In LAMMPS](in-lammps.md).

MDAPY and LAMMPS agree step by step, except for the random forces of Langevin dynamics,
which each draws in its own way. A few features exist only in MDAPY's own dynamics. To use
them with a LAMMPS potential, pass `engine="mdapy"`: MDAPY then moves the atoms and [LAMMPS
computes the forces](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

In all three places, [controls](controls.md) can hold, move, push or heat groups of atoms,
deform the box, or indent and shock the crystal during a run.

## Atoms held still

To keep some atoms from moving for the whole simulation, give the system a `movable` column.
It is an (N, 3) bool array, like the selective dynamics of VASP: an atom does not move along
the directions where its value is False. The temperature then counts only the directions in
which atoms can move. This works in MDAPY's dynamics only, so a LAMMPS calculator needs
`engine="mdapy"`. A barostat moves these atoms with the box, so that they keep their place
relative to it.

## Open boundaries

When the box is not periodic along one of its vectors, atoms may leave it there, for
example when a free surface expands or a cluster evaporates. MDAPY keeps these atoms. The
box you get back, in `system` and in the frames, is enlarged to contain them, with a
margin of 1e-4 of the box vector, and is never smaller than the box you started with, as
with the boundary `m` of LAMMPS. The `volume` and `pressure` in `thermo` belong to this
enlarged box. To average over bins that stay in place whatever the box does, use the
[`bounds` of `SpatialBinning`](../analysis/spatial-binning.md#fixed-bins).

## Parameters

`mdapy.simulation.MolecularDynamics(system, potential, *, timestep=0.001, log=None, beads=1, comm=None, engine=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column (or, in MDAPY, a `mass` column), `velocities` in Å/ps when it has them, and a `movable` column (MDAPY only). In MDAPY the masses are those of the `mass` column if there is one, and otherwise the standard ones of the elements. LAMMPS takes the standard ones, or those of the potential's file, and a run with other masses in the column is refused |
| `potential` | calculator | | | the calculator of the interaction. It must compute energies and forces, and the virial when a barostat is used |
| `timestep` | float64 | 0.001 | ps | the time step |
| `log` | str, path or stream | `None` | | a file, which is overwritten, or a stream such as `sys.stdout`, to write the [log](records.md#log) of the runs to |
| `beads` | int32 | 1 | | the number of beads of the ring polymer of each atom, for quantum nuclei: see [Path integrals](pimd.md) |
| `comm` | mpi4py communicator | `None` | | the processes that share this simulation, by default all that MPI started. With `MPI.COMM_SELF` each process runs a simulation of its own: see [On many processes](processes.md#a-simulation-on-each-process) |
| `engine` | str | `None` | | the program that moves the atoms. `"mdapy"` works with any calculator, `"lammps"` with a LAMMPS calculator only. By default a LAMMPS calculator runs in LAMMPS and any other in MDAPY |

## Running

| Method or attribute | Meaning |
|---|---|
| `velocities(temperature, *, seed)` | gives the atoms random Gaussian velocities at a temperature in K, with no total momentum unless a `movable` column holds atoms. The same seed and atoms get the same velocities, whatever the positions |
| `run(steps, ...)` | runs `steps` time steps, with the parameters below |
| `iterate(steps, *, save_every, ...)` | runs like `run`, with the same parameters, and lets you loop over the atoms every `save_every` steps without keeping them in memory: see [Frames in files](records.md#frames-in-files) |
| `command(commands)` | passes one or several lines of commands to LAMMPS (LAMMPS only): see [In LAMMPS](in-lammps.md#lammps-commands) |
| `lammps` | the LAMMPS instance itself (LAMMPS only) |
| `close()` | ends the simulation and frees its resources; leaving the `with` block does it for you |

```text
md.run(
    steps,
    *,
    ensemble="nve",
    temperature=None,
    pressure=None,
    barostat="iso",
    thermostat="nose-hoover",
    thermostat_damping=None,
    barostat_damping=None,
    seed=None,
    keep_momentum=False,
    hugoniot=None,
    shock_velocity=None,
    msst=None,
    thermo=100,
    save_every=None,
    controls=None,
    progress=None,
    cancel=None,
    restart=None,
    restart_every=None,
)
```

| Parameter of `run` | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `ensemble` | str | `"nve"` | | `"nve"`, `"nvt"`, `"npt"` or `"nph"`, or for a shock `"nphug"` or `"msst"`: see [Ensembles](ensembles.md) |
| `temperature` | float64 or (float64, float64) | | K | the target of the thermostat for `"nvt"` and `"npt"`; two values, for the start and the end of the run, heat or cool the system. With `beads`, `"nve"` takes it too |
| `pressure` | float64 or (float64, float64) | | GPa | the target of the barostat for `"npt"`, `"nph"` and `"nphug"`; two values, for the start and the end, change it along the run (not for `"nphug"`) |
| `barostat` | str | `"iso"` | | how the box may change: `"iso"`, `"aniso"`, `"tri"`, `"xy"`, `"x"`, `"y"` or `"z"`: see [Barostats](ensembles.md#barostats) |
| `thermostat` | str | `"nose-hoover"` | | `"nose-hoover"`, a chain of thermostats, or `"langevin"`, friction and random forces: see [Thermostats](ensembles.md#thermostats) |
| `thermostat_damping` | float64 | 100 time steps | ps | the damping time of the thermostat, positive; with beads `math.inf` leaves the centroids free: see [Path integrals](pimd.md#parameters) |
| `barostat_damping` | float64 | 1000 time steps | ps | the damping time of the barostat, positive |
| `seed` | int32 | `None` | | seed of the random forces of Langevin dynamics, positive (at most 900000000 in LAMMPS). With `None` every run differs. Several runs with the same seed [continue one random sequence](ensembles.md#seeds-over-several-runs) |
| `keep_momentum` | bool | `False` | | with Langevin dynamics, make the random forces conserve the total momentum: see [Thermostats](ensembles.md#thermostats) |
| `hugoniot`, `shock_velocity`, `msst` | | `None` | | for `"nphug"` and `"msst"`: see [Hugoniostat](hugoniostat.md#parameters) and [Multiscale shock technique](msst.md#parameters) |
| `thermo` | int32 | 100 | | the number of steps between two records of the thermodynamic state; the start and the end are always recorded |
| `save_every` | int32 | `None` | | the number of steps between two copies of the atoms kept in `frames`; `iterate` requires it |
| `controls` | sequence | `None` | | `Hold`, `Move`, `AddForce`, `Langevin`, `Deform`, `AdaptiveTimestep`, `Switch`, `Wall`, `Indenter`, `ElectronicStopping`, `TwoTemperature`, `SpinLangevin`, `SwapAtoms`, `ChangeElements`, `ExchangeAtoms`, `ForceBias` or `Deposit`: what acts on the atoms, the box, the time step or the potential during the run: see [Groups and controls](controls.md) |
| `progress` | callable | `None` | | a function called as `progress(done, total)` with the steps run so far |
| `cancel` | `CancelToken` | `None` | | stops the run, which raises `Cancelled` |
| `restart` | str or path | `None` | | a file to write the whole state of the run to, every `restart_every` steps and at the end, so that it can be continued (MDAPY only): see [Restart](restart.md) |
| `restart_every` | int32 | 1000 | | the number of steps between two restart files |

A temperature or pressure with two values changes linearly over the whole run, however often
something is recorded. With Langevin dynamics and a barostat, the mass of the barostat is
computed from the temperature at the start.

## Starting velocities

If `system` has a `velocities` column, the simulation starts from it. `md.velocities`
replaces it with random velocities for all the atoms. When only some of the atoms should
move, or you want to add a velocity of your own, make the column yourself with
`thermal_velocities`: for the same seed it returns the velocities that `md.velocities` sets
in MDAPY's dynamics.

Here a flyer, the part of a copper crystal at x < 20 Å, is given a temperature of 300 K and
strikes the resting part at 1 km/s, which is 10 Å/ps:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics, thermal_velocities

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 4, 4))
flyer = crystal["positions"][:, 0] < 20.0
v = thermal_velocities(crystal, 300.0, seed=1, mask=flyer)
v[flyer, 0] += 10.0
with MolecularDynamics(crystal.with_columns(velocities=v), EAM.zhou(["Cu"])) as md:
    md.run(10)
```

| Parameter of `thermal_velocities` | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with a `mass` or an `element` column. Where a `movable` column is False the velocity is zero, and the total momentum is then not removed |
| `temperature` | float64 | | K | the temperature, zero or positive |
| `seed` | int32 | | | seed of the random numbers, positive |
| `mask` | (N,) bool | every atom | | the atoms that get velocities; their total momentum is zero, and the other atoms stay at rest |

It returns an (N, 3) float64 array in Å/ps. The velocities are Gaussian and scaled so that
the kinetic energy corresponds exactly to the temperature. For the n atoms of `mask` this
counts 3n − 3 directions, or with a `movable` column the directions that it leaves free.

### A knock-on atom

Radiation damage starts when a particle hits an atom of the crystal, the primary knock-on
atom, which then collides with others in a cascade. `set_pka` prepares this start. It gives
one atom, by default the one nearest the center of the box, a kinetic energy along a
direction, and does not touch the velocities of the others. Here a tantalum atom gets 5 keV
along [1 3 5] in a crystal of tantalum and tungsten at 300 K:

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.simulation import set_pka, thermal_velocities

crystal = build_crystal("bcc", 3.2, elements="W", repeat=(10, 10, 10))
kinds = np.resize(np.array(["Ta", "W"]), len(crystal))
crystal = crystal.with_columns(element=kinds)
warm = crystal.with_columns(velocities=thermal_velocities(crystal, 300.0, seed=1))
shot = set_pka(warm, 5000.0, (1, 3, 5), element="Ta")
```

| Parameter of `set_pka` | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with a `mass` or an `element` column |
| `energy` | float64 | | eV | the kinetic energy of the atom, positive |
| `direction` | (3,) float64 | | | the direction of its velocity; the length does not matter but must not be zero |
| `index` | int32 | the atom nearest the center | | which atom to choose |
| `element` | str | any | | without `index`, the atom of this element nearest the center |

It returns the system with a `velocities` column in Å/ps. If the system had no velocities,
those of the other atoms are zero. Distances to the center of the box are measured through
the periodic boundaries. The example [Radiation damage](../examples/radiation-cascade.md)
runs whole cascades.

## Results

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the atoms and the box as they are now, with `velocities` and `image` columns, and `timestep` and `time` in `info`. The other columns of the starting system are kept, except forces and energies, which would be out of date. The images continue from those of the starting system, so the unwrapped positions stay continuous over several simulations |
| `thermo` | polars `DataFrame` | the thermodynamic state of all the runs so far, one row per record |
| `frames` | tuple of `System` | the atoms kept by `save_every` in all the runs so far, each with the same columns as `system` |
| `step` | int64 | the number of the current time step |

[Records and frames](records.md#columns-of-thermo) lists the columns of `thermo`, including
those that some ensembles and controls add.

## Errors

| Raised by | Error | When |
|---|---|---|
| `MolecularDynamics` | `InvalidParameter` | a potential that is not a calculator; a time step that is not positive; a `log` that is neither a path nor a stream, or cannot be written; an `engine` other than `"mdapy"` and `"lammps"`, or `"lammps"` without a LAMMPS calculator; a LAMMPS calculator in MDAPY's dynamics on several processes; in LAMMPS, elements without an atom type, a `movable` column that holds atoms, a `mass` column that differs by more than 0.5 % from the masses in LAMMPS, or commands LAMMPS rejects |
| | `MissingProperty` | a system without elements; in MDAPY, only a system with neither masses nor elements |
| | `ImportError` | a LAMMPS calculator without the LAMMPS Python module |
| `velocities`, `thermal_velocities` | `InvalidParameter` | a negative temperature or a seed that is not positive; for `thermal_velocities`, a mask that is not one bool for each atom |
| `thermal_velocities` | `MissingProperty` | a system without masses or elements |
| `set_pka` | `InvalidParameter` | an energy that is not positive; a direction that is not three finite numbers, or is zero; an index that is not an atom; both `index` and `element`; an element no atom is |
| | `MissingProperty` | a system without masses or elements; `element` for a system without elements |
| `run`, `iterate` | `InvalidParameter` | a negative number of steps; an unknown ensemble, barostat or thermostat; a damping, `thermo`, `save_every` or `seed` that is not positive; `thermostat_damping=math.inf` without beads; `keep_momentum=True` without the `"langevin"` thermostat in `"nvt"` or `"npt"`, or with atoms held or moved |
| | | a `temperature` with `"nve"` (without `beads`) or `"nph"`, or a `pressure` with `"nve"` or `"nvt"`, because these ensembles do not control them. To give the atoms a temperature at the start, use `velocities` |
| | | a thermostat without a positive temperature or with no atom free to move; a barostat without a pressure, or in MDAPY with a calculator without virials, or for `"nph"` and `"nphug"` with atoms at zero temperature (no velocities) |
| | | a barostat in a box that is periodic neither in every direction nor along its first two vectors; `"x"`, `"y"` or `"z"` in a box that is not periodic along that axis, or whose first vector is not along x or second not in the xy plane |
| | | `"nphug"` with two pressures, a temperature, Langevin dynamics or a `Langevin` control, `"xy"` or a box that is not periodic; a `hugoniot` that is not three numbers with a positive volume, or that is given to an ensemble other than `"nphug"` and `"msst"`; the errors of `"msst"`, in [Multiscale shock technique](msst.md#errors) |
| | a warning | an option that the run does not use: a `thermostat` or `barostat` that the ensemble does not have, or a `seed` without the `"langevin"` thermostat |
| | `CalculationFailed` | in MDAPY, the energy or the forces stop being finite |
| `iterate` | `InvalidParameter` | no `save_every`. It checks its options at once and raises the other errors of `run` while you read its frames |
| `run`, `iterate`, `velocities`, `command` | `InvalidParameter` | called while the frames of an `iterate` are being read |
| `command` | `InvalidParameter` | in MDAPY; commands LAMMPS rejects |
| `lammps` | `InvalidParameter` | in MDAPY; after `close` |

!!! quote "Please cite"
    For the thermostats and the barostat of MDAPY's own dynamics:
    [Martyna et al. (1994)](../reference/references.md#martyna1994),
    [Shinoda et al. (2004)](../reference/references.md#shinoda2004)
    and [Tuckerman et al. (2006)](../reference/references.md#tuckerman2006).
    For Langevin dynamics:
    [Bussi and Parrinello (2007)](../reference/references.md#bussi2007).
