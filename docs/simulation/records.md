# Records and frames

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md)</p>

A run of [molecular dynamics](running.md) produces three kinds of results:

- the thermodynamic state, such as the temperature and the pressure, as a table in `thermo`;
- a log, a text file in which you can watch the progress of the run;
- the atoms, either kept in memory in `frames` or returned one frame at a time by `iterate`,
  so that you can write them to a file or analyze them at once.

## Columns of `thermo`

`thermo` is a polars `DataFrame` of all the runs so far. It has a row for the start of each
run, one for every `thermo` steps and one for the end. When a run starts where the last one
ended, that step has only one row. Columns that belong to one ensemble or control are null
in the rows of the other runs.

| Column of `thermo` | Type | Unit | Meaning |
|---|---|---|---|
| `step` | int64 | | time step number |
| `time` | float64 | ps | time |
| `temperature` | float64 | K | temperature, from the kinetic energy of 3N − 3 directions or, when a `movable` column or a control holds or moves atoms, of the directions that stay free |
| `potential_energy`, `kinetic_energy`, `total_energy` | float64 | eV | energies of all the atoms |
| `internal_energy` | float64 | eV | for electrons at a temperature, such as a [DFT with an `electron_temperature`](../dft/warm-dense-matter.md#free-energy-and-internal-energy). `total_energy` then contains the free energy of the electrons; this column is `total_energy` without their entropy term −TS |
| `pressure` | float64 | GPa | pressure; NaN in MDAPY when the calculator does not compute the virial |
| `volume` | float64 | Å³ | volume of the box |
| `stress` | (6,) float64 | GPa | stress in Voigt order xx, yy, zz, yz, xz, xy, positive under tension, in the axes of `system` |
| `hugoniot` | float64 | K | with `"nphug"` and `"msst"`: the distance of the state from the Hugoniot, which is the energy it lacks divided by N_f k_B, where N_f is the number of degrees of freedom. See [Hugoniostat](hugoniostat.md) |
| `shock_velocity`, `particle_velocity` | float64 | Å/ps | with `"nphug"`: the velocity of a steady shock that leads to this state, and the velocity of the matter behind it. `"msst"` records only the second |
| `rayleigh`, `lagrangian_position`, `msst_energy` | float64 | GPa, Å, eV | with `"msst"`. See [Multiscale shock technique](msst.md#parameters) |
| `<name>_force` | (3,) float64 | eV/Å | with a named [`Move`](controls.md), the force of the potential on its atoms. With a named [`Indenter`](indentation.md#parameters), the force of the atoms on the indenter |
| `<name>_energy` | float64 | eV | with a named [`Langevin`](controls.md), the heat it has given its group since the run began, negative when it took heat away. With a named `Indenter`, the energy of the indenter |
| `primitive_kinetic_energy`, `spring_energy`, `ring_polymer_energy` | float64 | eV | with `beads`. The energies, the temperature and the pressure are then those of the quantum estimators. See [Path integrals](pimd.md#results) |
| `electronic_loss` | float64 | eV | with an [`ElectronicStopping`](electronic-stopping.md), the energy that the atoms have given to the electrons since the run began |
| `electron_temperature`, `electron_energy` | float64 | K, eV | with a [`TwoTemperature`](two-temperature.md#results), the mean temperature of the electrons over the cells that contain them, and their energy |
| `magnetization`, `mean_moment`, `magnetic_energy`, `spin_temperature` | (3,) float64, float64, float64, float64 | μ<sub>B</sub>, μ<sub>B</sub>, eV, K | with [moving magnetic moments](spin-lattice.md#results): the mean moment vector of the atoms, the mean size of the moments, the energy of the moments and their temperature |
| `<name>_attempted`, `<name>_accepted` | int64 | | with a named [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics), the numbers of swaps attempted and accepted since the run began. Its `<name>_energy` is the potential energy that the swaps added |
| `<name>_energy` | float64 | eV | with a named [`ForceBias`](force-bias.md#between-the-steps-of-molecular-dynamics), the potential energy that its moves added since the run began |
| `<name>_sampled_temperature` | float64 | K | with a named `ForceBias`, the [temperature sampled](force-bias.md#choosing-the-largest-move) by its last round of moves, null before the first |
| `<name>_sweeps` | float64 | | with a named `SwapAtoms` that has a `max_distance`, how often each [pair of neighbors](swap-monte-carlo.md#swaps-of-neighbors) has been tried on average since the run began |
| `atoms`, `<name>_arrived`, `<name>_left` | int64 | | with a [`Deposit`](deposition.md#results), the number of atoms. With a named one, also the numbers of atoms that have arrived and that have been removed since the run began; its `<name>_energy` is the energy that both added |
| `atoms`, `<name>_n`, `<name>_inserted`, `<name>_removed` | int64 | | with an [`ExchangeAtoms`](grand-canonical-monte-carlo.md#in-molecular-dynamics), the number of atoms. With a named one, also the number of atoms of its element, and the numbers of atoms that came and went since the run began; its `<name>_energy` is the energy that they added |
| `<name>_lambda` | float64 | | with a named [`Switch`](switching.md), the value of λ |
| `<name>_difference` | float64 | eV | with a named `Switch`, the energy of the target minus the energy of the potential |

## Log

To follow a long run, give `MolecularDynamics` a `log`. It writes each line at once, so you
can watch the file in a terminal with `tail -f md.log`:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
copper = EAM.zhou(["Cu"])
with MolecularDynamics(crystal, copper, timestep=0.002, log="md.log") as md:
    md.velocities(600, seed=1)
    md.run(200, thermo=50)
```

```text
# MDAPY 2.2.0, molecular dynamics, 2026-11-19 13:29:02
# 500 atoms; box vectors 18.0750 18.0750 18.0750 Å long, periodic along a b c
# engine: MDAPY on the processor, 10 threads
# machine: Apple M5, 10 logical CPUs, 10 usable, 24.0 GB of memory
# potential: EAM(elements=('Cu',), cutoff=5.715751993501819)
# time step: 0.002 ps
#
# run 1: 200 steps, nve; thermo every 50
#     step        time   temperature    potential_energy    kinetic_energy        total_energy      pressure            volume      wall
         0      0.0000       600.000        -1769.991294         38.700444        -1731.290850      0.697585         5905.2042      0.00
        50      0.1000       256.824        -1747.829401         16.565321        -1731.264079      3.565728         5905.2042      0.02
       100      0.2000       324.699        -1752.217267         20.943354        -1731.273913      3.078099         5905.2042      0.03
       150      0.3000       307.193        -1751.084251         19.814151        -1731.270099      3.109218         5905.2042      0.04
       200      0.4000       301.119        -1750.691224         19.422382        -1731.268842      3.167338         5905.2042      0.06
# run 1: 200 steps in 0.06 s; 3340.2 steps/s, 1.67 million atom-steps/s, 577.2 ns/day
```

At the top the log describes the simulation:

- `engine` is what moves the atoms. This is MDAPY on the processor with its number of
  threads, MDAPY on a GPU with the memory, compute capability, multiprocessors and
  precision, or LAMMPS with its number of processes and its command-line arguments.
- `machine` is the processor, its number of logical CPUs, how many of them this process may
  use, and the memory, as `mdapy.show_versions()` reports them. Under MPI it is the machine
  of the main process.

Each run then writes its settings, the main columns of `thermo` every `thermo` steps, and at
the end its speed. The last column, `wall`, is the time in seconds since the run began. If a
run is cancelled or fails, the log says at which step it stopped.

Every line that is not a row of numbers starts with `#`, so `numpy.loadtxt("md.log")` reads
the rows of all the runs as one table. All calls of `run` and `iterate` of one
`MolecularDynamics` write to the same log, and `close` closes it. Under MPI only the main
process writes.

A calculator can have a log of its own, for example the
[DFT](../dft/logs.md#in-molecular-dynamics). Give it another file. MDAPY raises
`InvalidParameter` when both logs are the same file, because their rows have different
columns.

[Energy minimization](minimize.md) and the [nudged elastic band](neb.md) also write a log,
with the machine and the GPU of the potential at the top.

## Frames in files

The frames that `save_every` keeps stay in memory as long as the `MolecularDynamics` or its
`frames` exist. Each takes about 60 bytes per atom, so a hundred frames of a million atoms
need 6 GB.

For large systems or long runs use `iterate` instead. It runs like `run`, but returns each
frame when the run reaches it and keeps none. [`mdapy.io.write`](../structures/io.md) can
therefore write the frames to a file one at a time while the simulation continues, and
[`read_trajectory`](../structures/trajectory.md) reads them back in the same way:

<!-- skip-test -->
```python
import mdapy
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory

with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    frames = md.iterate(5000, save_every=500, ensemble="nvt", temperature=300)
    mdapy.io.write("frames.xyz", frames)  # one frame in memory at a time

cna = CommonNeighborAnalysis()
with read_trajectory("frames.xyz") as trajectory:
    for frame in trajectory:
        print(frame.info["time"], cna.compute(frame).counts()["fcc"])
```

You can also analyze the frames as they come, without a file:

<!-- skip-test -->
```python
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    for frame in md.iterate(5000, save_every=500, ensemble="nvt", temperature=300):
        print(frame.info["time"], cna.compute(frame).counts()["fcc"])
```

Each frame is a `System` like `md.system`. It has the box, the atoms in the order of the
starting system, and their velocities, images and other columns in full precision. `info`
contains the step and the time. This is the same in LAMMPS and in MDAPY.

The simulation advances only while you read the frames:

- It starts when you read the first frame, and it stops when you stop reading, for example
  with `break` in a `for` loop. The steps up to there are kept. If you have stored the
  iterator in a variable, call its `close()` to end the run.
- Until then, the same `MolecularDynamics` refuses another `run`, `iterate`, `velocities` or
  `command`.

Like `save_every` of `run`, `iterate` also returns the atoms at the start, unless the run
before already returned them. The frames of several runs in a row therefore contain each
step only once.

With a LAMMPS calculator you can also let LAMMPS write the frames, with a
[`dump`](in-lammps.md#frames-from-a-dump).

## Errors

- `log` raises `InvalidParameter` when it is neither a path nor a stream, or when the file
  cannot be written.
- `iterate` raises `InvalidParameter` without `save_every`. It checks its options when you
  call it, and raises the other errors of `run` while you read the frames.
- `run`, `iterate`, `velocities` and `command` raise `InvalidParameter` while the frames of
  an `iterate` are being read.

[Running](running.md#errors) lists the errors of `run`.
