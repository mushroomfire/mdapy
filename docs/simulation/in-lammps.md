# In LAMMPS

<p class="runs-on" markdown>**Runs on** [LAMMPS](https://www.lammps.org), stable_30Sep2026</p>

With a [LAMMPS calculator](potentials/lammps.md) the simulation runs in LAMMPS, while your
script keeps the same calls of `MolecularDynamics`. Use this when you need a potential or a
package that MDAPY does not have, or already have an input for LAMMPS. MDAPY translates each
run into the fixes of LAMMPS, which can run on several processes with MPI or on GPUs:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.simulation import MolecularDynamics

potential = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_mishin1.eam.alloy Cu", elements=["Cu"]
)
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(10000, ensemble="npt", temperature=300, pressure=0.0, thermo=100)
    md.command("compute peratom all pe/atom")  # any LAMMPS command between runs
```

Two examples go further. [Running LAMMPS from MDAPY](../examples/molecular-dynamics.md)
shows how to use several threads or a GPU, and for which tasks LAMMPS is better run
directly. [LAMMPS on many processes with MPI](../examples/mpi.md) uses MPI.

## What runs as which fix

| In MDAPY | In LAMMPS |
|---|---|
| `ensemble="nve"`, `"nvt"`, `"npt"`, `"nph"` | `fix nve`, `nvt`, `npt`, `nph` |
| `thermostat="langevin"` | `fix langevin` with `fix nve` or `fix nph` |
| `"nphug"`, `"msst"` | `fix nphug`, `fix msst` |
| [`Hold`](controls.md) | `fix setforce` |
| [`Move`](controls.md) | `fix move linear` |
| [`AddForce`](controls.md) | `fix addforce` |
| [`Langevin`](controls.md) | `fix langevin ... tally yes` on the group |
| [`Deform`](deformation.md) | `fix deform` |
| [`AdaptiveTimestep`](adaptive-timestep.md) | `fix dt/reset` |
| [`Wall`](walls.md) | `fix wall/reflect`; a moving wall is `fix wall/piston`, which exists only at the low side of z and moves up |
| [`Indenter`](indentation.md) | `fix indent` |
| [`ElectronicStopping`](electronic-stopping.md) | `fix electron/stopping` |
| [`TwoTemperature`](two-temperature.md) | `fix ttm`, [where it can](two-temperature.md#in-lammps) |
| [`Switch`](switching.md) | none. Use `engine="mdapy"` |
| [`SpinLangevin`](spin-lattice.md) | none. Add the potential of LAMMPS and a magnetic one in an `Overlay`, which runs in MDAPY's dynamics |
| [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) | none. It needs an `EAM`, a `NEP` or a `MIRAP` of MDAPY. LAMMPS has its own `fix atom/swap`, which you can define with `md.command` |
| [`ExchangeAtoms`](grand-canonical-monte-carlo.md#in-molecular-dynamics) | none. It needs an `EAM`, a `NEP` or a `MIRAP` of MDAPY. LAMMPS has its own `fix gcmc`, which you can define with `md.command`. In stable_30Sep2026 it does not subtract the embedding energy at zero density when it removes an atom: for an EAM potential where this energy is 5.4 eV we found 51 atoms instead of 6 |
| [`ForceBias`](force-bias.md#between-the-steps-of-molecular-dynamics) | none. Use `engine="mdapy"`, or define LAMMPS's own `fix tfmc` with `md.command` |
| [`Deposit`](deposition.md) | none. Use `engine="mdapy"` |

## A LAMMPS potential in MDAPY's dynamics

Some features exist only in MDAPY's own dynamics. To use them with a potential of LAMMPS,
pass `engine="mdapy"`. MDAPY then moves the atoms, and LAMMPS computes the forces, the
energy and the virial at each step. This adds:

- [path integrals](pimd.md) (`beads`) and the `movable` column;
- a `mass` column with other masses than those that LAMMPS takes, for example of isotopes;
- [`Switch`](switching.md), [`ForceBias`](force-bias.md#between-the-steps-of-molecular-dynamics)
  and [`Deposit`](deposition.md);
- a [`TwoTemperature`](two-temperature.md) that `fix ttm` cannot do: with a heat capacity, a
  conductivity or a coupling that depends on the temperature, together with an
  [`ElectronicStopping`](electronic-stopping.md) whose energy the electrons take, with
  coupled atoms of several masses, or in [a box with
  vacuum](two-temperature.md#in-a-box-with-vacuum);
- [walls](walls.md), and atoms [held](controls.md) along only some directions, in a box of
  any orientation;
- moving walls on any side;
- more than 24 controls in a run;
- [restart files](restart.md).

In this example a `movable` column keeps the bottom of a copper slab from moving along z,
which the LAMMPS engine refuses:

<!-- skip-test -->
```python
import numpy as np

z = crystal["positions"][:, 2]
movable = np.ones((len(crystal), 3), dtype=bool)
movable[z < 4.0, 2] = False  # the two bottom layers
slab = crystal.with_columns(movable=movable)
with MolecularDynamics(slab, potential, timestep=0.002, engine="mdapy") as md:
    md.velocities(600, seed=1)
    md.run(2000, ensemble="nvt", temperature=300)
```

The result is the same as with MDAPY's own EAM and the same potential file, apart from
rounding. There are some limits:

- The simulation runs on one process, and the processor moves the atoms.
- Each step is a `run 0` of LAMMPS, which builds its neighbor lists anew. With a fast
  potential such as EAM this is several times slower than the steps of LAMMPS itself. With
  an expensive one, such as a machine-learned potential, it is only a little slower. If
  LAMMPS can do the whole run, let it.
- `command` and `lammps` are not available.
- [HNEMD](../properties/hnemd.md) and [Green–Kubo](../properties/green-kubo.md) still need a
  potential of MDAPY, because they use the heat flux of each atom.

## The box and the units

LAMMPS runs in metal units, which are the units of MDAPY. MDAPY uses it through its Python
module, which you install as the [LAMMPS
documentation](https://docs.lammps.org/Python_install.html) describes. The calculator
contains the commands of the interaction, the element of each atom type and the command-line
arguments of LAMMPS, such as those of Kokkos.

The box may have any orientation and need not be periodic. MDAPY rotates it into the form
that LAMMPS needs and returns everything in the orientation of `system`. Along directions
that are not periodic, LAMMPS shrink-wraps the box, but never below the size of the box of
`system` (boundary `m`).

MDAPY's own dynamics treats the box in the same way. Only the moment at which an open box
grows differs: LAMMPS enlarges it when it builds its neighbor lists, MDAPY at each record.

## LAMMPS commands

For anything that MDAPY does not wrap there are two ways. `command(commands)` runs one or
several lines of LAMMPS commands between two runs, and `lammps` is the LAMMPS instance
itself. Fixes and computes that you define stay until you remove them. MDAPY removes its own
fixes at the end of each run.

## Frames from a dump

LAMMPS can write the frames itself, with a `dump`:

<!-- skip-test -->
```python
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.command(
        "dump frames all custom 500 frames.*.lammpstrj id element x y z vx vy vz\n"
        "dump_modify frames element Cu time yes"
    )
    md.run(5000, ensemble="nvt", temperature=300)
    md.command("undump frames")
```

A dump differs from the frames of `iterate` in three ways:

- **Order.** LAMMPS writes the atoms in the order in which it stores them, and this changes
  during the run. Each atom has an `id`, numbered from 1 in the order of `system`.
  [`AtomicDisplacement`](../analysis/displacement.md) and
  [`MeanSquaredDisplacement`](../analysis/msd.md) use it to match the atoms of different
  frames, and `frame.sort("id")` restores the order of `system`.
- **Orientation.** The positions are in the box of LAMMPS. They agree with those of `system`
  when the box starts at the origin, its first vector is along x and its second is in the xy
  plane, as `build_crystal` makes it.
- **Precision.** A dump writes six digits by default. `dump_modify` with
  `format float %.10g` writes more.

In most cases [`iterate`](records.md#frames-in-files) is the better choice. It works with
every file format that can hold several frames, and keeps the order and the orientation of
`system`, in LAMMPS and in MDAPY. A dump is better for a run on several processes with
[MPI](../examples/mpi.md), because with `iterate` each process receives all the atoms of
every frame.

## Errors

| Raised by | Error | When |
|---|---|---|
| `MolecularDynamics` with a LAMMPS calculator | `InvalidParameter` | an element has no atom type; a `movable` column holds atoms; the `mass` column differs by more than 0.5 % from the masses in LAMMPS; LAMMPS rejects the commands; with `engine="mdapy"`, the dynamics would run on several processes |
| | `ImportError` | the LAMMPS Python module is not installed |
| `run`, `iterate` | `InvalidParameter` | the LAMMPS engine cannot do what you ask for. Where `engine="mdapy"` can, the message says so |
| `command` | `InvalidParameter` | the simulation runs in MDAPY; LAMMPS rejects a command |
| `lammps` | `InvalidParameter` | the simulation runs in MDAPY; after `close` |

[Running](running.md#errors) lists the other errors.
