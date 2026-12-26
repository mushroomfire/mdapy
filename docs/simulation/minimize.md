# Energy minimization

Before a simulation or a calculation of a property you often want the atoms at rest in the
nearest energy minimum. `minimize` moves them there, and can relax the box at the same time:

<!-- skip-test -->
```python
from mdapy.simulation import minimize

result = minimize(system, potential)  # the positions in a fixed box
result = minimize(system, potential, cell="full")  # and the box
result.system.box, result.stress  # the relaxed box and its stress in GPa
result = minimize(system, potential, cell="isotropic", pressure=10.0)
```

The method is FIRE 2.0 ([Guénolé et al. (2020)](../reference/references.md#guenole2020)), an
improved version of the fast inertial relaxation engine of [Bitzek et al.
(2006)](../reference/references.md#bitzek2006). It takes the same steps as `min_style fire`
of LAMMPS with its default settings.

`mdapy.simulation.minimize(system, calculator, *, max_force=1e-3, max_steps=1000, max_step=0.1, timestep=0.001, cell=None, pressure=0.0, max_stress=1e-2, save_every=None, callback=None, log=None, log_every=10, comm=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the starting configuration, with a `mass` or an `element` column. To keep atoms still along some directions, add a `movable` column, (N, 3) bool like the selective dynamics of VASP, that is False there |
| `calculator` | `Calculator` | | | computes the energy and the forces, and the virial when the box relaxes |
| `max_force` | float64 | 1e-3 | eV/Å | the minimization has converged when the force on every atom is smaller than this |
| `max_steps` | int32 | 1000 | | largest number of steps |
| `max_step` | float64 | 0.1 | Å | the largest distance that an atom moves along x, y or z in one step at its current velocity (LAMMPS `dmax`) |
| `timestep` | float64 | 0.001 | ps | the first time step of FIRE (the LAMMPS `timestep` in metal units) |
| `cell` | str | `None` | | how the box may change. See the table below |
| `pressure` | float64 | 0.0 | GPa | the external hydrostatic pressure, when the box relaxes |
| `max_stress` | float64 | 1e-2 | GPa | when the box relaxes, every relaxed component of the stress must also be this close to its target, which is −`pressure` on the diagonal and 0 off it |
| `save_every` | int32 | `None` | | keeps the configuration every this many steps in `frames`, together with the first and the last |
| `callback` | callable | `None` | | a function called after each step as `callback(step, system, energy, max_force)`. If it returns True the minimization stops |
| `log` | str, path or stream | `None` | | a file, which is overwritten, or a stream such as `sys.stdout`, to write a log to. See [below](#the-log) |
| `log_every` | int32 | 10 | | the number of steps between two rows of the log |
| `comm` | mpi4py communicator | `None` | | the processes that share the forces, by default all that MPI started. With `MPI.COMM_SELF` each process runs a minimization of its own. See [On many processes](processes.md#a-simulation-on-each-process) |

## Relaxing the box

`cell` says how the box may change. The atoms move with it. Along directions that are not
periodic, the box vectors stay as they are.

| `cell` | The box | Relaxed stress components |
|---|---|---|
| `None` | does not change | none |
| `"isotropic"` | is scaled by one factor | the mean of the diagonal |
| `"axes"` | is scaled by a factor of its own along each Cartesian axis | the diagonal |
| `"full"` | takes any strain, without rotation | all |
| `"c"` | keeps its first two vectors, while the third changes in length and direction | the stress on the plane of the first two vectors: the component along its normal and the two shears |

At a pressure $p$, `minimize` finds the minimum of the enthalpy $E + pV$. The stress of the
relaxed box is therefore $-p$ on the diagonal.

Use `"c"` for an interface between two crystals, such as a [grain
boundary](../properties/grain-boundary-energy.md). The plane of the interface keeps the
lattice of the crystals, while they can move apart and slide along each other. The pressure
then acts on that plane only. At the minimum, the stress along its normal is $-p$ and the
two shears on it are zero, and `max_stress` applies to these three components. The stresses
within the plane are whatever the fixed vectors impose. This mode needs a box that is
periodic along its third vector.

A box relaxation reaches the same minimum as `fix box/relax` of LAMMPS, but by another path,
because LAMMPS runs it with `min_style cg` instead of FIRE. LAMMPS also keeps its box in
restricted triclinic form, so the two boxes agree up to a rotation.

## Results

`minimize` returns a `MinimizeResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the last configuration, with `forces` and `atomic_energies` as columns, and `energy`, `virial` (eV) and `stress` (GPa) in `info` |
| `converged` | bool | whether the force on every atom fell below `max_force` and, when the box relaxes, every relaxed stress component came within `max_stress` of its target |
| `steps` | int32 | number of steps taken |
| `energy` | float64 | energy of the last configuration in eV |
| `max_force` | float64 | largest force on an atom of the last configuration in eV/Å |
| `stress` | (3, 3) float64 or `None` | stress of the last configuration in GPa, positive under tension; `None` when the calculator does not compute the virial |
| `frames` | tuple of `System` or `None` | with `save_every`, the configurations that were kept. Each is like `system`, with the step as `timestep` in `info`. `None` without `save_every` |

`stress` and `virial` are there whenever the calculator computes the virial, also when the
box does not change.

If the minimization reaches `max_steps` before it converges, `minimize` warns you with the
largest force that is left. You still get the last configuration, and `converged` is
`False`.

## Following a minimization

With `save_every` you keep configurations on the way to the minimum, and can write them as a
trajectory:

<!-- skip-test -->
```python
from mdapy.io import write

result = minimize(system, potential, cell="full", save_every=10)
write("relaxation.xyz", result.frames)
```

With `callback` you get the energy and the largest force after each step. In this example
every atom of a copper crystal is displaced at random by about 0.1 Å, and `minimize` relaxes
the crystal until the forces are below 1e-4 eV/Å:

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
shake = np.random.default_rng(0).normal(0, 0.1, (len(crystal), 3))
shaken = crystal.with_columns(positions=crystal["positions"] + shake)

steps = []  # step, energy and largest force after each step


def record(step, system, energy, max_force):
    steps.append((step, energy, max_force))


result = minimize(shaken, potential, max_force=1e-4, callback=record)
step, energy, force = np.array(steps).T

with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.semilogy(step, energy - result.energy)
    top.set_ylabel("Energy above the minimum (eV)")
    bottom.semilogy(step, force)
    bottom.set_ylabel("Largest force (eV/Å)")
    bottom.set_xlabel("Step")
    plot.save(fig, "images/minimize", formats=("png",))
```

![FIRE minimization of shaken copper](images/minimize.png)

*The energy above the minimum and the largest force during the minimization. Both fall by
orders of magnitude in 121 steps. Each kink is a step that went uphill: FIRE then goes back
half a step, stops the atoms and starts again with a shorter time step.*

### The log

`log` writes the minimization in the same format as the [log of molecular
dynamics](records.md#log). After a heading it has a row at the start, every `log_every`
steps and at the last step, and it ends with how the minimization ended. The columns are
`step`, `energy` (eV), `max_force` (eV/Å), `max_stress` (GPa) and `wall`, the time in
seconds. `max_stress` is the largest deviation of a relaxed stress component from its
target, and NaN when the box does not relax.

## The masses

FIRE moves the atoms as in molecular dynamics, so it needs masses. They change the path to
the minimum, but not the minimum. MDAPY takes them from the `mass` column or, without one,
from the standard atomic weights of the elements. LAMMPS takes them from its data file or,
for EAM, from the potential file. With the same masses, the time step control, the mixing of
the velocities and the half step back are those of LAMMPS.

## On many processes

Started with `mpirun`, the processes share the forces of MDAPY's own potentials. Each
process computes the atoms in its brick of the box, as the [dynamics on many
processes](processes.md) does, and then every process moves all the atoms. The result is the
same as on one process, apart from rounding. A [LAMMPS](potentials/lammps.md) potential is
split by LAMMPS itself. With any other calculator every process computes the whole system.
Only the main process writes the log.

## Errors

`minimize` raises `InvalidParameter` for:

- `max_force`, `max_step`, `timestep`, `save_every` or `log_every` that is not positive, or
  `max_stress` when the box relaxes;
- a negative `max_steps`;
- an unknown `cell`, or `"c"` in a box that is not periodic along its third vector;
- a calculator that does not compute the energy and the forces, or the virial when the box
  relaxes;
- a `log` that is neither a path nor a stream, that cannot be written, or that is also the
  log of the calculator;
- under MPI, processes that hold different systems or options, or a box that is [too thin
  for the bricks](processes.md#how-the-box-is-split) it is cut into.

It raises [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)
for a system with neither masses nor elements, and `CalculationFailed` when the energy or
the forces are not finite, for example because atoms overlap.

!!! quote "Please cite"
    [Guénolé et al. (2020)](../reference/references.md#guenole2020) and [Bitzek et al.
    (2006)](../reference/references.md#bitzek2006).
