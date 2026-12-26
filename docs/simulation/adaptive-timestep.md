# Adaptive time step

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix dt/reset`</p>

An atom in a collision cascade starts with hundreds of electronvolts and slows down within a
fraction of a picosecond. A time step short enough for its start wastes time in the rest of
the run. A time step suited to the rest lets the atom move too far into its neighbors at the
start.

`AdaptiveTimestep` solves this. It is a [control](controls.md) of [molecular
dynamics](running.md) that sets the time step by the fastest atom, so that no atom moves
more than a given distance in a step.

In this example an atom near the middle of a copper crystal at 300 K receives 50 eV along [1
3 5]. The crystal then runs at constant energy for 1500 steps, once with an adaptive time
step that limits the moves to 0.05 Å, and once with a fixed time step of 2 fs:

```python
import numpy as np

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import AdaptiveTimestep

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=8)  # 2048 atoms
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, ensemble="nvt", temperature=300)
    warm = md.system

center = warm.box.matrix.sum(axis=0) / 2
atom = int(np.argmin(np.linalg.norm(warm["positions"] - center, axis=1)))
speed = np.sqrt(2 * 50.0 / (63.546 * units.AMU_A2_PER_PS2_TO_EV))  # Å/ps
velocities = warm["velocities"].copy()
velocities[atom] = speed * np.array([1, 3, 5]) / np.sqrt(35)
knocked = warm.with_columns(velocities=velocities)

runs = {}
for name, controls in (("adaptive", AdaptiveTimestep(0.05)), ("2 fs", None)):
    with MolecularDynamics(knocked, copper, timestep=0.002) as md:
        md.run(1500, ensemble="nve", thermo=10, controls=controls)
        runs[name] = md.thermo
```

The column `time` of `thermo` is the sum of the time steps, so the time step follows from
its differences:

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    thermo = runs["adaptive"]
    time = thermo["time"].to_numpy()
    steps = np.diff(time) / np.diff(thermo["step"].to_numpy())
    a.plot(time[1:], steps * 1000)
    a.set(xlabel="Time (ps)", ylabel="Time step (fs)", xlim=(0, 0.5), ylim=(0, None))
    for name, thermo in runs.items():
        energy = thermo["total_energy"].to_numpy()
        b.plot(thermo["time"], energy - energy[0], label=name)
    b.set(xlabel="Time (ps)", ylabel="Change of the total energy (eV)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/adaptive-timestep", formats=("png",))
```

![The time step of a copper crystal with a fast atom, and its total energy with an adaptive and a fixed time step](images/adaptive-timestep.png)

*a: Adaptive time step over time. It starts at 0.41 fs, the time in which the atom moves
0.05 Å at 123 Å/ps, and grows as the atom slows down. After 0.13 ps it reaches 2 fs, the
time step of `MolecularDynamics`, which is the upper limit. b: Change of the total energy.
With a fixed time step of 2 fs it jumps by 0.13 eV at the first collision and stays 0.025 eV
above its start. With the adaptive time step it stays within 0.02 eV.*

## Parameters

`AdaptiveTimestep(max_distance, *, min_timestep=None, max_timestep=None, every=1)` is passed
to `run` or `iterate` as `controls`.

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `max_distance` | float64 | | Å | the longest distance that an atom may move in a step |
| `min_timestep` | float64 | `None` | ps | the shortest time step; `None` for no lower limit |
| `max_timestep` | float64 | `None` | ps | the longest time step; `None` for the time step of `MolecularDynamics` |
| `every` | int32 | 1 | | number of steps after which the time step is set again |

## How it acts

- **The time step.** MDAPY sets it at the start of the run and at the end of every step
  whose number is a multiple of `every`. For each atom of mass $m$, velocity $v$ and force
  $f$ it computes $\min(d / |v|, \sqrt{2 d m / |f|})$, where $d$ is `max_distance`. If the
  move $v\,\delta t + f\,\delta t^2 / 2m$ is still longer than $d$, it shortens the time
  step in proportion. The shortest value of all atoms, kept within the limits, is the time
  step of the following steps.
- **Lower limit.** When `min_timestep` is longer than the time step that `max_distance`
  allows, `min_timestep` is used, and the fastest atoms move farther than `max_distance`. It
  must be shorter than the longest time step: than `max_timestep`, or than the time step of
  `MolecularDynamics` if you give none.
- **Time and baths.** `time` in `thermo` and in the frames is the sum of the time steps. The
  thermostat, the barostat and the Langevin baths use the current time step, and their
  damping times in ps do not change. The next run starts again from the time step of
  `MolecularDynamics`.
- **In LAMMPS** the control is `fix dt/reset` with `units box`. The runs agree with those of
  MDAPY step by step, except with a Langevin thermostat or bath: LAMMPS counts its friction
  and random forces among the forces on the atoms.
- **On the [GPU](gpu.md)** the time step is the same as on the processor.

## Errors

`AdaptiveTimestep` raises `InvalidParameter` for a `max_distance`, `min_timestep` or
`max_timestep` that is not positive, a `min_timestep` that is not shorter than
`max_timestep`, and an `every` that is not a positive integer. Without a `max_timestep`,
`run` and `iterate` raise it when `min_timestep` is not shorter than the time step of the
dynamics.

`run` and `iterate` raise it, in MDAPY and in LAMMPS, when

- `max_timestep` is `None` and `min_timestep` is not shorter than the time step of
  `MolecularDynamics`;
- a run has two `AdaptiveTimestep`, or one together with a [`Deform`](deformation.md), a
  moving [`Wall`](walls.md), a moving [`Indenter`](indentation.md) or atoms that a `Move`
  moves.
