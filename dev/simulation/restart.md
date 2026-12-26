# Restart files

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · not [LAMMPS](in-lammps.md), which writes its own with `write_restart`</p>

!!! tip "With a LAMMPS potential"
    When LAMMPS moves the atoms, write its own restart files with
    `md.command("write_restart file")`. When MDAPY moves them,
    `MolecularDynamics(..., engine="mdapy")`, the restart files of this page work with a
    LAMMPS calculator too, and `MolecularDynamics.load(path, LAMMPS(...))` reads them. See
    [A LAMMPS potential in MDAPY's
    dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

A crash, a time limit or a power cut can stop a long run. With a restart file you continue
from the last saved step instead of from the beginning.
`run(..., restart="md.restart", restart_every=N)` writes the whole state of the dynamics
every N steps and at the end of the run:

<!-- skip-test -->
```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(crystal, potential, timestep=0.002, log="md.log") as md:
    md.velocities(300, seed=1)
    md.run(
        500_000,
        ensemble="npt",
        temperature=(300, 1500),
        pressure=0.0,
        restart="md.restart",
        restart_every=10_000,
    )
```

After a crash, `MolecularDynamics.load` reads the file. It needs the potential again,
because the file does not contain it. `resume` then finishes the interrupted run with its
settings, controls and temperature ramps, and after that you can go on with the rest of your
script:

<!-- skip-test -->
```python
md = MolecularDynamics.load("md.restart", potential, log="md.log")
md.step  # where the file was written
md.resume()  # the rest of the run, as if it had not stopped
md.close()
```

The resumed run is the same as one that never stopped, apart from rounding. MDAPY builds the
neighbor lists anew, so the forces are summed in another order.

You can also write the state between two runs, with `md.save("md.restart")`. The file that a
run writes at its end is of this kind as well. After loading such a file there is nothing to
resume, and you start the next run of your script.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `restart` | str or path | `None` | of `run` and `iterate`: the file. MDAPY replaces it only when the new one is complete, so a crash during writing leaves the previous file intact |
| `restart_every` | int32 | 1000 | the number of steps between two files, with `restart` |

`MolecularDynamics.load(path, potential, *, others=(), log=None, comm=None)` reads a file:

- `potential` is the potential of the dynamics. MDAPY checks only that it is of the same
  kind, such as an `EAM`, so make sure to give the same model.
- `others` are the other potentials that the runs use, such as the target of a
  [`Switch`](switching.md), in the order in which they first appeared.
- `log` is a log to continue. New lines are added at its end.
- `comm` are the processes that run the dynamics, as for [`MolecularDynamics`](running.md).
  Their number may differ from before.

`resume(*, progress=None, cancel=None)` finishes the run during which the file was written.

## What a file contains { #what-a-file-holds }

A restart file contains everything the dynamics needs, except the potential:

- the atoms with all their columns, the box, the time step, and the current step and time;
- the rows of `thermo` recorded so far;
- the variables of the thermostats and barostats, of [MSST](msst.md) and of the
  [Hugoniostat](hugoniostat.md);
- the state of every [control](controls.md), such as the deformation, walls, indenters, heat
  baths and the adaptive time step;
- the settings of the interrupted run and the number of steps it had done;
- how far each `seed` has come.

Because of the last item, the random forces of Langevin dynamics continue as if the run had
not stopped. MDAPY computes the noise of each atom from the seed, the index of the atom and
the number of draws so far, on the processor and the GPU alike. Later runs with the same
seed [continue its sequence](ensembles.md#seeds-over-several-runs) too.

The file does not contain the frames that `save_every` keeps in memory, so they are lost in
a crash. To keep them, write them to a file during the run with
[`iterate`](records.md#frames-in-files). After a crash that file ends at the last frame
written.

Only the version of MDAPY that wrote a file can read it. For safety, `load` accepts only
objects of MDAPY, NumPy arrays and polars tables, and refuses a file that contains anything
else.

## Errors

| Raised by | `InvalidParameter` when |
|---|---|
| `run`, `iterate` | `restart_every` is given without `restart`, or is not a positive integer; `restart` is not a path; the file cannot be written; the dynamics runs in LAMMPS |
| `save` | the file cannot be written; the dynamics runs in LAMMPS; the frames of an `iterate` are being read |
| `load` | the file cannot be read, or is not a restart file of this version of MDAPY; the potential is of another kind than the one of the file; `others` has too few potentials |
| `resume` | the file was written between two runs, so there is no run to finish |
