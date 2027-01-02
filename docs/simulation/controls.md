# Groups and controls

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix setforce`, `move`, `addforce` and `langevin`</p>

!!! tip "With a LAMMPS potential"
    LAMMPS has two limits. Atoms held along only some directions need a box whose first
    vector is along x and whose second is in the xy plane, and a run accepts at most 24
    controls. To avoid both, pass `engine="mdapy"` to `MolecularDynamics`: MDAPY then moves
    the atoms and LAMMPS computes the forces. See [A LAMMPS potential in MDAPY's
    dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

Many simulations treat some atoms differently from the rest, for example a wall that is held
still, a grip that pulls, or a layer that is kept at a temperature. Controls do this. You
pass them to `run` or `iterate` in the list `controls`, and they act for that run only.

Four controls act on a group of atoms, which you choose with an (N,) bool mask over the
atoms of the system. This page explains them: `Hold` keeps atoms still, `Move` moves them at
a velocity, `AddForce` pushes them, and `Langevin` keeps them at a temperature. The other
controls act on the box, the time step, the potential or all the atoms, and each has a page
of its own, linked in the [table below](#controls).

Import the controls from their own module:
`from mdapy.simulation.controls import Hold, Move`.

As an example, shear copper between two walls at 300 K. The bottom wall is held. The top
wall moves along x at 0.2 Å/ps, which is 20 m/s, and MDAPY records the force of the crystal
on it:

```python
import numpy as np

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, Move

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 8))
crystal = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))
z = crystal["positions"][:, 2]
bottom, top = z < 5.0, z > z.max() - 5.0  # the walls, two layers of cells each
copper = EAM.zhou(["Cu"])

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2000, ensemble="nvt", temperature=300, controls=[Hold(bottom), Hold(top)])
    md.run(
        15000,
        ensemble="nvt",
        temperature=300,
        thermo=250,
        controls=[Hold(bottom), Move(top, (0.2, 0.0, 0.0), name="top")],
    )
    thermo = md.thermo
```

The column `top_force` of `thermo` is the force of the potential on the atoms of the top
wall. The shear stress of the crystal is the opposite force divided by the area of the wall.
The strain is the distance that the top wall has moved, divided by the distance between the
walls:

```python
from mdapy.visualization import plot

shear = thermo.filter(thermo["top_force"].is_not_null())
time = shear["time"].to_numpy() - shear["time"][0]
area = crystal.box.matrix[0, 0] * crystal.box.matrix[1, 1]
gap = crystal["positions"][top, 2].mean() - crystal["positions"][bottom, 2].mean()
strain = 0.2 * time / gap
stress = -np.stack(shear["top_force"])[:, 0] / area * 160.21766  # eV/Å³ to GPa

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(strain, stress, marker="o", markersize=3)
    ax.set(xlabel="Shear strain", ylabel="Shear stress (GPa)")
    plot.save(fig, "images/controls-shear", formats=("png",))
```

![Shear stress against shear strain of copper between two walls](images/controls-shear.png)

*The shear stress of copper against its strain, sheared along [100] on the (001) plane at
300 K. At first the stress rises by 68 GPa per unit strain. This is close to the elastic
constant C44 of this potential, 75 GPa at 0 K, which is lower at 300 K. At about 11 GPa the
crystal yields and the stress falls, then rises again as the wall moves on. Each point is
the force at a single step, so the vibrations of the atoms scatter it.*

## Controls

| Control | Meaning |
|---|---|
| `Hold(mask, *, directions="xyz")` | keeps the atoms still along the axes in `directions`, any of `"x"`, `"y"` and `"z"`. Their velocities along these axes are zero and forces do not move them, as with a `movable` column that is False there |
| `Move(mask, velocity, *, name=None)` | moves the atoms together at `velocity`, (3,) float64 in Å/ps in the axes of the system, whatever the forces on them. With a `name`, `thermo` records `<name>_force`, the force of the potential on them |
| `AddForce(mask, force)` | adds `force`, (3,) float64 in eV/Å in the axes of the system, to each atom |
| `Langevin(mask, temperature, *, damping=None, seed=None, name=None)` | a heat bath: applies friction and random forces to the atoms of the group, as the `"langevin"` thermostat of `run` does to every atom. With a `name`, `thermo` records `<name>_energy`, the heat in eV that the bath has given the group since the run began, negative when it took heat away |
| `Deform(*, xx=0.0, yy=0.0, zz=0.0, yz=0.0, xz=0.0, xy=0.0, kind="engineering")` | stretches, compresses or shears the box at constant strain rates and carries the atoms with it. See [Deformation](deformation.md) |
| `AdaptiveTimestep(max_distance, *, min_timestep=None, max_timestep=None, every=1)` | adapts the time step to the fastest atom, so that no atom moves more than `max_distance` in a step. See [Adaptive time step](adaptive-timestep.md) |
| `Switch(target, *, start=0.0, stop=1.0, name=None)` | turns the potential into another one during the run, for thermodynamic integration. See [Switching between potentials](switching.md) |
| `Wall(axis="z", *, side="low", position=None, velocity=0.0)` | a flat wall that reflects the atoms. It stands still or moves like a piston. See [Walls](walls.md) |
| `Indenter(shape="sphere", *, center=None, radius=None, axis=None, position=None, side=None, stiffness=10.0, velocity=None, name=None)` | a virtual indenter that pushes the atoms out of a sphere, a cylinder or the region beyond a plane. With a `name`, `thermo` records the force on it. See [Indentation](indentation.md) |
| `ElectronicStopping(stopping, *, min_energy=10.0, min_neighbors=1, mask=None)` | slows atoms above a kinetic energy by the friction of the electrons, and records the energy they lose. See [Electronic stopping](electronic-stopping.md) |
| `TwoTemperature(cells, heat_capacity, conductivity, coupling, *, temperature=None, density=None, mask=None, seed=None)` | gives the electrons a temperature of their own on a grid of cells, where they conduct heat and exchange it with the atoms. See [Two-temperature model](two-temperature.md) |
| `SpinLangevin(temperature, damping, *, longitudinal=None, precession=True, seed=None)` | a heat bath for the magnetic moments of a `SpinHamiltonian` or a magnetic model: damping and random fields at a temperature. See [Spin-lattice MD](spin-lattice.md) |
| `SwapAtoms(*, every, swaps, temperature=None, pairs=None, mask=None, max_distance=None, seed=None, name=None)` | Monte Carlo swaps of atoms: every `every` steps, atoms of different elements try to exchange their places, and the change of the energy decides whether they do. See [Monte Carlo swaps of atoms](swap-monte-carlo.md#swaps-in-molecular-dynamics) |
| `ChangeElements(*, every, changes, chemical_potentials, fractions=None, stiffness=None, temperature=None, mask=None, seed=None, name=None)` | Monte Carlo changes of element: every `every` steps, atoms try to become of another element at given chemical potentials, so the composition changes. See [Monte Carlo changes of element](semi-grand-monte-carlo.md#changes-in-molecular-dynamics) |
| `ExchangeAtoms(element, *, every, chemical_potential, trials=None, min_distance=1.0, temperature=None, seed=None, name=None)` | grand canonical Monte Carlo: every `every` steps, atoms of one element appear at random places and others disappear, at a given chemical potential. See [Grand canonical Monte Carlo](grand-canonical-monte-carlo.md#in-molecular-dynamics) |
| `ForceBias(*, every, moves, max_move, temperature=None, mask=None, seed=None, name=None)` | force-bias Monte Carlo: every `every` steps, all atoms make `moves` random moves drawn towards the forces on them. See [Force-bias Monte Carlo](force-bias.md#between-the-steps-of-molecular-dynamics) |
| `Deposit(elements, *, every, energy, atoms=1, angle=0.0, azimuth=None, position=None, seed=None, name=None)` | lets atoms arrive at a surface every `every` steps, and removes those that leave it. See [Deposition](deposition.md) |

All of them work in MDAPY's own dynamics, on the processor and on the [GPU](gpu.md).
`Switch`, `SpinLangevin`, `SwapAtoms`, `ChangeElements`, `ExchangeAtoms`, `ForceBias` and `Deposit` do
not work in LAMMPS.

The parameters of the four controls for groups are:

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `mask` | (N,) bool | | | the atoms of the group |
| `directions` | str | `"xyz"` | | the axes along which `Hold` keeps the atoms still |
| `velocity` | (3,) float64 | | Å/ps | the velocity at which `Move` moves the atoms |
| `force` | (3,) float64 | | eV/Å | the force that `AddForce` adds to each atom |
| `temperature` | float64 or (float64, float64) | | K | the temperature of a `Langevin` bath; two values are for the start and the end of the run |
| `damping` | float64 | 100 time steps | ps | the damping time of a `Langevin` bath |
| `seed` | int32 | `None` | | seed of the random forces of a `Langevin` bath, positive. With `None` every run differs. Several runs with the same seed [continue one sequence](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | a word, from which `thermo` names the column `<name>_force` or `<name>_energy` |

## How they act

The diagram of [a time step](ensembles.md#how-mdapy-integrates) shows where each control
acts.

**Held and moved atoms.** Their velocities are set at the start of the run and stay the
same. Neither the forces nor the thermostat change them.

**With a barostat.** Atoms held by `Hold` or by a `movable` column keep their place relative
to the box, so they move when the box changes. The pressure is that of all atoms, but its
kinetic part counts only the directions along which atoms can move. A barostat does not work
with `Move`, because the changing box would carry the wall with it, and in LAMMPS not with
`Hold` either.

**With a `Deform`.** Atoms held by `Hold` or by a `movable` column are carried with the box
like all the others. Held along x, y and z, they stay at the same fractions of the box
vectors, and their velocities stay zero. `Move` does not work with a `Deform`.

**Temperature.** The temperature in `thermo`, which the thermostat also controls, counts
only the directions along which atoms can move, without those that a control or a `movable`
column holds or moves. As the total momentum is not conserved in such a run, no three
directions are subtracted for it. The kinetic and total energies in `thermo` include all the
atoms.

**Recorded forces.** `<name>_force` is the force of the potential alone, in eV/Å in the axes
of the system. Forces that other controls add are not in it. The column is null in the rows
of runs without that control.

**Added forces.** The force of an `AddForce` does work on the atoms but does not enter the
virial, so `pressure` and `stress` contain only the potential and the velocities.

**Heat baths.** `Langevin` controls replace the thermostat of the run, so use them with
`"nve"` or `"nph"`. For example, a hot bath at one end of a crystal and a cold one at the
other drive heat through it, or a layer at the border takes up the heat of a collision
cascade. The energy of the atoms changes by the heat that the baths give, apart from the
error of the integrator.

**Order.** The order of the controls in the list does not matter. In each step MDAPY applies
them in this order:

1. The baths act for half a step. The atoms of a [`TwoTemperature`](two-temperature.md)
   exchange heat with the electrons for half a step.
2. The atoms move, and [walls](walls.md) reflect those that crossed them. [Magnetic
   moments](spin-lattice.md) turn in this part too, and a `SpinLangevin` acts on them there.
3. The potential computes the forces, a [`Switch`](switching.md) mixes them with those of
   its target, and MDAPY records the force on each named group of `Move`.
4. [Indenters](indentation.md), [electronic stopping](electronic-stopping.md) and `AddForce`
   add their forces.
5. `Hold` and `Move` remove the forces on their atoms.
6. The baths and the `TwoTemperature` act for the second half of the step. Then the
   electrons conduct heat.

A [`Deposit`](deposition.md) acts before all this, and there a `Switch` also sets its λ.
`SwapAtoms`, `ChangeElements`, `ExchangeAtoms`, `ForceBias`, `Deform` and `AdaptiveTimestep` act at the
end of the step, in this order. The [diagram](ensembles.md#how-mdapy-integrates) shows the whole step.

**In LAMMPS.** `Hold` becomes `fix setforce` with `velocity set`, `Move` becomes
`fix move linear`, `AddForce` becomes `fix addforce` and `Langevin` becomes `fix langevin`.
The fix of the ensemble acts on the atoms that move freely, and its temperature counts the
same directions as in MDAPY. MDAPY defines the indenters and the added forces first, because
LAMMPS applies its fixes in the order of their definition. The run agrees with one in MDAPY
step by step, except with a `Langevin` bath. LAMMPS draws other random forces, so there the
two agree in their averages.

**On the GPU.** The controls do the same as on the processor. A `Langevin` bath with the
same `seed` also draws the same random numbers on both.

## Errors

The controls themselves raise `InvalidParameter` for:

- a mask that is not (N,) bool, or `directions` other than some of x, y and z;
- a velocity or a force that is not three finite numbers;
- a temperature or a damping that is not positive, or a seed that is not a positive integer;
- a name that is not a word.

`run` and `iterate` raise `InvalidParameter` for:

- something in `controls` that is not one of the controls above;
- a mask for another number of atoms;
- an atom that is both held and moved, is moved by two controls, is in two baths, or is
  moved and in a bath;
- two controls with the same name;
- atoms moved by `Move` with a barostat or a `Deform`, in LAMMPS also held atoms with a
  barostat;
- a `Langevin` bath with `"nvt"`, `"npt"` or `"nphug"`, and any control with `"msst"`;
- on the GPU, more than 31 groups in one run, counting those of `Move`, of `Langevin` and
  the `mask` of an `ElectronicStopping` or a `TwoTemperature`;
- in LAMMPS, more than 24 controls, or atoms held along some directions in a box whose first
  vector is not along x or whose second is not in the xy plane.

The pages of the other controls list the errors of those controls.
