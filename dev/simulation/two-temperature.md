# Two-temperature model

<p class="runs-on" markdown>**Runs on** the processor, on many processes · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix ttm`, with a heat capacity, a conductivity and a coupling that do not change with the temperature, atoms of one mass and atoms in every cell</p>

!!! tip "With a LAMMPS potential"
    LAMMPS's `fix ttm` takes a heat capacity, a conductivity and a
    coupling that do not change with the temperature, atoms of one mass and a box with
    atoms in every cell of the grid, and no energy of an `ElectronicStopping`. For the rest, a LAMMPS calculator runs in MDAPY's dynamics
    with `MolecularDynamics(..., engine="mdapy")`, LAMMPS computing the forces. See [A LAMMPS potential in MDAPY's dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

`TwoTemperature`, a [control](controls.md) of a run of
[molecular dynamics](running.md), gives the electrons of a metal a temperature of their
own on a grid of cells over the box. The electrons of each cell conduct heat to the
cells beside them and exchange it with the atoms in the cell, which they heat when they
are hotter and cool when they are colder. A pulse of a laser shorter than a picosecond
heats the electrons first and the atoms after them, and the electrons of a cascade of
radiation damage take the energy of the fast atoms by
[electronic stopping](electronic-stopping.md), carry it away and give part of it back:
the potential alone describes neither.

A nickel bar whose electrons are at 3000 K in a slab across its middle and at 300 K
elsewhere, as a short pulse leaves them, with the heat capacity γT and the conductivity
of the electrons of nickel, both changing with their temperature:

```python
import numpy as np

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import TwoTemperature

nickel = EAM.zhou(["Ni"])
bar = build_crystal(
    "fcc", 3.52, elements="Ni", repeat=(4, 4, 48)
)  # 3 072 atoms, 169 Å long
with MolecularDynamics(bar, nickel, timestep=0.001) as md:
    md.velocities(600, seed=1)
    md.run(500, ensemble="nvt", temperature=300)
    warm = md.system

cells = (1, 1, 24)  # 7 Å along the bar
temperatures = np.array([10.0, 30000.0])  # K
heat_capacity = (temperatures, 1065.0 * temperatures)  # J/(m³ K)
conductivity = (temperatures, 91.0 * temperatures / 300.0)  # W/(m K)
coupling = 3.6e17  # W/(m³ K)
start = np.full(cells, 300.0)
start[:, :, 10:14] = 3000.0

profiles = {0.0: start[0, 0]}
with MolecularDynamics(warm, nickel, timestep=0.001) as md:
    for k, at in enumerate((0.02, 0.1, 0.5, 3.0)):  # ps
        electrons = TwoTemperature(
            cells, heat_capacity, conductivity, coupling,
            temperature=start if k == 0 else None, seed=k + 1,
        )  # fmt: skip
        md.run(round(at / 0.001) - md.step, thermo=10, controls=[electrons])
        profiles[at] = md.electron_temperatures[0, 0]
    thermo = md.thermo
```

Each run after the first takes up the grid of the electrons where the run before it
left them, so that `md.electron_temperatures` gives the grid at each time. `thermo`
records the energy of the electrons, `electron_energy`, beside the total energy of the
atoms:

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    z = (np.arange(cells[2]) + 0.5) * warm.box.matrix[2, 2] / cells[2] / 10  # nm
    for at, profile in profiles.items():
        a.plot(z, profile, drawstyle="steps-mid", label=f"{at:g} ps")
    a.set(
        xlabel="Position along the bar (nm)", ylabel="Temperature of the electrons (K)"
    )
    a.legend()
    time = thermo["time"]
    electrons = thermo["electron_energy"]
    atoms = thermo["total_energy"] - thermo["total_energy"][0]
    b.plot(time, electrons - electrons[0], label="Electrons")
    b.plot(time, atoms, label="Atoms")
    b.set(xlabel="Time (ps)", ylabel="Energy gained (eV)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/two-temperature", formats=("png",))
```

![The temperature of the electrons along a nickel bar at times after a hot slab, and the energy the electrons lost and the atoms gained over time](images/two-temperature.png)

*a: The temperature of the electrons of each cell: those of the slab conduct their heat
along the bar within a tenth of a picosecond, and then cool together. b: The atoms take
the heat over picoseconds, 122 eV in 3 ps, as much as the electrons lose.*

## In a box with vacuum

Only the cells with atoms hold electrons, so that a film, a wire, a particle or a target
that a laser ablates may stand in a box with vacuum. A nickel film 11 nm thick, whose
electrons a pulse has heated from its left face, in a box twice as long, with the metal
of the example above:

```python
film = build_crystal("fcc", 3.52, elements="Ni", repeat=(4, 4, 30))  # 1 920 atoms
box = film.box.matrix.copy()
box[2, 2] *= 2  # vacuum around it, 211 Å in all
film = film.with_columns(positions=film["positions"] + [0.0, 0.0, 50.16])
film = film.with_box(mdapy.Box(box))
with MolecularDynamics(film, nickel, timestep=0.001) as md:
    md.velocities(600, seed=2)
    md.run(500, ensemble="nvt", temperature=300)
    film = md.system

cells = (1, 1, 30)  # 7 Å
z = (np.arange(30) + 0.5) * box[2, 2] / 30
start = np.full(cells, 300.0)
start[0, 0] += 9000.0 * np.exp(-np.maximum(z - 49.28, 0.0) / 30.0)

profiles = {}
with MolecularDynamics(film, nickel, timestep=0.001) as md:
    for k, at in enumerate((0.001, 0.02, 0.2, 3.0)):  # ps
        electrons = TwoTemperature(
            cells, heat_capacity, conductivity, coupling,
            temperature=start if k == 0 else None, seed=k + 1,
        )  # fmt: skip
        md.run(round(at / 0.001) - md.step, thermo=10, controls=[electrons])
        profiles[at] = md.electron_temperatures[0, 0]
    thermo = md.thermo
print(np.isfinite(profiles[0.001]).sum(), np.isfinite(profiles[3.0]).sum())
```

```python
with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    for at, profile in profiles.items():
        a.plot(z / 10, profile, drawstyle="steps-mid", label=f"{at:g} ps")
    a.set(xlabel="Position (nm)", ylabel="Temperature of the electrons (K)")
    a.set(xlim=(0, box[2, 2] / 10))
    a.legend()
    time = thermo["time"]
    electrons = thermo["electron_energy"]
    atoms = thermo["total_energy"] - thermo["total_energy"][0]
    b.plot(time, electrons - electrons[0], label="Electrons")
    b.plot(time, atoms, label="Atoms")
    b.plot(time, electrons - electrons[0] + atoms, label="Both")
    b.set(xlabel="Time (ps)", ylabel="Energy gained (eV)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/two-temperature-film", formats=("png",))
```

![The temperature of the electrons across a nickel film in vacuum at times after a pulse has heated one face, and the energy of the electrons, of the atoms and of both over time](images/two-temperature-film.png)

*a: The temperature of the electrons of the cells that hold them: the heat spreads to
the far face within 0.2 ps and stops there, the vacuum taking none. The hot film
expands, and by 3 ps a cell more on each side holds electrons, 17 for the 15 of the
start. b: The electrons give the atoms 342 eV in 3 ps; the two together keep their energy
to 0.1 eV, the error of the time step.*

- A cell holds electrons while it has a tenth at least of the atoms of a cell of the
  material, and one at least, the rule of
  [Ivanov and Zhigilei (2003)](../reference/references.md#ivanov2003). All the atoms
  count, those that `mask` leaves out too: the electrons of a layer that is held or
  thermostatted go on conducting.
- No heat crosses a face to a cell without electrons, and the atoms in such a cell,
  a vapour, feel no friction and no random force of electrons.
- After each step the cells are counted again. One that gains its electrons shares the
  energy of the nearest cells that hold them: a cell beside one other takes half of its
  energy, and one between two a third of each. One that loses its electrons gives their
  energy in equal parts to the nearest cells that hold them. The atoms and the electrons
  together keep their energy through every change; a layer that flies through the grid
  takes its electrons along.
- The rate of the coupling is that of the density of the material, which is `density`
  or, without it, that of the atoms in the cells they fill at the start. Runs that go on
  from the grid of the last (`temperature=None`) in the same box, and restart files, keep
  it, wherever the atoms went. It is exact for surfaces on the faces of cells, and lower by up to a
  cell in the length of the film for surfaces inside them: give `density`, 0.0917 1/Å³
  for nickel, for a film of a few cells, a porous target or atoms that have already
  spread at the start.
- `md.electron_temperatures` is NaN in the cells without electrons, and
  `electron_temperature` is the mean over the others.
- A cell has the heat capacity and the conductivity of a full cell however many atoms it
  holds from a tenth on. When a surface moves into a new cell, the electrons of its last
  cell spread over two, their temperature falls there until conduction evens it out,
  and the film gains the heat capacity of a cell of electrons. Take several cells across
  a film, with tens of atoms or more in each: small cells whose faces lie on planes of
  atoms gain and lose their electrons by the vibrations alone.
- With a LAMMPS calculator it needs `MolecularDynamics(..., engine="mdapy")`: `fix ttm`
  gives every cell electrons, and the LAMMPS engine refuses a run whose cells do not all
  hold them at the start. In a run that starts with every cell filled, `fix ttm` keeps
  the electrons of cells that empty later.

## Parameters

`TwoTemperature(cells, heat_capacity, conductivity, coupling, *, temperature=None,
density=None, mask=None, seed=None)`, given to `run` or `iterate` by `controls`, one in a run, with the
ensemble `"nve"`.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cells` | (3,) int32 | | | `(nx, ny, nz)`, the cells of the grid along x, y and z, each the box divided evenly |
| `heat_capacity` | float64 or tuple | | J/(m³ K) | the heat capacity of the electrons per volume, positive; or `(temperatures, values)`, a table of two or more positive ascending temperatures in K and the heat capacity at each, linear in between and the value of the nearest end beyond |
| `conductivity` | float64 or tuple | | W/(m K) | the thermal conductivity of the electrons, 0 or more; or a table as `heat_capacity` |
| `coupling` | float64 or tuple | | W/(m³ K) | the coupling of the electrons and the atoms, G, positive; or a table of it with the temperature of the electrons, as `heat_capacity` |
| `temperature` | float64 or (nx, ny, nz) float64 | `None` | K | the temperature of the electrons at the start, of every cell or of each; `None`, the grid the last run with a `TwoTemperature` left, of the same cells; the values of cells without atoms are not used |
| `density` | float64 | `None` | 1/Å³ | the atoms of the material per volume, positive, those that `mask` leaves out too; `None`, that of the atoms in the cells they fill at the start, or of the last run where its grid goes on in the same box |
| `mask` | (N,) bool | `None` | | the atoms coupled to the electrons; `None`, every atom |
| `seed` | int32 | `None` | | the seed of the noise of the coupling, positive; `None`, a random one; the runs with a seed draw [one sequence](ensembles.md#seeds-over-several-runs) |

## Results

| Column of `thermo` | Type | Unit | Meaning |
|---|---|---|---|
| `electron_temperature` | float64 | K | the mean temperature of the electrons over the cells that hold them |
| `electron_energy` | float64 | eV | the energy of the electrons of all the cells |

Both are null in runs without a `TwoTemperature`. `md.electron_temperatures`, (nx, ny,
nz) float64 in K, is the grid at the end of the last run with one, NaN in the cells
without electrons, `None` before; a restart file keeps it.

## How it acts

- The electrons of a cell hold the energy $u = \int_0^{T_e} C_e(T)\, dT$ per volume,
  and their temperature $T_e$ follows from $u$.
- They conduct heat by $\partial u / \partial t = \nabla \cdot (\kappa_e \nabla T_e)$,
  in finite differences between the cells beside each other, the conductivity between
  two cells the mean of theirs, periodic along every direction, and none across a face to
  a cell without electrons. As LAMMPS's `fix ttm`,
  a step of the dynamics takes as many steps of conduction as keep them stable.
- Each coupled atom in a cell feels the friction and the random force of a Langevin
  bath at the temperature of the electrons of its cell, at the rate
  $\Gamma = G / (3 n k_B)$, $n$ the coupled atoms per volume at the start, in the
  part of the material that holds them:
  on average the atoms of a cell gain $G\, (T_e - T)$ per volume, $T$ their
  temperature. Half the bath acts at the start of a step and half at its end; the
  energy the atoms gain the electrons of the cell lose, exactly, so that the atoms and
  the electrons together keep their energy.
- With a table of the coupling, the atoms of a cell relax at the rate of
  $G(T_e)$ of the temperature of its electrons at the start of the step, in both halves
  of the step. A table whose values are all the same acts as the number.
- With a `mask` of a region, as all but a layer that a `Langevin` bath holds at its
  temperature, $n$ is the density of the material, and the coupled atoms relax as in a
  box that is all coupled. With a `mask` of one element of an alloy, $n$ is the density of
  that element: its atoms alone exchange the heat $G\, (T_e - T)$ of the volume, and
  relax the faster the fewer they are. A region is told from a dilute element by the cells
  without coupled atoms that would have five or more: a `mask` of a region needs cells of
  more atoms than that.
- With an [`ElectronicStopping`](electronic-stopping.md) in the same run, the energy
  each atom loses to the stopping goes to the electrons of its cell.
- The heat capacity and the conductivity of the electrons of a metal are often
  $C_e = \gamma T_e$ and $\kappa_e = \kappa_0 T_e / T$, as in the example; tables of
  both with their temperature give them over a wider range, and a table of the coupling
  the change of $G$ where the electrons are hot enough to excite the d bands
  ([Lin et al. (2008b)](../reference/references.md#lin2008b)).
  [`hot_electrons`](../dft/hot-electrons.md) computes the tables of the heat capacity
  and of the coupling of a crystal with the DFT calculator, and its `table` gives them
  in these units; [`electron_phonon`](../dft/electron-phonon.md) computes the coupling
  of a metal from first principles.
- The box must be orthogonal and periodic in every direction, and its volume fixed:
  only the ensemble `"nve"`, without a `Deform`.
- On the [GPU](gpu.md) it acts on the device, which sums the energies of each cell in
  fixed point, so that its runs repeat; with the same seed they are those of the
  processor, to the rounding. On [many processes](processes.md) each process couples
  its own atoms, and the runs are those of one process, to the rounding of the forces.
- In LAMMPS it is `fix ttm`, whose grid steps as MDAPY's. Its random force is uniform
  rather than Gaussian and acts on the forces rather than on the velocities, so that its
  runs are MDAPY's on average rather than step by step. `fix ttm` takes one friction for
  every atom, so that it couples atoms of one mass only, and neither tables nor an
  `ElectronicStopping` in the same run. It writes the grid at the last step of the run,
  so that a run stopped before it leaves `md.electron_temperatures` `None`.

## Errors

`TwoTemperature` raises `InvalidParameter` for `cells` that are not three positive
whole numbers, a `heat_capacity` or a `coupling` that is not positive, a negative
`conductivity`, a table that does not have two or more positive ascending temperatures
and as many values, positive for the heat capacity and the coupling, a `temperature` that is not positive or not of the shape of
`cells`, a `density` that is not a positive number, a `mask` that is not a bool mask and a `seed` that is not a positive whole
number.

A run raises `InvalidParameter` for a second `TwoTemperature`, an ensemble other than
`"nve"`, a `Deform`, a box that is not orthogonal or not periodic in every direction,
no coupled atoms, no cell with the atoms to hold electrons, as with a `density` far above
that of the atoms, a coupled atom in a `Langevin` bath or moved by a `Move`, a `mask` of
another number of atoms, and no `temperature` when no run before it left a grid of the
same cells. It raises `CalculationFailed` when the electrons of a cell lose all their
energy, as in cells so small that their electrons hold less heat than the random force
of the coupling moves in a step, when the atoms leave every cell with fewer than a
tenth of those of the material, and when the conduction would need more than a million
steps in a time step.

## See also

- [`fix ttm`](https://docs.lammps.org/fix_ttm.html) of LAMMPS
- [Duffy and Rutherford (2007)](../reference/references.md#duffy2007), the model in
  cascades of radiation damage
- [Ivanov and Zhigilei (2003)](../reference/references.md#ivanov2003), the model with
  the atoms of a metal heated by a laser
