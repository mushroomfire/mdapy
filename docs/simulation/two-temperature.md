# Two-temperature model

<p class="runs-on" markdown>**Runs on** the processor, on many processes · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix ttm`, with [limits](#in-lammps)</p>

!!! tip "With a LAMMPS potential"
    `fix ttm` of LAMMPS covers only [a part of what follows](#in-lammps). For the rest, use
    `MolecularDynamics(..., engine="mdapy")` with your LAMMPS calculator. MDAPY then runs
    the
    dynamics and LAMMPS computes the forces. See
    [A LAMMPS potential in MDAPY's
    dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

A laser pulse shorter than a picosecond first heats the electrons of a metal, and the
electrons then heat the atoms. In a cascade of radiation damage, the electrons receive the
energy that fast atoms lose by [electronic stopping](electronic-stopping.md), carry it away
and return a part of it to the atoms. A potential alone describes neither of these.

To include the electrons, use `TwoTemperature`. This [control](controls.md) of [molecular
dynamics](running.md) gives the electrons a temperature of their own on a grid of cells over
the box. The electrons conduct heat between neighboring cells and exchange heat with the
atoms in their cell. They heat the atoms where they are hotter and cool them where they are
colder.

The example is a nickel bar just after a short pulse. The electrons are at 3000 K in a slab
across the middle of the bar and at 300 K elsewhere. Their heat capacity γT and their
conductivity are those of nickel, and both change with the electron temperature:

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

Each run after the first continues with the electron temperatures that the previous run
left. `md.electron_temperatures` therefore contains the grid at the end of each run.
`thermo` records the energy of the electrons as `electron_energy`, next to the total energy
of the atoms:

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

*a: Electron temperature in each cell along the bar, at five times. b: Energy gained by the
electrons and by the atoms.*

**Conduction (a).** The electrons of the slab spread their heat along the bar within a tenth
of a picosecond. After that, the electrons cool down together.

**Exchange with the atoms (b).** The atoms take up the heat much more slowly, over
picoseconds. In 3 ps they gain 122 eV, as much as the electrons lose.

## In a box with vacuum

A film, a wire, a particle or a target that a laser ablates can stand in a box with vacuum,
because only cells with atoms have electrons. This example uses a nickel film 11 nm thick in
a box twice as long, with the electron properties from above. A pulse has just heated the
electrons from the left face:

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

*a: Electron temperature in the cells that have electrons, at four times. b: Energy gained
by the electrons, by the atoms and by both together.*

**Conduction (a).** The heat reaches the far face within 0.2 ps and stays in the film,
because the vacuum does not conduct. The hot film also expands. After 3 ps, one more cell on
each side has electrons, 17 instead of 15.

**Exchange with the atoms (b).** The electrons transfer 342 eV to the atoms in 3 ps. The sum
of both energies stays constant to 0.1 eV, which is the error of the time step.

### Which cells have electrons

A cell has electrons while it contains at least one atom and at least a tenth of the atoms
of a full cell of the material. This is the rule of [Ivanov and Zhigilei
(2003)](../reference/references.md#ivanov2003). All atoms count, also those outside the
`mask`, so the electrons of a layer that is held or in a heat bath still conduct.

No heat flows into a cell without electrons. The atoms in such a cell, for example a vapour,
feel no friction and no random force from electrons. `md.electron_temperatures` is NaN
there, and `electron_temperature` is the mean over the other cells.

MDAPY counts the atoms again after each step. A layer that flies through the grid takes its
electrons with it, and the total energy of atoms and electrons is conserved when cells gain
or lose electrons:

- A cell that gains electrons receives a share of the energy of the nearest cells that have
  them. Next to a single such cell it takes half of that cell's energy, and between two it
  takes a third from each.
- A cell that loses its electrons passes their energy on to the nearest cells that have
  electrons, in equal parts.

### How to choose the cells

Use several cells across a film, with tens of atoms or more in each. Two effects make small
cells inaccurate:

- A cell has the heat capacity and conductivity of a full cell as soon as it contains a
  tenth of the atoms. When a surface moves into a new cell, the electrons of the last cell
  spread over two cells. Their temperature drops there until conduction evens it out, and
  the film gains the electronic heat capacity of one cell.
- When the faces of small cells lie on planes of atoms, the vibrations of the atoms alone
  make cells gain and lose their electrons.

### When to give the density

The rate at which electrons and atoms exchange heat depends on the density of the material.
Without `density`, MDAPY takes the density of the atoms in the cells that they fill at the
start. This is exact when the surfaces lie on the faces of cells. When they lie inside
cells, MDAPY takes the film for thicker than it is, by up to almost two cells. The density
then comes out too low and the exchange too fast. Therefore give `density` for a film of
only a few cells, for a porous target and for atoms that have already spread at the start.
For nickel it is 0.0917 1/Å³.

Runs that continue with the electrons of the previous run (`temperature=None`) in the same
box keep its density, wherever the atoms have gone. Restart files store it as well.

## Parameters

`TwoTemperature(cells, heat_capacity, conductivity, coupling, *, temperature=None, density=None, mask=None, seed=None)`
is passed to `run` or `iterate` as `controls`, one in a run, with the ensemble `"nve"`. The
box must be orthogonal and periodic in every direction, and its volume must not change.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cells` | (3,) int32 | | | `(nx, ny, nz)`, the number of cells along x, y and z. They divide the box evenly |
| `heat_capacity` | float64 or tuple | | J/(m³ K) | the heat capacity of the electrons per volume, positive, or a table of it, see below |
| `conductivity` | float64 or tuple | | W/(m K) | the thermal conductivity of the electrons, 0 or more, or a table of it |
| `coupling` | float64 or tuple | | W/(m³ K) | the coupling G between electrons and atoms, positive, or a table of it |
| `temperature` | float64 or (nx, ny, nz) float64 | `None` | K | the temperature of the electrons at the start, one value or one for each cell. Values of cells without electrons are ignored. `None` continues with the grid that the last run with a `TwoTemperature` left, which must have the same cells |
| `density` | float64 | `None` | 1/Å³ | the number of atoms of the material per volume, positive, including the atoms outside the `mask`. For `None` see [When to give the density](#when-to-give-the-density) |
| `mask` | (N,) bool | `None` | | the atoms that exchange heat with the electrons. `None` means every atom |
| `seed` | int32 | `None` | | seed of the random forces, positive. `None` means a random seed. Several runs with the same seed continue [one sequence](ensembles.md#seeds-over-several-runs) |

**Tables.** The three properties of the electrons can depend on the electron temperature.
Give a tuple `(temperatures, values)` then, with two or more temperatures in K, positive and
ascending. MDAPY interpolates linearly between them and uses the first or last value outside
their range.

**Where to get the values.** For many metals $C_e = \gamma T_e$ and
$\kappa_e = \kappa_0 T_e / T$ are good approximations, as in the example. Tables cover a
wider range of temperatures. The coupling $G$ changes when the electrons are hot enough to
excite the d bands ([Lin et al. (2008b)](../reference/references.md#lin2008b)). You can also
compute the values from first principles. [`hot_electrons`](../dft/hot-electrons.md)
computes the heat capacity and the coupling of a crystal against the temperature, and its
`table` returns them in these units. [`electron_phonon`](../dft/electron-phonon.md) computes
the coupling of a metal.

## Results

| Column of `thermo` | Type | Unit | Meaning |
|---|---|---|---|
| `electron_temperature` | float64 | K | the mean temperature of the electrons over the cells that have them |
| `electron_energy` | float64 | eV | the energy of all the electrons |

Both are null in runs without a `TwoTemperature`. `md.electron_temperatures`, (nx, ny, nz)
float64 in K, is the grid at the end of the last run with a `TwoTemperature`. It is NaN in
cells without electrons, and `None` before the first such run. A restart file stores it.

## How it acts

**Energy of the electrons.** The electrons of a cell have the energy
$u = \int_0^{T_e} C_e(T)\, dT$ per volume. MDAPY follows $u$ and computes the temperature
$T_e$ from it.

**Conduction.** The energy changes by
$\partial u / \partial t = \nabla \cdot (\kappa_e \nabla T_e)$. MDAPY solves this with
finite differences between neighboring cells, across the periodic boundaries too, with the
mean conductivity of the two cells. It splits a time step of the dynamics into as many steps
of conduction as are needed to keep them stable, like `fix ttm` of LAMMPS.

**Exchange with the atoms.** Each coupled atom feels the friction and the random force of a
Langevin bath at the electron temperature of its cell. The rate is

$$
\Gamma = \frac{G}{3 n k_B},
$$

where $n$ is the number of coupled atoms per volume at the start, in the part of the
material that contains them. On average, the atoms of a cell then gain the heat
$G\, (T_e - T)$ per volume and time, where $T$ is their own temperature. Half of the bath
acts at the start of a step and half at its end. The electrons of the cell lose exactly the
energy that the atoms gain, so the total energy is conserved. With a table of the coupling,
both halves of a step use $G(T_e)$ at the electron temperature at the start of the step.

**With a `mask`.** The mask can select a region or an element, and $n$ follows from what it
selects:

- A region, for example everything except a layer that a `Langevin` bath keeps at its
  temperature. Then $n$ is the density of the material, and the coupled atoms exchange heat
  at the same rate as in a fully coupled box.
- One element of an alloy. Then $n$ is the density of that element. Its atoms alone exchange
  the heat $G\, (T_e - T)$ of the whole volume, so they relax faster the fewer they are.

MDAPY finds the region cell by cell. A cell counts as outside when it contains fewer than a
tenth of the coupled atoms expected there. This only works where at least five are expected,
because with fewer a cell may lack them by chance. When the mask selects a region, use cells
with more atoms than that.

**With electronic stopping.** When an [`ElectronicStopping`](electronic-stopping.md) acts in
the same run, the energy that each atom loses goes to the electrons of its cell.

**On a GPU and on many processes.** On the [GPU](gpu.md) the energies of each cell are
summed in fixed point, so a run repeats exactly. With the same seed, the runs agree with
those on the processor up to rounding. On [many processes](processes.md) each process treats
its own atoms, and the runs agree with those of one process up to the rounding of the
forces.

### In LAMMPS

With a LAMMPS calculator, MDAPY uses `fix ttm`, which treats the grid in the same steps as
MDAPY. Its random force is uniform instead of Gaussian and acts on the forces instead of the
velocities. The runs therefore agree with those of MDAPY on average, but not step by step.
`fix ttm` also has limits:

- The heat capacity, the conductivity and the coupling must be numbers, not tables.
- All coupled atoms must have the same mass, because `fix ttm` uses one friction for all of
  them.
- Every cell must contain enough atoms for electrons at the start, because `fix ttm` gives
  electrons to every cell. Cells that empty later keep their electrons.
- An `ElectronicStopping` cannot act in the same run.
- `fix ttm` writes the grid only at the last step. If a run stops earlier,
  `md.electron_temperatures` is `None`.

The LAMMPS engine refuses a run that violates one of the first four. Use
`MolecularDynamics(..., engine="mdapy")` for these.

## Errors

`TwoTemperature` raises `InvalidParameter` when

- `cells` are not three positive whole numbers;
- `heat_capacity` or `coupling` is not positive, or `conductivity` is negative. The same
  holds for the values of their tables;
- a table does not have two or more temperatures, positive and ascending, and as many
  values;
- `temperature` is not positive, or does not have the shape of `cells`;
- `density` is not a positive number, `mask` is not a bool mask, or `seed` is not a positive
  whole number.

`run` and `iterate` raise `InvalidParameter` when

- the ensemble is not `"nve"`, or the box is not orthogonal and periodic in every direction;
- a run has two `TwoTemperature`, or one together with a [`Deform`](deformation.md), a
  [`Deposit`](deposition.md) or a
  [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics);
- a coupled atom is in a `Langevin` bath or moved by a `Move`;
- `mask` has another number of atoms than the system, or selects none;
- no cell has enough atoms for electrons, for example because `density` is far above that of
  the atoms;
- `temperature` is `None` and no earlier run left a grid with the same cells.

They raise `CalculationFailed` when

- the electrons of a cell lose all their energy. This happens when the cells are so small
  that their electrons contain less heat than the random force moves in one step;
- the atoms have spread so far that no cell has enough of them for electrons;
- the conduction would need more than a million steps within one time step.

## See also

- [`fix ttm`](https://docs.lammps.org/fix_ttm.html) of LAMMPS
- [Duffy and Rutherford (2007)](../reference/references.md#duffy2007), the model in cascades
  of radiation damage
- [Ivanov and Zhigilei (2003)](../reference/references.md#ivanov2003), the model for a metal
  heated by a laser
