# Electronic stopping

<p class="runs-on" markdown>**Runs on** the processor, on many processes · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix electron/stopping`</p>

!!! tip "With a LAMMPS potential"
    LAMMPS cannot pass the energy of `fix electron/stopping` on to a
    [`TwoTemperature`](two-temperature.md). To use the two together with a LAMMPS potential,
    use `MolecularDynamics(..., engine="mdapy")` with your LAMMPS calculator. MDAPY then
    runs
    the dynamics and LAMMPS computes the forces. See
    [A LAMMPS potential in MDAPY's
    dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

An atom of a few hundred eV or more loses energy to the electrons it passes through. Such
atoms occur in radiation damage, for example an atom hit by a neutron, or an implanted ion.
The potential only describes how atoms push each other and leaves this loss out. To include
it, use `ElectronicStopping`. This [control](controls.md) of [molecular
dynamics](running.md) slows fast atoms with a friction force.

In this example, an atom of a copper crystal at 300 K starts with 500 eV, as a primary
knock-on atom of radiation damage. The simulation runs twice, once with the stopping power
of [Lindhard and Scharff (1961)](../reference/references.md#lindhard1961) and once without
stopping:

```python
import numpy as np

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.elements import atomic_masses
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import AdaptiveTimestep, ElectronicStopping

copper = EAM.zhou(["Cu"])
crystal = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(14, 14, 14)
)  # 10 976 atoms
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(500, ensemble="nvt", temperature=300)
    warm = md.system

# the stopping of copper in copper of Lindhard and Scharff, proportional to the speed
z, a0, e2 = 29.0, 0.529177, 14.399645  # the Bohr radius in Å, e² in eV Å
bohr = 21876.9  # the Bohr velocity, Å/ps
density = 4 / 3.615**3  # atoms per Å³
area = 8 * np.pi * e2 * a0 * z ** (1 / 6) * z * z / (2 * z ** (2 / 3)) ** 1.5  # eV Å²
mass = atomic_masses(["Cu"])[0]
energies = np.geomspace(1.0, 2000.0, 100)  # eV
speeds = np.sqrt(2 * energies / (mass * units.AMU_A2_PER_PS2_TO_EV))  # Å/ps
stopping = ElectronicStopping({"Cu": (energies, density * area * speeds / bohr)})

# the atom nearest the middle of the box sent at 500 eV along a direction of no symmetry
middle = int(np.argmin(np.linalg.norm(
    warm["positions"] - warm.box.matrix.sum(axis=0) / 2, axis=1)))  # fmt: skip
direction = np.array([0.32, 0.55, 0.77]) / np.linalg.norm([0.32, 0.55, 0.77])
v = warm["velocities"].copy()
v[middle] = np.sqrt(2 * 500.0 / (mass * units.AMU_A2_PER_PS2_TO_EV)) * direction
shot = warm.with_columns(velocities=v)

runs = {}
for name, controls in (("with", [stopping]), ("without", [])):
    with MolecularDynamics(shot, copper, timestep=0.001) as md:
        md.run(1500, thermo=10, controls=[AdaptiveTimestep(0.05), *controls])
        runs[name] = md.thermo
```

`thermo` records `electronic_loss`, the energy that the atoms have lost to the electrons
since the run began. It should equal the decrease of the total energy of the crystal, so
plot both:

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    with_ = runs["with"]
    t = with_["time"].to_numpy()
    a.plot(t, with_["electronic_loss"], label="Given to the electrons")
    a.plot(t, with_["total_energy"][0] - with_["total_energy"], "--",
           label="Lost by the crystal")  # fmt: skip
    a.set(xlabel="Time (ps)", ylabel="Energy (eV)")
    a.legend()
    for name, run in runs.items():
        b.plot(run["time"], run["temperature"], label=f"{name.capitalize()} stopping")
    b.set(xlabel="Time (ps)", ylabel="Temperature (K)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/electronic-stopping", formats=("png",))
```

![The energy a 500 eV atom in copper gives the electrons over time, and the temperature of the crystal with and without electronic stopping](images/electronic-stopping.png)

*a: The energy that went to the electrons and the total energy that the crystal lost, which
agree to 0.2 eV. b: The temperature of the crystal with and without stopping.*

**Energy (a).** Within 0.12 ps all atoms of the cascade have slowed below 10 eV, the default
of `min_energy`, and the stopping ends. Until then the electrons have taken 110 eV, about a
fifth of the 500 eV.

**Temperature (b).** The crystal starts at 650 K, because the 500 eV of the knock-on atom
count as heat. The temperature then falls as the crystal turns part of this kinetic energy
into potential energy. With stopping it settles 40 K lower, because the electrons have taken
their 110 eV.

## Parameters

`ElectronicStopping(stopping, *, min_energy=10.0, min_neighbors=1, mask=None)` is passed to
`run` or `iterate` as `controls`, one in a run:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `stopping` | dict | | eV, eV/Å | for each element a table `(energies, values)`: two or more kinetic energies, positive and ascending, and the electronic stopping power at each. It is interpolated linearly. The energies must be the same for every element |
| `min_energy` | float64 | 10.0 | eV | atoms with a lower kinetic energy are not slowed |
| `min_neighbors` | int32 | 1 | | an atom is slowed only if at least this many atoms are closer than the cutoff of the potential, so that atoms that have left the material fly on freely. With 0 the neighbors do not matter |
| `mask` | (N,) bool | `None` | | the atoms that can be slowed. `None` means every atom |

To read the stopping power from a file in the format of LAMMPS, use
`ElectronicStopping.read(path, elements, **options)`. Each line of the file contains an
energy in eV, followed by the stopping power of each element in eV/Å. Everything after a `#`
is a comment. `options` are `min_energy`, `min_neighbors` and `mask`.

| Name | Type | Meaning |
|---|---|---|
| `path` | str or os.PathLike | the file |
| `elements` | sequence of str | the elements of the columns after the energy, in their order |

**Where to get a table.** The stopping power is that of an atom moving through your
material. It usually comes from [SRIM](http://www.srim.org), with the unit of the stopping
set to eV/Å. You can also compute it with
[`electronic_stopping`](../dft/electronic-stopping.md), whose result has a `table()` in this
form. At the energies of a cascade the stopping power is roughly proportional to the speed,
as in the example.

## Results

| Column of `thermo` | Type | Unit | Meaning |
|---|---|---|---|
| `electronic_loss` | float64 | eV | the energy that the atoms have lost to the electrons since the run began |

## How it acts

At each step, after the forces of the potential, an atom of the `mask` is slowed if its
kinetic energy $E = m |\mathbf{v}|^2 / 2$ is at least `min_energy` and at least the first
energy of the table, and if it has `min_neighbors` neighbors. The friction force is

$$\mathbf{F} = -S_e(E)\, \frac{\mathbf{v}}{|\mathbf{v}|},$$

where $S_e$ is the stopping power, interpolated between the two energies of the table around
$E$. The velocity $\mathbf{v}$ is the one in the middle of the step, which is what velocity
Verlet has when it computes the forces. The energy lost in the step,
$S_e |\mathbf{v}|\, \Delta t$, is added to `electronic_loss`. The forces at the start of a
run, before the first step, do not include the friction, as in LAMMPS.

On [many processes](processes.md) each process slows its own atoms. The runs agree with
those of one process, up to the rounding of the forces.

`fix electron/stopping` of LAMMPS takes the same steps, with one difference in how neighbors
are counted. LAMMPS counts atoms within the cutoff plus the skin of its neighbor list, which
is 2 Å in metal units, while MDAPY counts atoms within the cutoff only. Near a surface, an
atom whose neighbors are all between these two distances is therefore slowed in LAMMPS but
not in MDAPY.

## Errors

`ElectronicStopping` raises `InvalidParameter` when

- `stopping` is not a dictionary of `(energies, values)`;
- a table has fewer than two energies, energies that are not positive and ascending, or
  values that are negative or not finite, or the elements have different energies;
- `min_energy` is negative, or `min_neighbors` is not a whole number of 0 or more.

`ElectronicStopping.read` also raises it when it cannot read the file, or the file does not
have one column for each element.

`run` and `iterate` raise `InvalidParameter` when

- a run has two `ElectronicStopping`, or one together with a
  [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics);
- `mask` has another number of atoms than the system;
- the system has no `element` column, or an element of the atoms that can be slowed has no
  table;
- `min_neighbors` is above 0 and the calculator has no cutoff.

They raise `CalculationFailed` when an atom that would be slowed is faster than the last
energy of the table. Extend the table to higher energies then.

## See also

- [`fix electron/stopping`](https://docs.lammps.org/fix_electron_stopping.html) of LAMMPS
- [SRIM](http://www.srim.org), the stopping and range of ions in matter
