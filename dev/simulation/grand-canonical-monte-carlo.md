# Grand canonical Monte Carlo

<p class="runs-on" markdown>**Runs on** the processor and the [GPU](gpu.md) (NVIDIA or AMD) in one process, with an [EAM](potentials/eam.md), a [NEP](potentials/nep.md) or a [MIRAP](potentials/mirap.md) potential; `grand_canonical_monte_carlo` also with any other calculator</p>

How many atoms of a gas stick to a surface at a given pressure, and how much hydrogen dissolves in
a metal with defects? In these cases the number of atoms is the answer. Grand canonical Monte
Carlo sets the chemical potential of one element instead. Its atoms appear at random places and
disappear again, until their number is in equilibrium with a reservoir of this chemical potential,
for example a gas.

- `grand_canonical_monte_carlo` keeps every atom at its place while others come and go. Use it for
  a rigid host, such as a surface or a porous crystal.
- `ExchangeAtoms` does the same [during molecular dynamics](#in-molecular-dynamics), so the host
  relaxes around the new atoms.

The example is argon on a copper surface at 90 K, described with Lennard-Jones potentials.
[`gas_chemical_potential`](../properties/insertion.md#gas) returns the chemical potential of argon
at each pressure:

```python
import numpy as np

from mdapy import Box, System
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.thermodynamics import gas_chemical_potential
from mdapy.simulation.monte_carlo import grand_canonical_monte_carlo
from mdapy.visualization import plot, render

potential = LennardJones({"Ar": (0.0103, 3.40), "Cu": (0.0155, 2.34)}, cutoff=8.5)
copper = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(7, 4, 1),
    orientation=[[1, -1, 0], [1, 1, -2], [1, 1, 1]],
)  # fmt: skip
x, y, z = np.diag(copper.box.matrix)
surface = System(
    box=Box(np.diag([x, y, z + 20.0]), pbc=[True, True, False]),
    positions=copper["positions"] + [0, 0, 1.0],
    elements=copper["element"],
)

pressures = np.geomspace(1e-7, 1e-4, 7)  # GPa
found = []
for pressure in pressures:
    mu = gas_chemical_potential("Ar", 90.0, pressure, energy=0.0)
    result = grand_canonical_monte_carlo(
        surface,
        potential,
        element="Ar",
        chemical_potential=mu,
        temperature=90.0,
        rounds=100,
        equilibration=30,
        trials=100,
        min_distance=2.5,
        seed=1,
    )
    found.append(result.atoms)
result.atoms, result.atoms_error  # at 1 bar: 20.6 and 0.5
result.system  # the atoms at the end

with plot.style():
    fig, ax = plot.figure("single", 62)
    ax.semilogx(pressures * 1e4, found, "o-")
    ax.set_xlabel("Pressure of argon (bar)")
    ax.set_ylabel("Number of argon atoms")
    plot.save(fig, "images/grand-canonical", formats=("png",))
argon = (result.system["element"] == "Ar")[:, None]
colors = np.where(argon, (0.36, 0.55, 0.72), (0.75, 0.54, 0.35))
render(result.system, "images/grand-canonical-argon.png", color=colors,
       view=(0.4, 1.0, -0.7), width=900, height=640)  # fmt: skip
```

![The number of argon atoms against the pressure](images/grand-canonical.png)

*Number of argon atoms on 168 copper atoms at 90 K against the pressure. Around 0.02 bar one layer
of argon forms. Near 1 bar, where argon condenses at about this temperature, a second one begins.*

![Argon atoms on a copper surface](images/grand-canonical-argon.png)

*The atoms at the end of the run at 1 bar: argon in blue, copper in brown.*

## Chemical potential

`chemical_potential` is the whole chemical potential of one atom, including the part from its
momentum, in eV. A larger value gives more atoms. You can obtain it in three ways:

- **From a gas** with [`gas_chemical_potential`](../properties/insertion.md#gas), which explains also
  how to treat the zero-point energy of hydrogen.
- **From a material of known composition** with
  [`insertion_chemical_potential`](../properties/insertion.md). Its `chemical_potential` can be used
  here directly.
- **By trial**, if you want a certain number of atoms. Without interactions between the dissolved
  atoms, their number grows by a factor of ten when the chemical potential rises by
  $k_\mathrm{B} T \ln 10$.

The zero of the energy is that of the potential. An EAM potential with an embedding energy at zero
density, a NEP or a MIRAP gives an energy to a single atom alone, which is then part of the chemical
potential. A value is therefore only valid with the potential it was computed with. LAMMPS uses the
same definition for the `mu` of its `fix gcmc`, so no conversion is needed.

## Trials and the closest distance

In every round MDAPY tries new atoms at about `trials` random places, and tries to remove each atom of
the element once.

- **`trials`.** With more trials a round exchanges more atoms, until it exchanges nearly all of them.
  `removal_acceptance` is the share of the atoms that a round exchanges. If it is only a few percent,
  raise `trials`. The time of a round grows with the number of trials, so there is little to gain
  once a good part of the atoms is exchanged.
- **`min_distance`.** An atom closer than this to another one neither appears nor disappears. Such
  places cost almost no time, so a larger value makes the rounds faster. It must be smaller than
  the distances that occur between the atoms in equilibrium: 2.5 Å in the example, and 1.2 to 1.4 Å
  for hydrogen in metals. It also keeps a machine-learned potential away from short distances that it
  was not trained on, where it may return energies that are far too low.

Any values give the same averages in the end. They change only how long it takes.

## In molecular dynamics { #in-molecular-dynamics }

`ExchangeAtoms` is a [control](controls.md) that makes a round once every so many steps of [molecular
dynamics](running.md). In between, the dissolved atoms diffuse and the other atoms relax around
them. With a barostat the box expands too. Use it for hydrogen in a metal, and for the segregation of
dissolved atoms to grain boundaries, dislocations or surfaces.

The example is nickel in contact with hydrogen gas at 900 K and 0.01 bar, with the public model NEP89
([Liang et al. (2026)](../reference/references.md#liang2026)). It is not run with the documentation:

<!-- skip-test -->
```python
import numpy as np

from mdapy import Box, System
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.properties.thermodynamics import gas_chemical_potential
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import ExchangeAtoms
from mdapy.visualization import plot

potential = NEP("nep89_20250409.txt")
molecule = System(
    box=Box(np.eye(3) * 12.0), positions=[[5, 6, 6], [5.74, 6, 6]], elements=["H", "H"]
)
energy = potential.compute(minimize(molecule, potential).system).energy
mu = gas_chemical_potential("H2", 900.0, 1e-6, energy)  # -3.891 eV

nickel = build_crystal("fcc", 3.57, elements="Ni", repeat=(6, 6, 6))
hydrogen = ExchangeAtoms(
    "H",
    every=20,
    chemical_potential=mu,
    trials=2000,
    min_distance=1.2,
    seed=1,
    name="h",
)
with MolecularDynamics(nickel, potential, timestep=0.0005) as md:
    md.velocities(900, seed=1)
    md.run(
        20000,
        ensemble="npt",
        temperature=900,
        pressure=0.0,
        thermo=20,
        controls=hydrogen,
    )
    late = md.thermo.filter(md.thermo["step"] > 5000)
late["h_n"].mean()  # 18.6 hydrogen atoms in 864 nickel atoms

with plot.style():
    fig, ax = plot.figure("single", 62)
    ax.plot(md.thermo["step"] * 0.0005, md.thermo["h_n"])
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Number of hydrogen atoms")
    plot.save(fig, "images/grand-canonical-hydrogen", formats=("png",))
```

![The number of hydrogen atoms against the time](images/grand-canonical-hydrogen.png)

*Number of hydrogen atoms in 864 nickel atoms at 900 K, starting from pure nickel. It reaches
equilibrium within a picosecond and then fluctuates.*

[Insertion into pure nickel](../properties/insertion.md) predicts 17.0 atoms at this chemical
potential, for hydrogen atoms that do not feel each other.

!!! warning "These numbers are those of the model"
    In NEP89 a hydrogen atom gains 0.15 eV when it leaves the molecule and enters relaxed nickel. In
    real nickel it costs energy, so this model dissolves far more hydrogen than nickel does. Before
    a study, compare the energy of solution and that of the molecule in your potential with DFT or
    with measurements.

`ExchangeAtoms(element, *, every, chemical_potential, trials=None, min_distance=1.0, temperature=None, seed=None, name=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `element` | str | | | the element whose atoms come and go, such as `"H"`. The system need not contain it at the start, the potential must |
| `every` | int32 | | | steps between the rounds, which are made at the end of a step |
| `chemical_potential` | float64 | | eV | the [chemical potential](#chemical-potential) of the element |
| `trials` | float64 | `None` | | mean number of random places tried in a round; by default the number of atoms at the start of the run |
| `min_distance` | float64 | 1.0 | Å | an atom closer than this to another [neither comes nor goes](#trials-and-the-closest-distance); at most the cutoff of the potential |
| `temperature` | float64 or (float64, float64) | `None` | K | temperature of the rounds, or its values at the start and the end of the run. By default it is the temperature of the thermostat of `"nvt"` or `"npt"`, also during a ramp; `"nve"` and `"nph"` need a value |
| `seed` | int32 | `None` | | seed of the random numbers, positive; `None` for an unpredictable one. Several runs with the same seed continue [one sequence](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | with a name, `thermo` records `<name>_n` (int64), the number of atoms of the element, `<name>_inserted` and `<name>_removed` (int64), the atoms that came and went since the run began, and `<name>_energy` (float64, eV), the potential energy they added |

`thermo` also has a column `atoms` (int64), the number of all atoms.

- **The atoms.** A new atom has an `id` that no atom had before, and the standard mass or that of its
  element in the system. The rows of `md.system` change, so follow atoms by their `id`. New atoms
  are in none of the groups of the run. Atoms that are held, moved or not free along some direction
  are not removed.
- **Columns.** The system may have only the columns `positions`, `element`, `type`, `mass`, `id`,
  `velocities`, `image` and `movable`. Drop the others, because a new atom has no value for them.
- **Velocities.** New atoms get random velocities of the temperature. A total momentum of zero stays
  zero, and the thermostat is adjusted to the new number of atoms.
- **Cost of a round.** The forces are computed again after every round in which an atom comes or goes.
- **Without a thermostat.** With `"nve"` or `"nph"` a round exchanges heat with the atoms. Add a
  [`Langevin`](controls.md) control for a group of atoms, or use `"nvt"` or `"npt"`.

**What it does not run with.** `ExchangeAtoms` needs MDAPY's dynamics with an EAM, a NEP or a MIRAP
potential, in one process and on at most one GPU. `run` and `iterate` refuse it together with

- a `Switch`, a `Wall`, an `Indenter`, an `ElectronicStopping`, a `TwoTemperature`, a `SpinLangevin` or
  a `Deposit`;
- a `ChangeElements` that changes the same element, or a second `ExchangeAtoms`;
- `beads`, magnetic moments, `"nphug"` and `"msst"`;
- [parallel tempering](parallel-tempering.md) and the heat field of
  [`thermal_conductivity`](../properties/thermal-conductivity.md).

`Hold`, `Move`, `AddForce`, `Langevin`, `Deform`, `AdaptiveTimestep`, `SwapAtoms` and `ForceBias` may be
in the same run. In LAMMPS, define its own `fix gcmc` with `md.command`; see [running in
LAMMPS](in-lammps.md).

## With a machine-learned potential

A [`NEP`](potentials/nep.md) or a [`MIRAP`](potentials/mirap.md) is passed in the same way. In molecular
dynamics a MIRAP model must have no message layers, as the sizes S, M and L, and no [composition
experts](potentials/mirap.md#the-model-of-a-system), because with them one new atom changes the energy of
atoms far away. `grand_canonical_monte_carlo` accepts such models too. It then computes the energy of the whole
system for every trial, as with any calculator other than an EAM, a NEP or a MIRAP, so keep such
systems small.

## On the GPU

When the potential is on the GPU, for example `NEP("nep.txt", device="cuda")`, the energies of the
trials are computed there. In 16 384 atoms with a MIRAP of size S and as many trials, a round
takes 0.55 s on an NVIDIA V100 and 4.2 s on 8 threads of its host. With a NEP in 32 000 atoms it takes
0.18 s and 0.40 s. With an EAM the GPU is faster only from some ten thousand atoms, and only by a
quarter.

The neighbor list of atoms and trials is made on the processor in every round, which takes up to half of
its time. In molecular dynamics, make few rounds with many trials, for example one every 50 to 100
steps.

**Precision.** With an EAM or a NEP the energy changes are always computed in double precision. With
a MIRAP they have the precision of the potential, which is mixed on the GPU unless you pass
`precision="double"`.

**The same seed** makes the same changes as on the processor, except where the rounding of an energy
change matters.

## Parameters

`grand_canonical_monte_carlo(system, calculator, *, element, chemical_potential, temperature, rounds, trials=None, min_distance=1.0, equilibration=0, record_every=1, seed=0, log=None, progress=None, cancel=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column. It may have no atoms, if you give `trials` |
| `calculator` | `Calculator` | | | the potential. An EAM, a NEP or a MIRAP computes many trials at once; any other calculator computes the energy of the whole system for each |
| `element` | str | | | the element whose atoms come and go, such as `"H"` |
| `chemical_potential` | float64 | | eV | the [chemical potential](#chemical-potential) of the element |
| `temperature` | float64 | | K | the temperature, positive |
| `rounds` | int64 | | | number of rounds |
| `trials` | float64 | `None` | | mean number of random places tried in a round; by default the number of atoms at the start |
| `min_distance` | float64 | 1.0 | Å | an atom closer than this to another [neither comes nor goes](#trials-and-the-closest-distance); at most the cutoff of an EAM, a NEP or a MIRAP |
| `equilibration` | int64 | 0 | | number of rounds at the start that the averages leave out |
| `record_every` | int64 | 1 | | rounds between two records |
| `seed` | int64 | 0 | | seed of the random numbers, not negative. The same seed gives the same result with any number of threads. To continue from `result.system`, use another seed, because the same one would try the same places again |
| `log` | str, path or stream | `None` | | file or stream to which each record is written; a file is overwritten |
| `progress` | callable | `None` | | called as `progress(done, total)` with the rounds |
| `cancel` | `CancelToken` | `None` | | stops the run, which then raises `Cancelled` |

## Results

`grand_canonical_monte_carlo` returns a `GrandCanonicalMonteCarloResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the atoms after the last round, with their `energy` in `info`. New atoms are the last rows |
| `records` | `polars.DataFrame` | a row for the start, then one every `record_every` rounds: `round`, `n`, the number of atoms of the element, `inserted` and `removed`, the atoms that came and went so far (int64), and `energy` (float64, eV) |
| `element` | str | the element |
| `temperature` | float64 | the temperature in K |
| `chemical_potential` | float64 | the chemical potential you gave, in eV |
| `atoms` | float64 | mean number of atoms of the element, after `equilibration` |
| `atoms_error` | float64 | its standard error, from ten consecutive blocks of the records; NaN with fewer than ten records |
| `insertion_acceptance` | float64 | atoms that came over places tried |
| `removal_acceptance` | float64 | atoms that went over atoms tried, NaN if there were none |

## Errors

`grand_canonical_monte_carlo` raises `InvalidParameter` when

- an option is out of range, for example `min_distance` above the cutoff of the potential;
- the potential does not have the element, or has magnetic moments;
- the system has columns that a new atom has no value for;
- the atoms of the element have several masses or types.

It raises `MissingProperty` if the system has no elements, `CalculationFailed` if the energy of the
system is not finite, and `Cancelled` if you cancel it.

`ExchangeAtoms` raises `InvalidParameter` for an option out of range. `run` and `iterate` raise it
for the cases above and for [what it does not run with](#in-molecular-dynamics), and
`CalculationFailed` if the last atom of the system disappears.

## The method

**The ensemble.** The positions $x_1 \ldots x_n$ of the $n$ atoms of the element have the
probability density

$$
p \propto \frac{\zeta^n}{n!}\, e^{-U / k_\mathrm{B} T},
\qquad \zeta = \frac{e^{\mu / k_\mathrm{B} T}}{\Lambda^3},
\qquad \Lambda = \frac{h}{\sqrt{2 \pi m k_\mathrm{B} T}},
$$

where $U$ is the potential energy of all atoms and $m$ the mass of an atom of the element. [Norman and
Filinov (1969)](../reference/references.md#norman1969) introduced Monte Carlo steps for it, which insert
or remove one atom at a time.

**A round of many trials.** MDAPY instead draws all trial places of a round at once. Their number is a
random number of the Poisson distribution with the mean `trials`, drawn by inverting its cumulative
distribution, so the density of places is $\rho$ = `trials` / $V$. Then every place, and every atom
of the element, is decided one after the other. With the energy change $\Delta U$ at that moment, an
atom appears or disappears with the probabilities

$$
\min\!\left(1, \frac{\zeta}{\rho}\, e^{-\Delta U / k_\mathrm{B} T}\right)
, \qquad
\min\!\left(1, \frac{\rho}{\zeta}\, e^{-\Delta U / k_\mathrm{B} T}\right) .
$$

The empty places are then forgotten. The number of atoms does not appear in these probabilities, so
decisions far apart do not depend on each other.

This keeps the distribution exactly. Independent random places that no atom feels do not change the
distribution of the atoms. Given all places, each decision satisfies detailed balance. The order of
the decisions depends only on the places and random numbers, never on which places are occupied. For
the same reason a place closer than `min_distance` to an atom is skipped whether it is occupied or
not.

**In parallel.** Places in distant cells of the box are decided in the same step. The energy changes
of many places are computed at once, and a place whose surroundings have changed in the meantime is
computed again. The result is the same as deciding one place after the other, with any number of threads.

**In molecular dynamics.** The velocities of new atoms follow the Maxwell distribution. To keep the total
momentum at zero, MDAPY turns the vector of all $\sqrt{m_i}\, v_i$ by the smallest rotation that
carries the direction of a common motion before to that after the change. In equilibrium a rotation
keeps the distribution of the velocities. If some atoms are held, the momentum is not conserved
anyway, and the velocities stay as they are.

!!! quote "Please cite"
    [Norman and Filinov (1969)](../reference/references.md#norman1969).
