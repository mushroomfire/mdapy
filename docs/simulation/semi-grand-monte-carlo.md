# Monte Carlo changes of element

<p class="runs-on" markdown>**Runs on** the processor and the [GPU](gpu.md) (NVIDIA or AMD), with an [EAM](potentials/eam.md), a [NEP](potentials/nep.md) or a [MIRAP](potentials/mirap.md) potential</p>

How much of one metal does another dissolve, and where does an alloy separate into two? The
composition is then the answer, not something you set. In `semi_grand_monte_carlo` you set the
chemical potentials of the elements instead. Atoms change their element one by one, and the
composition adjusts until it is in equilibrium. The number of atoms stays constant. This is the
semi-grand canonical ensemble.

Inside a miscibility gap the composition jumps from one phase to the other. A constraint on the
fraction reaches the compositions in between, and measures the chemical potential there.

The example is copper and cobalt on the places of an fcc crystal at 250 K. In this potential the
two hardly mix there. How much cobalt does the copper dissolve at a given chemical potential?

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import semi_grand_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Co"])
copper = build_crystal("fcc", 3.58, elements="Cu", repeat=(8, 8, 8))
cobalt = copper.with_columns(element="Co")

result = semi_grand_monte_carlo(
    copper,
    potential,
    temperature=250.0,
    changes=500_000,
    equilibration=100_000,
    chemical_potentials={"Cu": 0.0, "Co": -0.87},
    seed=1,
)
result.system  # the atoms at the end
result.fractions["Co"], result.fraction_errors["Co"]  # 0.0231 and 0.0007
result.acceptance  # 0.046
```

Only the difference of the two chemical potentials matters. It is close to the difference of the
energies per atom of the two pure crystals, which is a good first guess.

Now vary the chemical potential of cobalt. Start once from copper and once from cobalt. In a
second series, hold the fraction of cobalt at values from 5 to 95 %:

```python
options = {
    "temperature": 250.0,
    "changes": 500_000,
    "equilibration": 100_000,
    "seed": 1,
}
given = np.linspace(-0.885, -0.840, 10)
free = {
    name: [
        semi_grand_monte_carlo(
            start, potential, chemical_potentials={"Cu": 0.0, "Co": mu}, **options
        ).fractions["Co"]
        for mu in given
    ]
    for name, start in (("copper", copper), ("cobalt", cobalt))
}

measured, found, system = [], [], copper
for target in np.linspace(0.05, 0.95, 13):
    held = semi_grand_monte_carlo(
        system,
        potential,
        chemical_potentials={"Cu": 0.0, "Co": -0.86},
        fractions={"Co": target},
        stiffness=1.0,
        **options,
    )
    system = held.system  # the next composition starts from this one
    found.append(held.fractions["Co"])
    measured.append(held.measured_chemical_potentials["Co"])

with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(given, free["copper"], "o-", label="from copper")
    ax.plot(given, free["cobalt"], "s-", label="from cobalt")
    ax.plot(measured, found, "^--", label="fraction held")
    ax.set_xlabel("Chemical potential of Co minus Cu (eV)")
    ax.set_ylabel("Fraction of cobalt")
    ax.legend()
    plot.save(fig, "images/semi-grand", formats=("png",))
```

![The fraction of cobalt jumps with the chemical potential](images/semi-grand.png)

*Fraction of cobalt in 2048 atoms at 250 K against the chemical potential. Without a constraint it
jumps across the miscibility gap. With a constraint every composition is reached.*

Without a constraint the fraction jumps from about 5 % to about 85 to 90 %. Near the jump the two starts
give different results, because the runs are too short to cross from one phase to the other. With the
constraint, both phases are in the box at once, and the chemical potential hardly changes with the
composition. The small loop comes from the boundaries between the phases and shrinks in larger
boxes.

The gap belongs to this potential on places that neither move nor relax. It is not a prediction for
the alloy. To let the atoms relax, use [molecular dynamics](#changes-in-molecular-dynamics).

!!! warning "Changes drawn and changes attempted"
    MDAPY draws changes in batches and drops a change that is too close to an earlier one of its
    batch. In a large system about half of them are dropped. `attempted` counts the rest.

## Chemical potentials

- **Sign.** A larger chemical potential gives more atoms of its element.
- **What they contain.** They are whole chemical potentials, including the part from the masses of
  the atoms, $\tfrac{3}{2} k_\mathrm{B} T \ln m$. They can therefore be compared directly with
  the free energies of [`free_energy`](../properties/free-energy.md) and with
  [`chemical_potential_difference`](../properties/chemical-potential.md), whose `excess` plus
  $k_\mathrm{B} T \ln(x / (1 - x))$ is the same number. The masses are those of the `mass` column,
  if the system has one.
- **Converting to LAMMPS.** LAMMPS leaves the masses out. For two elements 1 and 2, its
  `fix atom/swap` with `semi-grand yes` needs
  $\Delta\mu + \tfrac{3}{2} k_\mathrm{B} T \ln(m_2 / m_1)$, where $\Delta\mu = \mu_2 - \mu_1$ is
  the difference in MDAPY. Its `fix sgcmc` needs the negative of this number. The `kappa` of its
  `variance` is half the `stiffness` of MDAPY.

## Holding the fraction

With `fractions` and `stiffness`, MDAPY adds the energy $N \kappa (x - x_0)^2$ for each element in
`fractions`. $N$ is the number of atoms that may change, $x$ the fraction of the element and $x_0$
its target. [Sadigh et al. (2012)](../reference/references.md#sadigh2012) introduced this
variance-constrained ensemble.

- **The fraction found is not the target.** The fraction moves away from the target until the
  constraint balances the chemical potentials, by about $\delta / 2\kappa$ where $\delta$ is the
  error of your guess. A better guess or a larger `stiffness` brings it closer.
- **What is measured.** `measured_chemical_potentials` belongs to the fraction that was *found*,
  `fractions`, and not to the target. It is exact for a large system, whatever you guessed. In a
  small one it is off by a term in $1/N$, which matters for dilute alloys. In an ideal solution of
  500 atoms it was below 0.2 meV at fractions from 0.25 to 0.6, and 2.4 meV with 10 atoms of the
  element.
- **Choosing `stiffness`.** There is no default. Start with 1 to 5 eV, as in the examples here. If
  the fraction still jumps inside a miscibility gap, increase it. Keep it well below
  $N k_\mathrm{B} T$, because with a larger value one atom more or less costs more than
  $k_\mathrm{B} T$ and few changes are accepted.

## Changes in molecular dynamics

`ChangeElements` is a [control](controls.md) that makes the same changes during [molecular
dynamics](running.md), once every so many steps. In between, the atoms relax around their new
neighbors and vibrate, and with a barostat the box changes its size. For elements of different
size this changes the result a lot. The lattice constant of silver is 13 % larger than that of
copper:

```python
from mdapy.build import random_alloy
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import ChangeElements

potential = EAM.zhou(["Cu", "Ag"])
alloy = random_alloy(
    build_crystal("fcc", 3.84, repeat=(5, 5, 5)), {"Cu": 0.8, "Ag": 0.2}, seed=1
)
held = {
    "chemical_potentials": {"Cu": 0.0, "Ag": 0.55},
    "fractions": {"Ag": 0.2},
    "stiffness": 5.0,
    "seed": 1,
}
changes = ChangeElements(every=10, changes=100, name="mc", **held)

with MolecularDynamics(alloy, potential, timestep=0.002) as md:
    md.velocities(1000, seed=1)
    md.run(8000, ensemble="npt", temperature=1000, pressure=0.0, controls=[changes])
    late = md.thermo.filter(md.thermo["step"] > 2000)
late["mc_n_Ag"].mean() / 500, late["mc_mu_Ag"].mean()  # 0.20 and 0.56 eV

fixed = semi_grand_monte_carlo(
    alloy, potential, temperature=1000.0, changes=200_000, equilibration=50_000, **held
)
fixed.fractions["Ag"], fixed.measured_chemical_potentials["Ag"]  # 0.22 and 0.39 eV
```

On fixed places the chemical potential of silver is 0.17 eV lower at nearly the same fraction, so
such a crystal would dissolve far too much silver.

To find the compositions of two phases in equilibrium and how they change with the temperature, use
[`alloy_free_energy` and `follow_phase_boundary`](../properties/alloy-phase-boundaries.md), which run
these changes for you.

`ChangeElements(*, every, changes, chemical_potentials, fractions=None, stiffness=None, temperature=None, mask=None, seed=None, name=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `every` | int32 | | | steps between the rounds of changes, which are made at the end of a step |
| `changes` | int64 | | | number of changes drawn in each round, rounded up to whole batches |
| `chemical_potentials` | dict of str to float64 | | eV | the elements that atoms change between, and the [chemical potential](#chemical-potentials) of each |
| `fractions` | dict of str to float64 | `None` | | targets for the [fractions](#holding-the-fraction) of some of these elements |
| `stiffness` | float64 | `None` | eV | how strongly the fractions are held, per atom; needed with `fractions` |
| `temperature` | float64 or (float64, float64) | `None` | K | temperature of the changes, or its values at the start and the end of the run. By default it is the temperature of the thermostat of `"nvt"` or `"npt"`, also during a ramp; `"nve"` and `"nph"` need a value |
| `mask` | (N,) bool | `None` | | the atoms that may change; by default all |
| `seed` | int32 | `None` | | seed of the draws, positive; `None` for an unpredictable one. Several runs with the same seed continue [one sequence](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | with a name, `thermo` records `<name>_attempted` and `<name>_accepted` (int64), the changes attempted and accepted since the run began, `<name>_energy` (float64, eV), the potential energy they added, and `<name>_n_<element>` (int64), the number of atoms of each element that may change. With `fractions` also `<name>_mu_<element>` (float64, eV), whose mean is the measured chemical potential |

- **Cost of a round.** The forces are computed again after the changes, which makes one more
  computation in a step with changes.
- **Velocities.** An atom that changes its element also changes its mass. MDAPY adjusts the
  velocities so that the kinetic energy stays the same and a total momentum of zero stays zero.
- **Temperature of the changes.** If it differs from the temperature of the thermostat, the system
  does not reach equilibrium.
- **Without a thermostat.** With `"nve"` or `"nph"` the changes exchange heat with the atoms, like
  [swaps do](swap-monte-carlo.md#swaps-in-molecular-dynamics), and the temperature is off by an
  error that grows with the time step. Use a thermostat.
- **With swaps.** A `SwapAtoms` may be in the same run. Near a miscibility gap it helps to mix the
  elements at the composition there is.
- **What it does not run with.** `ChangeElements` needs MDAPY's dynamics in one process. It does not
  run with `beads`, magnetic moments, `"nphug"`, `"msst"`, a `Switch`, an `ElectronicStopping`, a
  `TwoTemperature`, a `Deposit`, [parallel tempering](parallel-tempering.md) or the heat field of
  [`thermal_conductivity`](../properties/thermal-conductivity.md). Atoms that are held, moved or not
  free along some direction must be outside `mask`. In LAMMPS you can define its own `fix sgcmc` with
  `md.command`.

## With a machine-learned potential

A [`NEP`](potentials/nep.md) or a [`MIRAP`](potentials/mirap.md) is passed in the same way. A MIRAP
model must have no message layers, as the sizes S, M and L, and no [composition
experts](potentials/mirap.md#the-model-of-a-system): with experts, one change would alter the energy of
every atom in the box.

<!-- skip-test -->
```python
from mdapy.calculators import NEP

potential = NEP("nep.txt")  # of chromium, cobalt and nickel
alloy = random_alloy(
    build_crystal("fcc", 3.55, repeat=(10, 10, 10)),
    {"Cr": 1 / 3, "Co": 1 / 3, "Ni": 1 / 3},
)
result = semi_grand_monte_carlo(
    alloy,
    potential,
    temperature=1200.0,
    changes=200_000,
    chemical_potentials={"Cr": 0.0, "Co": 1.9, "Ni": 2.6},
    fractions={"Cr": 0.3, "Co": 0.3},
    stiffness=2.0,
)
```

With three elements or more, you can hold the fractions of all but one.

## On the GPU

When the potential is on the GPU, for example `NEP("nep.txt", device="cuda")`, both
`semi_grand_monte_carlo` and `ChangeElements` compute the changes there. In 55 296 atoms of an alloy
with a NEP, an NVIDIA V100 attempts 310 000 changes a second, five times as many as 20 threads of a
Xeon Gold 6248. With an EAM the GPU is faster only from some ten thousand atoms.

**Precision.** With an EAM or a NEP the energy changes are always computed in double precision. With
a MIRAP they have the precision of the potential, which is mixed on the GPU unless you pass
`precision="double"`. In four alloys the sizes S, M and L in mixed precision shifted the chemical
potential by less than 0.01 meV.

**The same seed** makes the same changes as on the processor, except where the rounding of an energy
change matters.

**In molecular dynamics** each round has to set up the changes on the GPU first. With an EAM or a NEP
this takes as long as 9 to 18 steps, however few changes you draw. Draw many changes in a round, about
a fifth of the number of atoms, rather than a few very often.

## Parameters

`semi_grand_monte_carlo(system, calculator, *, temperature, changes, chemical_potentials, fractions=None, stiffness=None, mask=None, equilibration=0, record_every=None, seed=0, log=None, progress=None, cancel=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column |
| `calculator` | `EAM`, `NEP` or `MIRAP` | | | the potential; with `device="cuda"` the changes are computed [on the GPU](#on-the-gpu) |
| `temperature` | float64 | | K | the temperature, positive |
| `changes` | int64 | | | number of changes drawn, rounded up to whole batches |
| `chemical_potentials` | dict of str to float64 | | eV | the elements that atoms change between, at least two, and the [chemical potential](#chemical-potentials) of each. An element without atoms is allowed. Atoms of other elements stay as they are |
| `fractions` | dict of str to float64 | `None` | | [holds the fraction](#holding-the-fraction) of these elements near a target, among the atoms that may change; at least one element must be left out |
| `stiffness` | float64 | `None` | eV | how strongly the fractions are held, per atom; needed with `fractions` |
| `mask` | (N,) bool | `None` | | the atoms that may change; by default all |
| `equilibration` | int64 | 0 | | number of changes drawn at the start that the averages leave out |
| `record_every` | int64 | `None` | | number of changes drawn between two records, rounded up to whole batches; by default the number of atoms that may change |
| `seed` | int64 | 0 | | seed of the draws, not negative. The same seed makes the same changes with any number of threads |
| `log` | str, path or stream | `None` | | file or stream to which each record is written; a file is overwritten |
| `progress` | callable | `None` | | called as `progress(done, total)` with the changes drawn |
| `cancel` | `CancelToken` | `None` | | stops the run, which then raises `Cancelled` |

## Results

`semi_grand_monte_carlo` returns a `SemiGrandMonteCarloResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the atoms after the last change, with their `energy` in `info` |
| `records` | `polars.DataFrame` | a row for the start, then one every `record_every` changes drawn: `drawn`, `attempted` and `accepted` (int64, the changes so far), `energy` (float64, eV) and `n_<element>` (int64), the number of atoms of each element that may change; with `fractions` also `mu_<element>` (float64, eV) |
| `drawn`, `attempted`, `accepted` | int64 | number of changes drawn, of those whose energy change was computed, and of those accepted |
| `acceptance` | float64 | `accepted` over `attempted` |
| `temperature` | float64 | the temperature in K |
| `chemical_potentials` | dict of str to float64 | the chemical potentials you gave, in eV |
| `fractions` | dict of str to float64 | mean fraction of each element among the atoms that may change, after `equilibration` |
| `fraction_errors` | dict of str to float64 | the standard errors, from ten consecutive blocks of the records; NaN with fewer than ten records |
| `measured_chemical_potentials` | dict of str to float64, or `None` | with `fractions`, the chemical potential of each element at the mean fractions, in eV. An element without a constraint keeps the value you gave |
| `chemical_potential_errors` | dict of str to float64, or `None` | their standard errors in eV, 0 for an element without a constraint |

The positions and the other columns of `system` stay as they were. An atom that changed takes the
`type` and `mass` of its new element, if the system has these columns. An element that had no atoms
gets the lowest free type and its standard mass. Velocities are adjusted to the new masses. Forces,
energies and virials per atom of the original system are dropped.

## Errors

`semi_grand_monte_carlo` raises `InvalidParameter` when

- an option is out of range, or only one of `fractions` and `stiffness` is given;
- every element of `chemical_potentials` has a fraction, or the fractions add up to more than 1;
- the potential is not an EAM, a NEP or a MIRAP, for example an `Overlay`, or does not have one of
  the elements;
- the EAM is an average-atom potential, or the MIRAP model has message layers or composition
  experts, or is magnetic;
- no atom may change, or the atoms of one element have several masses or types.

It raises `MissingProperty` if the system has no elements, `CalculationFailed` if the energy is not
finite, and `Cancelled` if you cancel it.

`ChangeElements` raises `InvalidParameter` for an option out of range. `run` and `iterate` raise it
for the potentials above and for [what `ChangeElements` does not run
with](#changes-in-molecular-dynamics).

## The method

**One change.** MDAPY draws one of the atoms that may change and one of the other elements, each
with equal probability. It accepts the change with the probability
$\min(1, \exp(-\Delta W / k_\mathrm{B} T))$, the rule of [Metropolis et al.
(1953)](../reference/references.md#metropolis1953), where

$$
W = U - \sum_X \left(\mu_X + \tfrac{3}{2} k_\mathrm{B} T \ln m_X\right) n_X
  + \sum_X N \kappa \left(\frac{n_X}{N} - x_X\right)^2 .
$$

$U$ is the potential energy, $n_X$ the number of atoms of element $X$, $m_X$ its mass, and the last
sum runs over the elements in `fractions` with their targets $x_X$.

**Many changes at once.** Each change of a batch claims its atom and all neighbors within the
cutoff. A change that claims an atom already claimed by an earlier one is dropped. The energy
changes of the others then do not depend on each other, and the threads compute them at the same
time. The chemical potentials and the constraint depend on the numbers of atoms, which each
accepted change alters. MDAPY therefore decides one change after the other, each with the numbers as
they are at that moment. This costs almost nothing, because the energies are known by then. With a
potential on the GPU the processor decides too, after the GPU has computed the energies. Which
changes are dropped depends on the draws and the places only, not on the elements. Every step
therefore keeps the distribution, with and without a constraint.

**The measured chemical potential.** In equilibrium the constraint balances the slope of the free
energy. The chemical potential at the mean fraction $\langle x \rangle$ is
$\mu - 2 \kappa (\langle x \rangle - x_0)$.

**The velocities.** When the masses change, MDAPY turns the vector of all $\sqrt{m_i}\, v_i$ by the
smallest rotation that carries the direction of a common motion of the old atoms to that of the new
ones. A rotation keeps the kinetic energy and the distribution in equilibrium. If some atoms are
held, the momentum is not conserved anyway, and each atom keeps its own kinetic energy.

!!! quote "Please cite"
    [Metropolis et al. (1953)](../reference/references.md#metropolis1953), and
    [Sadigh et al. (2012)](../reference/references.md#sadigh2012) for the constraint on the
    fractions and for changes in molecular dynamics.
