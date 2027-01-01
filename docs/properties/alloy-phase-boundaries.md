# Phase boundaries of alloys

<p class="runs-on" markdown>**Runs on** the processor and the [GPU](../simulation/gpu.md), with an [EAM](../simulation/potentials/eam.md), a [NEP](../simulation/potentials/nep.md) or a [MIRAP](../simulation/potentials/mirap.md) potential</p>

How much silver dissolves in copper at a given temperature? Two functions compute such
boundaries between two phases of an alloy of two elements. Both run [molecular
dynamics](../simulation/running.md) at constant pressure in which [atoms change their
element](../simulation/semi-grand-monte-carlo.md#changes-in-molecular-dynamics), so the vibrations,
the different sizes of the atoms and the short-range order are all included.

1. `alloy_free_energy` computes the free energy of one phase against its composition, at one
   temperature. Where two phases are in equilibrium follows from two such curves, with `crossing`.
2. `follow_phase_boundary` goes from this equilibrium to other temperatures. It needs no free
   energies, only two runs at each temperature.

The example is copper and silver, which have the same crystal structure but hardly mix. It starts
from the [free energies](free-energy.md) of the two elements at 600 K:

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import (
    alloy_free_energy,
    follow_phase_boundary,
    free_energy,
)
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu", "Ag"])
pair = ("Cu", "Ag")


def crystal(element, a):
    atoms = build_crystal("fcc", a, elements=element, repeat=5)
    return minimize(atoms, potential, cell="full", max_stress=1e-4).system


copper, silver = crystal("Cu", 3.61), crystal("Ag", 4.09)
options = dict(timestep=0.002, equilibration=10.0, duration=50.0, changes_every=10)


def solution(crystal, temperature, fractions):
    start = free_energy(crystal, potential, temperature, timestep=0.002, repeats=2)
    return alloy_free_energy(
        crystal, potential, temperature, fractions,
        elements=pair, free_energy=start, **options,
    )  # fmt: skip


rich_in_copper = solution(copper, 600.0, [0.01, 0.02])
rich_in_silver = solution(silver, 600.0, [0.98, 0.95, 0.92, 0.88, 0.84])
start = rich_in_copper.crossing(rich_in_silver)
start.fractions, start.chemical_potential  # 0.5 and 90.2 % Ag, 0.6207 eV

boundary = follow_phase_boundary(
    start, potential, np.arange(600.0, 851.0, 50.0), **options
)
boundary.fractions[-1], boundary.fraction_errors[-1]  # 8.7 and 64.7 %, each ± 0.6 %
```

At 600 K copper dissolves 0.5 % silver, and silver dissolves about 10 % copper. At 850 K the two sides
have come much closer. The calculation takes 12 minutes with two threads of an Apple M5 for 500 atoms in
each phase. To check it, the free energies were computed again at 800 K. Their crossing gives 4.4 ± 0.2 % and
72.1 ± 0.6 % Ag, and the followed boundary gives 4.8 ± 0.2 % and 71.5 ± 0.5 %.

To draw the diagram, plot the fractions against the temperatures:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.fill_betweenx(boundary.temperatures, *boundary.fractions.T, color="0.9", lw=0)
    for x, error in zip(boundary.fractions.T, boundary.fraction_errors.T):
        ax.errorbar(x, boundary.temperatures, xerr=error, marker="o", color="C0")
    ax.set(xlim=(0, 1), xlabel="Fraction of Ag", ylabel="Temperature (K)")
    plot.save(fig, "images/alloy-phase-boundaries", formats=("png",))
```

![The two sides of the miscibility gap of copper and silver from 600 to 850 K](images/alloy-phase-boundaries.png)

*The miscibility gap of copper and silver with the EAM potential of `EAM.zhou`, followed up from 600 K. In
the gray region an alloy separates into one crystal rich in copper and one rich in silver. Only these two
crystals are compared, so the melting of the alloy does not appear. The standard errors are smaller than the points.*

## Which function for what

| You want | Function |
|---|---|
| the free energy of a crystal or a liquid whose atoms keep their elements, against the temperature | [`free_energy`](free-energy.md) |
| the free energy of a phase against its composition, with the elements in equilibrium | `alloy_free_energy` |
| the compositions of two phases of an alloy in equilibrium, against the temperature | `follow_phase_boundary`, an `AlloyPhaseBoundary` |
| the diagram of an alloy from free energies that you have | [`binary_phase_diagram`](phase-diagram.md) |
| the boundary between two phases of *one* element, in pressure and temperature, a `PhaseBoundary` | [`pressure_temperature_diagram`](pressure-temperature.md) |

## The crystal to start from

`alloy_free_energy` starts from a perfect crystal whose free energy you give. The crystal is a pure
element or an ordered compound, such as CuZn with the two elements on the two sublattices. Compute
its free energy with `free_energy`, without `mixing`.

The first run lies next to this crystal, at a chemical potential where only a few atoms have
changed their element. MDAPY counts these atoms and corrects the free energy for them as if they did
not feel each other. This is accurate as long as they are rare. `unlike` is their fraction. In an
ordered lattice model that can be solved exactly, the error of the free energy is 0.0004 $k_\mathrm{B} T$
for 0.3 % of such atoms and 0.002 $k_\mathrm{B} T$ for 1 %, which is 0.1 meV at 600 K. The wrong atoms of some
crystals come mostly in pairs of neighbors that have changed places. MDAPY then counts each pair twice, and
the error can reach 0.005 $k_\mathrm{B} T$ for 1 %. Above 1 % the function refuses the crystal.

- **In a pure crystal** MDAPY chooses the chemical potential so that about 0.4 % of the atoms change.
- **In an ordered crystal** the temperature decides. Some atoms always sit on the wrong sublattice, and
  their number grows with the temperature. If the function refuses the crystal, start at a lower
  temperature and follow the boundary up from there.

The crystal has at least 100 atoms, but use 500 or more. The phase must exist at its starting
composition: a phase that is stable only in the middle of the diagram, and neither as a pure element nor as
an ordered compound, has no start here.

## Choosing the fractions

- Go from the crystal towards the other phase, and past the boundary that you expect. If the curves
  end too early, the message of `crossing` says which phase needs more, and near which chemical
  potential the equilibrium would be.
- Between two fractions, the chemical potential without the part of ideal mixing is taken as a
  straight line. Steps of 2 to 5 % are enough in a solution. At the composition of an ordered crystal the
  chemical potential jumps. The ideal part contains this jump, but start with steps of 1 to 2 % there.
- Inside a miscibility gap one phase turns into two in a large box. The fraction is held, so this
  does not stop the run, but the curve is used only up to the point where the phase becomes unstable.
- Keep at least 10 atoms of the rarer element, otherwise the function warns. With so few atoms the
  chemical potential of a held fraction is off by about 2 meV.

## Following a boundary

`follow_phase_boundary` runs both phases at each temperature with the same chemical potential and no
constraint on the composition. From their enthalpies and fractions it predicts the chemical potential
of the next temperature. After each pair of runs it integrates how far the two phases are from
equilibrium and corrects the chemical potential and the fractions. An inaccurate prediction therefore
does not add up. `corrections` shows its size. Steps of 50 K are usually small enough. If the
corrections grow to several meV, take smaller steps.

- **Direction.** The more alike the two compositions are, the more an error at the start matters. It
  shrinks on the way to temperatures where they differ more, and grows on the way to temperatures
  where they become alike.
- **Phases that are close to each other.** The error of the chemical potential is that of the free
  energies divided by the distance of the two fractions. For a narrow region of coexistence, 5 %
  wide for example, run for longer.
- **Near the top of a miscibility gap** the fraction reacts strongly to the chemical potential, so its error grows.
  The function ends with a warning when the two compositions can no longer be told apart.
- **A third phase.** The two phases know only each other. The result is the boundary between them even
  where a third phase is more stable. At a given temperature, the stable phase has the lowest
  $g - \mu x$ at the chemical potential $\mu$ of the equilibrium. Compute it for the third phase with
  `alloy_free_energy`.

To check a boundary, compute a second `crossing` at the other end of it.

## When a crystal is lost

A crystal may melt or turn into another structure during a run, and its numbers are then those of
another phase. MDAPY compares the average position of each atom with its place in the crystal. The
crystal counts as lost when the atoms have moved by more than 8 % of the nearest distance (root mean
square, without the motion of the whole crystal), or when the box has changed its shape by more than
5 %. In crystals that stay, these numbers remained below 4 % and 1 % up to near the melting
point.

If this happens at the start, both functions raise `CalculationFailed`. Later, they leave out the
remaining points and warn. A crystal in which atoms move to other places by diffusion counts as lost
too, although it is still the same phase. This happens only close to the melting point.

With a tuple, `follow_phase_boundary` does not know the perfect crystals. It then compares with the
average positions of the first run.

## Parameters

`alloy_free_energy(crystal, potential, temperature, fractions, *, elements, free_energy,
pressure=0.0, timestep=0.001, equilibration=10.0, duration=50.0, changes_every=50, stiffness=5.0,
barostat="aniso", seed=1, progress=None, cancel=None)`

`follow_phase_boundary(coexistence, potential, temperatures, *, elements=None, pressure=None,
timestep=0.001, equilibration=10.0, duration=50.0, changes_every=50, barostat="aniso", seed=1,
progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the perfect crystal, relaxed, with an `element` column, in a box periodic in every direction |
| `potential` | `EAM`, `NEP` or `MIRAP` | | | the potential. A `MIRAP` must have no message layers, magnetic moments or composition experts |
| `temperature` | float64 | | K | the temperature, positive |
| `fractions` | array_like | | | the fractions of the second element, from the crystal outwards and on one side of it, the first at least 0.01 away |
| `elements` | 2 str | | | the two elements. Fractions are those of the second, and the chemical potential is that of the second minus that of the first. `follow_phase_boundary` needs them only with a tuple |
| `free_energy` | float64 or `FreeEnergyResult` | | eV | the free energy of the crystal per atom at this temperature and pressure. With a result of [`free_energy`](free-energy.md), its `error` becomes part of the errors |
| `coexistence` | `AlloyCoexistence` or tuple | | | the equilibrium at the first temperature, from `crossing`. Or a tuple of the atoms of the first phase, those of the second and the chemical potential in eV, which is taken as exact |
| `temperatures` | array_like | | K | the temperatures, rising or falling. The first is that of the equilibrium |
| `pressure` | float64 | 0.0 | GPa | the pressure. `follow_phase_boundary` takes it from the `AlloyCoexistence` |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | float64 | 10.0 | ps | the length of the equilibration of each run. When the guess of the chemical potential of a held fraction was poor, it is repeated, up to five times |
| `duration` | float64 | 50.0 | ps | the time over which each run is averaged |
| `changes_every` | int32 | 50 | | the steps between rounds of changes of element. A round draws one change for every five atoms |
| `stiffness` | float64 | 5.0 | eV | how strongly a fraction is [held](../simulation/semi-grand-monte-carlo.md#holding-the-fraction) |
| `barostat` | str | `"aniso"` | | how the box changes, `"iso"`, `"aniso"` or `"tri"`, as in [`MolecularDynamics.run`](../simulation/running.md) |
| `seed` | int32 | 1 | | the seed of the random numbers, positive |
| `progress`, `cancel` | | `None` | | see [progress and cancelling](../structures/parallelism.md) |

## Results

`alloy_free_energy` returns an `AlloyFreeEnergy`. P is the number of points, the first of them next to the
perfect crystal. All arrays are read-only.

| Attribute or method | Type | Unit | Meaning |
|---|---|---|---|
| `elements`, `temperature`, `pressure` | | K, GPa | as given |
| `fractions` | (P,) float64 | | the mean fraction at each point |
| `chemical_potentials`, `chemical_potential_errors` | (P,) float64 | eV | the chemical potential of the second element minus that of the first, and its standard error |
| `free_energy`, `free_energy_errors` | (P,) float64 | eV | the free energy per atom with the mixing of the elements, and its standard error |
| `enthalpy` | (P,) float64 | eV | the enthalpy per atom |
| `unlike` | float64 | | the fraction of atoms at the first point that are of another element than in the perfect crystal |
| `exchange_energy` | float64 | eV | the free energy to put two atoms of an ordered crystal, one of each element, in each other's places, without the entropy of where they are. 0 for a pure element |
| `crystal` | `System` | | the perfect crystal |
| `systems` | tuple of `System` | | the atoms at the end of each run |
| `crossing(other)` | `AlloyCoexistence` | | the equilibrium with another phase. If there are several, that of the lowest chemical potential |

An `AlloyCoexistence` contains `elements`, `temperature`, `pressure`, the `chemical_potential` with its
`chemical_potential_error` in eV, the two `fractions` with their `fraction_errors`, and the `systems` and
`crystals` of the two phases.

`follow_phase_boundary` returns an `AlloyPhaseBoundary`. T is the number of temperatures that were
reached.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `elements`, `pressure` | | GPa | of the equilibrium |
| `temperatures` | (T,) float64 | K | the temperatures |
| `chemical_potentials`, `chemical_potential_errors` | (T,) float64 | eV | the chemical potential at the equilibrium, and its standard error |
| `fractions`, `fraction_errors` | (T, 2) float64 | | the fraction in each phase, and its standard error |
| `enthalpies` | (T, 2) float64 | eV | the enthalpy per atom of each phase |
| `corrections` | (T,) float64 | eV | the chemical potential minus that of the run, which was predicted |
| `systems` | tuple of 2 `System` | | the atoms of each phase at the end |

The errors come from the fluctuations within each run, in ten blocks, and include those of the steps before.
They cannot show that the elements have not reached their equilibrium. Repeat a calculation with another `seed`
and with a longer `equilibration` to see this.

## Errors

Both functions raise `InvalidParameter` when

- `elements` are not two different elements, or the atoms contain a third one;
- a phase is not a `System`, has fewer than 100 atoms or is not periodic in every direction;
- the potential is not an EAM, a NEP or a MIRAP without message layers, magnetic moments and composition experts;
- `equilibration` or `duration` is shorter than 200 steps, `changes_every` is larger than the
  equilibration, or another option is invalid.

`alloy_free_energy` also raises it when

- `fractions` are not in order, lie on both sides of the crystal, or start closer than 0.01 to it;
- the `free_energy` is that of another pressure or does not reach the temperature;
- more than 1 % of the atoms would be of the other element next to the perfect crystal.

`crossing` raises it when the two phases differ in `elements`, `temperature` or `pressure`, or when the
compositions do not reach the equilibrium.

`follow_phase_boundary` raises it when `temperatures` do not rise or fall, or when the first
temperature, the `elements` or the `pressure` is not that of the equilibrium.

`MissingProperty` means that a phase has no `element` column. `CalculationFailed` means that a crystal
is lost at the start, or that the two phases have the same composition at the first temperature.

With three elements, two phases in equilibrium differ in more than one composition, and there is a
region of boundaries instead of a line. These functions do not cover this.

## The method

Let $g$ be the free energy per atom, $h$ the enthalpy per atom, $x$ the fraction of the second element,
$\mu$ its chemical potential minus that of the first, $\beta = 1 / k_\mathrm{B} T$ and

$$
f = \beta (g - \mu x), \qquad \mathrm{d}f = h \, \mathrm{d}\beta - x \, \mathrm{d}(\beta \mu).
$$

Two phases are in equilibrium where they have the same $f$ at the same $\beta$ and $\mu$. This is
the common tangent of their free energies.

**The start.** A perfect crystal has the free energy $g_0$ and the fraction $x_0$. When a small fraction $c$
of its atoms has changed the element, and these atoms do not feel each other, then

$$
f = \beta (g_0 - \mu x_0) - c ,
$$

the first term of the low-temperature expansion that [van de Walle and Asta
(2002)](../reference/references.md#vandewalle2002asta) use for lattice models.

**Along the composition.** The fraction is held at each target and the chemical potential $\mu(x)$ is
measured. Its ideal part is integrated exactly, and the remainder by trapezoids:

$$
g(x) = g(x_1) + \int_{x_1}^{x} \mu(x') \, \mathrm{d}x' .
$$

From a pure crystal, the ideal part is $k_\mathrm{B} T \ln(x / (1 - x))$. In an ordered crystal the fraction
$x_0$ of the places belongs to the second element. The ideal part is then the chemical potential
$k_\mathrm{B} T \ln u$ of atoms that do not feel each other on the two kinds of places,

$$
x = x_0 \frac{u}{u + 1 / w} + (1 - x_0) \frac{u}{u + w}, \qquad w = e^{E / 2 k_\mathrm{B} T},
$$

where $E$ is the `exchange_energy`. MDAPY computes it from [virtual changes of
element](chemical-potential.md) in the perfect crystal.

**Along the temperature.** The difference $D = f_2 - f_1$ changes with the differences
$\Delta h = h_2 - h_1$ and $\Delta x = x_2 - x_1$ of the two runs. On the boundary $D = 0$, which gives
the equation of Clausius and Clapeyron,

$$
\frac{\mathrm{d}(\beta \mu)}{\mathrm{d}\beta} = \frac{\Delta h}{\Delta x} .
$$

[Kofke (1993)](../reference/references.md#kofke1993) integrates such an equation with simulations of the
two phases on the way. MDAPY extrapolates the slope from the last two temperatures, runs both phases
once, and sums $D$ over the runs as they were done, by trapezoids. The equilibrium is at
$\beta \mu + D / \Delta x$, and the fraction of each phase moves there with its fluctuation,
$\mathrm{d}x / \mathrm{d}(\beta \mu) = N \langle (x - \langle x \rangle)^2 \rangle$, for $N$ atoms.

!!! quote "Please cite"
    [van de Walle and Asta (2002)](../reference/references.md#vandewalle2002asta) for the start from a
    perfect crystal, [Kofke (1993)](../reference/references.md#kofke1993) for following a boundary,
    and [Sadigh et al. (2012)](../reference/references.md#sadigh2012) for the runs in which the
    fraction is held.
