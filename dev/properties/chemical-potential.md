# Chemical potential differences

<p class="runs-on" markdown>**Runs on** the processor and the [GPU](../simulation/gpu.md), with an [EAM](../simulation/potentials/eam.md), a [NEP](../simulation/potentials/nep.md) or a [MIRAP](../simulation/potentials/mirap.md) potential</p>

To place an alloy in a [phase diagram](phase-diagram.md) you need its free energy, with the
effect of short-range order. `chemical_potential_difference` computes how this free energy
changes with the composition: the chemical potential of one element minus that of another, in
an alloy of fixed composition. When you integrate this slope from a composition whose [free
energy](free-energy.md) is known, you obtain the free energy of the solution.

The function reads configurations of the alloy in equilibrium. In each of them it tries every
atom of either element as the other one and computes the change of the energy. The
configurations themselves stay as they are.

The example is a crystal with three copper atoms for each gold atom at 1000 K. During the
molecular dynamics (MD), [Monte Carlo swaps of
atoms](../simulation/swap-monte-carlo.md#swaps-in-molecular-dynamics) arrange the elements:

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import chemical_potential_difference
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms

potential = EAM.zhou(["Cu", "Au"])
alloy = random_alloy(
    build_crystal("fcc", 3.75, repeat=(6, 6, 6)), {"Cu": 0.75, "Au": 0.25}, seed=1
)
md = MolecularDynamics(alloy, potential, timestep=0.002)
md.velocities(1000.0, seed=1)
run = dict(
    ensemble="npt",
    temperature=1000.0,
    pressure=0.0,
    controls=SwapAtoms(every=20, swaps=1000, seed=1),
)
md.run(2000, **run)  # to equilibrium: the lattice and the arrangement
result = chemical_potential_difference(
    md.iterate(10000, save_every=250, **run), potential, ("Cu", "Au"), 1000.0
)
result.excess, result.error  # -0.799 and 0.001 eV, of gold minus copper
result.forward, result.backward  # from each way alone: -0.799 and -0.802 eV
result.effective  # about how many changes of each way carry the average
```

Plot the changes of the energy in both directions. The two curves cross where the change of the
energy equals the change of the free energy. This is the difference you look for, except for a
term from the masses:

```python
import numpy as np

from mdapy.elements import atomic_masses
from mdapy.units import BOLTZMANN
from mdapy.visualization import plot

copper, gold = atomic_masses(["Cu", "Au"])
masses = 1.5 * BOLTZMANN * 1000.0 * np.log(copper / gold)
bins = np.linspace(-1.5, 0.5, 61)
with plot.style():
    fig, ax = plot.figure("single", 65)
    ax.hist(
        result.forward_changes.ravel(), bins, density=True, histtype="step",
        label="Cu becomes Au",
    )  # fmt: skip
    ax.hist(
        -result.backward_changes.ravel(), bins, density=True, histtype="step",
        label="Au becomes Cu, reversed",
    )  # fmt: skip
    ax.axvline(result.excess - masses, color="0.4", lw=0.8, ls="--")
    ax.set(xlabel="Change of the energy (eV)", ylabel="Density (1/eV)")
    ax.legend()
    plot.save(fig, "images/chemical-potential", formats=("png",))
```

![Histograms of the changes of the energy in both directions](images/chemical-potential.png)

*Changes of the energy in 21 configurations of 864 atoms of Cu-25Au at 1000 K. The dashed line,
which is `excess` without the term from the masses, passes through the point where the curves
cross.*

## The free energy of a solution

The free energy per atom at a fraction $x$ has three parts: the free energy at a starting
fraction $x_0$, the integral of `excess` from $x_0$ to $x$, and the change of the ideal mixing
term, which `excess` leaves out. For a disordered solution, compute `excess` at some compositions
and fit a polynomial to it.

This example computes the fcc and the bcc solution of copper and zinc with the public NEP89 model
([Liang et al. (2026)](../reference/references.md#liang2026)). It takes hours on a GPU and is not
run with the documentation:

<!-- skip-test -->
```python
import numpy as np
from numpy.polynomial import Polynomial

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import NEP
from mdapy.properties.thermodynamics import (
    binary_phase_diagram,
    chemical_potential_difference,
    free_energy,
)
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import SwapAtoms
from mdapy.units import BOLTZMANN

potential = NEP("nep89_20250409.txt", device="cuda")
pair = ("Cu", "Zn")
temperatures = np.arange(700.0, 1001.0, 50.0)


def equilibrium(atoms, temperature, mixed=True):
    """The dynamics after equilibration, and the options to go on with."""
    md = MolecularDynamics(atoms, potential, timestep=0.002)
    md.velocities(temperature, seed=1)
    swaps = SwapAtoms(every=100, swaps=len(atoms), seed=1) if mixed else None
    options = dict(
        ensemble="npt", temperature=temperature, pressure=0.0, controls=swaps
    )
    md.run(25_000, **options)
    return md, options


def excess(phase, a, x, temperature):
    atoms = build_crystal(phase, a, elements="Cu", repeat=(8, 8, 8))
    if x > 0:
        atoms = random_alloy(atoms, {"Cu": 1 - x, "Zn": x}, seed=1)
    md, options = equilibrium(atoms, temperature, mixed=x > 0)
    frames = md.iterate(100_000, save_every=1000, **options)
    return chemical_potential_difference(frames, potential, pair, temperature).excess


def mixing(x):
    return sum(y * np.log(y) for y in (x, 1 - x) if y > 0)


def solution(phase, a, fractions, start):
    """The free energies from that at the first fraction, at each temperature."""
    slopes = [[excess(phase, a, x, t) for x in fractions] for t in temperatures]
    whole = [Polynomial.fit(fractions, s, 3).integ(lbnd=fractions[0]) for s in slopes]
    ideal = BOLTZMANN * temperatures
    return {
        x: (
            temperatures,
            start + [w(x) for w in whole] + ideal * (mixing(x) - mixing(fractions[0])),
        )
        for x in fractions
    }


def relaxed(atoms):
    return minimize(atoms, potential, cell="full", max_stress=1e-2).system


# fcc, from pure copper
copper = relaxed(build_crystal("fcc", 3.63, elements="Cu", repeat=(8, 8, 8)))
start = free_energy(copper, potential, temperatures).free_energy
alpha = solution("fcc", 3.70, np.linspace(0.0, 0.4, 9), start)

# bcc, from ordered CuZn at 300 K, heated until it is disordered
ordered = relaxed(build_crystal("cscl", 2.95, elements=["Cu", "Zn"], repeat=(8, 8, 8)))
heating = np.arange(300.0, 1001.0, 25.0)
enthalpy, atoms = [], ordered
for t in heating:
    md, options = equilibrium(atoms, t)
    md.run(50_000, **options)
    late = md.thermo["step"] > md.step - 50_000
    enthalpy.append(np.mean(md.thermo["total_energy"].to_numpy()[late]) / len(atoms))
    atoms = md.system
first = free_energy(ordered, potential, heating[0]).free_energy[0]
# G / T changes by H d(1 / T): over 1 / T the energies of the atoms, large, integrate exactly
between = 0.5 * (np.array(enthalpy[1:]) + enthalpy[:-1])
steps = np.concatenate([[0.0], between * np.diff(1.0 / heating)])
gibbs = heating * (first / heating[0] + np.cumsum(steps))
start = gibbs[np.isin(heating, temperatures)]
beta = solution("bcc", 2.97, np.linspace(0.5, 0.4, 5), start)

# zinc only closes the diagram at the fraction 1
zinc = relaxed(build_crystal("hcp", 2.66, elements="Zn", repeat=(8, 8, 5)))
far = {1.0: free_energy(zinc, potential, [400.0, 500.0])}
diagram = binary_phase_diagram(
    {"alpha": alpha, "beta": beta, "zinc": far}, temperatures, elements=pair, degree=3
)
[t for t in diagram.tie_lines if {t.first, t.second} == {"alpha", "beta"}]
```

Check these points in such a calculation:

- `forward` and `backward` agree within their errors at every composition, and `excess` stays the
  same with more swaps or a longer run.
- The crystal keeps its structure to the end of each run. For example, bcc copper-zinc is stable
  only at high temperature, and a box that is small or cannot change its shape can hide this.
- An ordered phase starts at a temperature where it is fully ordered, because `free_energy` does
  not include swaps. Its enthalpy is the same on heating and on cooling, and the temperatures are
  close together where the order disappears.
- In an ordered phase `excess` changes steeply near the ideal composition. Choose compositions close
  to each other there, and do not fit a polynomial of low degree.
- `mixing=True` of `free_energy` is for a random alloy. Do not add its entropy to the integral, or to
  a starting point that became disordered on heating.

## Parameters

`chemical_potential_difference(frames, calculator, elements, temperature, *, blocks=10)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `frames` | iterable of `System` | | | configurations of one composition, in equilibrium at the temperature. They can come from `MolecularDynamics.iterate`, from a stored trajectory or from [`swap_monte_carlo`](../simulation/swap-monte-carlo.md), and are read one after the other |
| `calculator` | `EAM`, `NEP` or `MIRAP` | | | the potential that produced the configurations. The changes of the energy are computed in double precision |
| `elements` | 2 str | | | the elements A and B. The result is the chemical potential of B minus that of A. One of them may have no atoms |
| `temperature` | float64 | | K | the temperature of the configurations, positive |
| `blocks` | int32 | 10 | | the number of blocks of consecutive frames from which the errors are estimated, at least 2. With fewer frames than blocks, each frame is a block |

The system may contain other elements, whose atoms stay as they are. Frames from a run at constant
pressure give the slope of the Gibbs energy, and frames from a run at constant volume give the
slope of the Helmholtz energy.

## Results

`chemical_potential_difference` returns a `ChemicalPotentialDifference`, whose arrays are
read-only. F is the number of frames, and A and B are the numbers of atoms of the two elements.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `elements` | tuple of str | | the elements A and B |
| `temperature` | float64 | K | the temperature |
| `fraction` | float64 | | the number of B atoms divided by the number of A and B atoms |
| `excess` | float64 | eV | the difference without the term of ideal mixing, from the changes in both directions |
| `error` | float64 | eV | the standard error of `excess`, NaN for a single frame |
| `forward`, `backward` | float64 or `None` | eV | the same difference only from the changes of A into B, and only from those of B into A. `None` when there are no atoms to change |
| `forward_error`, `backward_error` | float64 or `None` | eV | the standard errors of `forward` and `backward` |
| `effective` | tuple of 2 float64 | | about how many changes in each direction determine the average, 0 when there are none |
| `forward_changes` | (F, A) float64 | eV | the change of the energy when each A atom becomes B, in each frame |
| `backward_changes` | (F, B) float64 | eV | the change of the energy when each B atom becomes A, in each frame |

For a mixture with the fraction $x$ of B atoms, the complete difference is `excess` plus
$k_\mathrm{B} T \ln(x / (1 - x))$, where $k_\mathrm{B}$ is the Boltzmann constant and $T$ the
temperature. It contains the energy difference between free atoms of the two elements in the
potential. This part cancels when you compare phases computed with the same potential.

## When it is not converged

The few changes of lowest energy determine the average. If the changes have a spread $\sigma$, it
takes about $e^{(\sigma / k_\mathrm{B} T)^2}$ independent changes to find them. A spread of up to
about 2.5 $k_\mathrm{B} T$ works well, but one of 4 $k_\mathrm{B} T$ is out of reach. The spread
is large for elements of very different size, in dense liquids and at low temperatures.

The function warns when

- fewer than about 100 changes determine the average of one direction, or
- the two directions differ by more than three times their error, and also by more than 1 meV and
  more than $10\, k_\mathrm{B} T$ divided by the number of A and B atoms.

In a pure crystal there is only one direction, so compare the result with that of a composition close
to it. The `error` describes only the configurations you give. It cannot show that the arrangement of
the elements has not reached equilibrium.

## Cost

One frame takes about as long as one swap for every two atoms. With NEP and MIRAP this is the time of
several to some tens of MD steps. Frames that are close in time are nearly the same, so one frame in
500 to 1000 steps is enough and adds little to the time of the run.

## Errors

`chemical_potential_difference` raises `InvalidParameter` when

- the potential is not an EAM, a NEP or a MIRAP potential;
- the EAM is an average-atom potential, or the MIRAP model is magnetic or has message layers or
  composition experts;
- `elements` are not two different elements, the potential does not contain one of them, or the
  system has no atom of either;
- there are no frames, or their compositions differ;
- `frames` is a single `System` instead of a list;
- `temperature` or `blocks` is invalid.

It raises `MissingProperty` when a frame has no `element` column, and `CalculationFailed` when a
change of the energy is not finite, for example because atoms overlap.

A MIRAP model with composition experts mixes its networks by the composition of the whole system. One
changed atom then changes the energy of all atoms. To use such a model here, train it with
`mole_experts` set to `False`.

## The method

One of the $N_A$ atoms of element A becomes B while all positions stay fixed, and the potential
energy changes by $\Delta U$. With $N_B$ atoms of B before the change and the atomic masses $m_A$
and $m_B$, the free energy $F$ changes by

$$
F(N_A - 1, N_B + 1) - F(N_A, N_B) = -k_\mathrm{B} T \left[ \ln \frac{N_A}{N_B + 1}
+ \frac{3}{2} \ln \frac{m_B}{m_A}
+ \ln \left\langle e^{-\Delta U / k_\mathrm{B} T} \right\rangle \right],
$$

where $\langle \cdot \rangle$ is the mean over the A atoms and the configurations. This is exact for
any number of atoms. It also holds for the Gibbs energy at constant pressure, because neither the
volume nor the number of atoms changes. The first term is the ideal mixing, and the other two
together are `forward`. The second term comes from the momenta. It uses the standard masses of the
elements, even when the system has a `mass` column. `backward` is computed in the same way from the B
atoms that become A, with the sign reversed.

`excess` combines both directions with the acceptance ratio method of [Bennett
(1976)](../reference/references.md#bennett1976). It is the sum of the term from the masses and the
$\Delta$ that satisfies

$$
\sum_{A \to B} f\!\left( \ln \frac{n_A}{n_B} + \frac{\Delta U - \Delta}{k_\mathrm{B} T} \right)
= \sum_{B \to A} f\!\left( \ln \frac{n_B}{n_A} + \frac{\Delta U + \Delta}{k_\mathrm{B} T} \right),
\qquad f(y) = \frac{1}{1 + e^{y}},
$$

where $n_A$ and $n_B$ are the numbers of changes in the two directions. The method gives the most
weight to the changes that both directions reach, so it does not depend on the rare changes at the
end of either distribution. It assumes two compositions that differ by one atom, but here both
directions start from the same composition. This leaves an error of about the slope of `excess`
against the fraction, divided by the number of atoms.

The errors are estimated by leaving out one block of frames after the other. The trial changes of
element follow [Sindzingre et al. (1987)](../reference/references.md#sindzingre1987). [Trinkle
(2025)](../reference/references.md#trinkle2025) used them to compute a phase diagram of three
elements.

!!! quote "Please cite"
    [Sindzingre et al. (1987)](../reference/references.md#sindzingre1987) for the changes of
    element, and [Bennett (1976)](../reference/references.md#bennett1976) for combining both
    directions.
