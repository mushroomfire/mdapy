# Chemical potential differences

<p class="runs-on" markdown>**Runs on** the processor and on the [GPU](../simulation/gpu.md), with an [EAM](../simulation/potentials/eam.md), a [NEP](../simulation/potentials/nep.md) or a [MIRAP](../simulation/potentials/mirap.md) potential</p>

`mdapy.properties.thermodynamics.chemical_potential_difference(frames, calculator,
elements, temperature, *, blocks=10)` gives the chemical potential of one element minus that of
another in an alloy of fixed composition. In configurations in equilibrium every atom of
either element is tried as the other: the change of the energy is computed and nothing is
changed. The difference is the slope of the free energy against the composition. Integrated from a
composition of known [free energy](free-energy.md) it gives that of a solution, its
short-range order included, for a [phase diagram](phase-diagram.md).

A crystal of three copper atoms to one of gold at 1000 K, its elements arranged by
[swaps](../simulation/swap-monte-carlo.md#swaps-in-molecular-dynamics) during the dynamics:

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
    md.iterate(5000, save_every=250, **run), potential, ("Cu", "Au"), 1000.0
)
result.excess, result.error  # -0.800 and 0.003 eV, of gold minus copper
result.forward, result.backward  # from each way alone: -0.801 and -0.801 eV
result.effective  # about how many changes of each way carry the average
```

The changes of the energy both ways. The two curves cross where a change costs as much
free energy as energy, which is the difference sought but for the masses:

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

![Histograms of the changes of the energy both ways](images/chemical-potential.png)

*Changes of the energy in 20 configurations of 864 atoms of Cu-25Au at 1000 K. The dashed
line is `excess` without the term of the masses.*

## The free energy of a solution

The free energy per atom at a fraction $x$ is that at a start $x_0$, the integral of
`excess`, and the ideal mixing, which `excess` leaves out. A polynomial through `excess`
at some compositions is enough for a disordered solution. Copper and zinc, an fcc and a bcc
solution, with the public NEP89 model
([Liang et al. (2026)](../reference/references.md#liang2026)). This takes hours on a GPU and is
not run with the documentation:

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

What to check in such a calculation:

- `forward` and `backward` agree within their errors at every composition, and more swaps or a
  longer run do not move `excess`.
- The crystal is the one meant to the end of each run: bcc copper-zinc is stable only at high
  temperature, and a small or a stiff box can hide that.
- An ordered phase starts from a temperature at which it is fully ordered, as `free_energy`
  knows nothing of swaps. Its enthalpy is the same on heating and on cooling, and the
  temperatures are close where the order is lost.
- While a phase is ordered, `excess` changes steeply near its ideal composition: take compositions
  close to each other there, and no polynomial of low degree.
- `mixing=True` of `free_energy` is for a random alloy. It is not added to the integral, nor to
  a start that heating has disordered.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `frames` | iterable of `System` | | | configurations in equilibrium at the temperature, of one composition: from `MolecularDynamics.iterate`, a stored trajectory, or [`swap_monte_carlo`](../simulation/swap-monte-carlo.md) |
| `calculator` | `EAM`, `NEP` or `MIRAP` | | | the potential of the configurations; it computes the changes in double precision |
| `elements` | 2 str | | | A and B: the result is of B minus A; one of them may have no atoms |
| `temperature` | float64 | | K | the temperature of the configurations |
| `blocks` | int32 | 10 | | blocks of frames that follow each other for the errors, at most one a frame |

Atoms of other elements may be there and stay as they are. Frames of a run at constant
pressure give the slope of the Gibbs energy, those at constant volume that of the Helmholtz
energy.

## Results

`chemical_potential_difference` returns a `ChemicalPotentialDifference`; arrays are read-only.

| Attribute | Type | Meaning |
|---|---|---|
| `elements` | tuple of str | A and B |
| `temperature` | float64 | the temperature in K |
| `fraction` | float64 | the number of B atoms over that of A and B atoms |
| `excess` | float64 | the difference without the term of ideal mixing, eV, from the changes both ways |
| `error` | float64 | its standard error, eV; NaN from a single frame |
| `forward`, `backward` | float64 or None | the same from the changes of A into B alone, and of B into A alone; None without atoms of that element |
| `forward_error`, `backward_error` | float64 or None | their standard errors, eV |
| `effective` | tuple of float64 | about how many changes of each way carry its average |
| `forward_changes` | (F, A) float64 | the change of the energy in eV when each A atom becomes B, in each frame |
| `backward_changes` | (F, B) float64 | the same of each B atom that becomes A |

In a mixture of $x$ B atoms the whole difference is `excess` plus
$k_\mathrm{B} T \ln(x / (1 - x))$. It includes the difference of the energies of the free
atoms of the potential, which cancels between the phases of one potential.

## When it is not converged

The average is carried by the few changes of lowest energy. With a spread
$\sigma$ of the changes it takes some $e^{(\sigma / k_\mathrm{B} T)^2}$ independent ones to
see them: a spread of up to about 2.5 $k_\mathrm{B} T$ is no trouble, one of 4 is out of reach.
Elements of very different size, dense liquids and low temperatures have a large spread.
The function warns when

- fewer than about 100 changes carry the average of one way, or
- the two ways differ by more than three times their error, by more than 1 meV and by more
  than ten $k_\mathrm{B} T$ over the number of atoms.

A pure crystal has one way only: compare it with a composition close to it. `error` comes from the
configurations given and knows nothing of an arrangement that is not in equilibrium.

## Cost

One frame costs about as much as a swap for every two atoms: with NEP and MIRAP, several to
some tens of steps of molecular dynamics. Frames that follow each other closely say little
new, so one in 500 to 1000 steps is enough and adds little to the run.

## Errors

`InvalidParameter` for a potential other than EAM, NEP and MIRAP, a MIRAP model with message
layers, magnetic or with composition experts, an average-atom EAM, elements that are not two
different ones, that the potential does not hold or of which there is no atom at all, no frames,
frames of different compositions, a single `System` in place of a list, or an invalid temperature or
`blocks`; `MissingProperty` if a frame has no elements; `CalculationFailed` if a change of
the energy is not finite.

A MIRAP model with composition experts mixes its networks by the composition of the whole
system, so that one atom changes the energy of all. For this method train with
`mole_experts` false.

## The method

With $\Delta U$ the change of the potential energy when one of the $N_A$ atoms of A becomes B,
at fixed positions, the free energy changes by

$$
F(N_A - 1, N_B + 1) - F(N_A, N_B) = -k_\mathrm{B} T \left[ \ln \frac{N_A}{N_B + 1}
+ \frac{3}{2} \ln \frac{m_B}{m_A}
+ \ln \left\langle e^{-\Delta U / k_\mathrm{B} T} \right\rangle \right],
$$

exactly for any number of atoms, and so does the Gibbs energy at constant pressure, as neither the
volume nor the number of atoms changes. The first term is the ideal mixing; the other two are
`forward`. The second comes from the momenta, with the masses of the elements, as in
`free_energy`. `backward` is the same for an atom of B that becomes A, with the sign reversed.

`excess` joins both by the acceptance ratio of
[Bennett (1976)](../reference/references.md#bennett1976): the $\Delta$ at which

$$
\sum_{A \to B} f\!\left( \ln \frac{n_A}{n_B} + \frac{\Delta U - \Delta}{k_\mathrm{B} T} \right)
= \sum_{B \to A} f\!\left( \ln \frac{n_B}{n_A} + \frac{\Delta U + \Delta}{k_\mathrm{B} T} \right),
\qquad f(y) = \frac{1}{1 + e^{y}},
$$

with $n_A$ and $n_B$ changes of each way. It weighs most the changes that both ways reach, and
needs no tail of either. Both ways start from one composition where the ratio asks for two that
are one atom apart, which leaves an error of the order of the slope of `excess` over the number of atoms.

The errors leave out one block of frames after the other. The trials are those of
[Sindzingre et al. (1987)](../reference/references.md#sindzingre1987), and
[Trinkle (2025)](../reference/references.md#trinkle2025) computed a phase diagram of three elements
with them.

!!! quote "Please cite"
    [Sindzingre et al. (1987)](../reference/references.md#sindzingre1987) for the changes of
    element, and [Bennett (1976)](../reference/references.md#bennett1976) for the average
    of both ways.
