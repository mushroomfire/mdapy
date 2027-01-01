# Phase diagrams of two elements

`binary_phase_diagram` shows which phases of an alloy of two elements are stable at each
composition and temperature. You give it the [free energies](free-energy.md) of the phases
at several compositions. It finds where one phase is stable and where two phases coexist.

The example is copper and nickel, with a solid and a liquid at five compositions:

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import NEP
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import binary_phase_diagram, free_energy

potential = NEP("nep.txt")
temperatures = np.arange(900.0, 2101.0, 25.0)
solid, liquid = {}, {}
for x in (0.0, 0.25, 0.5, 0.75, 1.0):
    a = 3.63 * (1 - x) + 3.52 * x
    atoms = random_alloy(
        build_crystal("fcc", a, repeat=(8, 8, 8)), {"Cu": 1 - x, "Ni": x}, seed=7
    )
    atoms = minimize(atoms, potential, cell="full", max_stress=1e-2).system
    options = dict(switching=50, scan=200, repeats=2)
    solid[x] = free_energy(atoms, potential, temperatures, mixing=0 < x < 1, **options)
    liquid[x] = free_energy(
        atoms,
        potential,
        temperatures[::-1],
        phase="liquid",
        equilibration=15,
        melt_temperature=2800,
        **options,
    )

diagram = binary_phase_diagram(
    {"fcc": solid, "liquid": liquid},
    np.arange(1100.0, 1701.0, 5.0),
    elements=("Cu", "Ni"),
    degree=3,
)
diagram.phases_at(1400.0, 0.5)  # the stable phases, one or two
diagram.tie_lines[0]  # which two phases, at which fractions
```

`plot.phase_diagram` draws the boundaries. The code below also shades the region in which
two phases coexist, and marks its widest tie line:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.phase_diagram(diagram, ax=ax)
    ties = diagram.tie_lines
    ax.fill_betweenx(
        [t.temperature for t in ties],
        [t.first_fraction for t in ties],
        [t.second_fraction for t in ties],
        color="0.88",
        lw=0,
    )
    widest = max(ties, key=lambda t: t.second_fraction - t.first_fraction)
    ax.plot([widest.first_fraction, widest.second_fraction], [widest.temperature] * 2,
            color="0.4", lw=0.8)  # fmt: skip
    ax.annotate(
        "liquid + fcc",
        (widest.second_fraction, widest.temperature),
        (0.62, 1380),
        arrowprops=dict(arrowstyle="->", lw=0.6),
    )
    plot.save(fig, "images/phase-diagram", formats=("png",))
```

![Phase diagram of copper and nickel, with a narrow lens in which liquid and fcc crystal coexist](images/phase-diagram.png)

*Phase diagram of copper and nickel with the UNEP16 model ([Song et al.
(2024)](../reference/references.md#song2024); [Wu et al.
(2026)](../reference/references.md#wu2026torchnep)), from 2048 atoms at each composition.
The free energies were computed with the same model in LAMMPS. Below the shaded lens the
alloy is a solid solution at every composition, as in experiments. The model melts both
elements at lower temperatures than experiments do, copper at 1220 K instead of 1358 K and
nickel at 1590 K instead of 1728 K.*

## Reading the diagram

The upper line is the liquidus, and above it the alloy is entirely liquid. The lower line is
the solidus, and below it the alloy is entirely solid. In the lens between them a liquid and
a crystal of different compositions coexist. Their compositions are the two ends of the tie
line at that temperature, and their amounts follow from the lever rule. For example, the
widest tie line lies at 1435 K. There, an alloy with 40 % Ni consists of about half liquid
with 35.5 % Ni and half crystal with 44.8 % Ni.

A single element at a fixed pressure melts at one temperature, and here the two lines meet
at the pure elements. The composition of an alloy is one more variable, so its two phases
coexist over a range of temperatures.

## Parameters

`binary_phase_diagram(phases, temperatures, *, elements=("A", "B"), points=1001, degree=4)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `phases` | mapping | | | the name of each phase, with a mapping from the fraction of the second element to the free energy there. A free energy is a [`FreeEnergyResult`](free-energy.md#results), or a pair of (T,) temperatures in K and (T,) free energies in eV per atom |
| `temperatures` | array_like | | K | the temperatures of the diagram |
| `elements` | 2 str | `("A", "B")` | | the names of the elements, for the labels |
| `points` | int32 | 1001 |  | the number of fractions from 0 to 1, at least 3 |
| `degree` | int32 | 4 |  | the largest degree of the polynomials in the fraction |

**Compounds and solutions.** A phase with one fraction is a compound of that composition. A
phase with several fractions is a solution between the lowest and the highest of them. In
between, its free energy is a polynomial in the fraction plus the free energy of ideal
mixing. At least one phase must reach each of the fractions 0 and 1.

**The entropy of mixing.** The free energies must include it.
[`free_energy`](free-energy.md) includes it for a liquid by itself, and for a random solid
solution with `mixing=True`. The dynamics cannot produce short-range order in a solid
solution, so its effect is missing. [`alloy_free_energy`](alloy-phase-boundaries.md) includes it.
For two phases, that page also computes the boundary between them directly.

**The pressure.** All free energies must be at the same pressure. The function does not
check this.

**The temperatures.** Outside its own temperatures a free energy continues along a straight
line through its last five points. A free energy given at a single temperature is taken as
constant. A phase out there has usually already lost to another, for example a crystal far
above its melting point.

For a phase diagram at 0 K with any number of elements, from formation energies, use the
`PhaseDiagram` of [pymatgen](https://pymatgen.org). You can also give it free energies at
one temperature as the energies of its entries.

## Results

`binary_phase_diagram` returns a `BinaryPhaseDiagram`. All arrays are read-only.

| Attribute or method | Type | Meaning |
|---|---|---|
| `elements` | tuple of str | the two elements. The fraction is that of the second |
| `phases` | tuple of str | the names of the phases |
| `temperatures` | (T,) float64 | the temperatures in K |
| `fractions` | (X,) float64 | the fractions of the second element |
| `stable` | (T, X) int64 | the index in `phases` of the stable phase, or -1 where two phases coexist |
| `tie_lines` | tuple of `TieLine` | the pairs of phases in equilibrium, by temperature and fraction |
| `phases_at(temperature, fraction)` | tuple of str | the one or two stable phases at the nearest temperature of the diagram |

A `TieLine` holds the `temperature` in K, the names of the two phases, `first` and `second`,
and their fractions, `first_fraction` and `second_fraction`. The first phase has the lower
fraction. Both have the same name when a solution separates into two compositions.

`plot.phase_diagram(result, *, ax=None, labels=True)` draws the ends of the tie lines
against the temperature. It writes the name of each phase in the middle of the region where
it is the only one.

## Errors

`binary_phase_diagram` raises `InvalidParameter` when

- there are no phases, or a phase has no free energies;
- a fraction is not between 0 and 1, or no phase reaches the fractions 0 and 1;
- a free energy does not have one value for each of its temperatures;
- `temperatures`, `points`, `degree` or `elements` is invalid.

`phases_at` raises it for a fraction that is not between 0 and 1.

## Definition

Let $G_p(x, T)$ be the free energy per atom of phase $p$, where $x$ is the fraction of the
second element. At each temperature the stable phases are those on the lower convex hull of
all $G_p(x, T)$ against $x$. A straight piece of the hull between two points is a tie line.
Its two phases have the same chemical potentials of both elements. The free energy of a
solution is

$$
G(x, T) = \sum_k a_k(T) x^k + k_B T \left[ x \ln x + (1 - x) \ln (1 - x) \right],
$$

where $k_B$ is the Boltzmann constant. The second term is the free energy of ideal mixing.
The first is a polynomial whose coefficients $a_k(T)$ are fitted to the given free energies
at each temperature. Its degree is `degree`, or one less than the number of fractions if
that is smaller.
