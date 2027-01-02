# Stability of phases at 0 K

`phase_stability` tells you which compounds of an alloy are stable against each other at
0 K, for any number of elements. You give it the energies of the compounds. It returns how
far each one lies above the convex hull, into which phases it decomposes, and the chemical
potentials at which a stable phase exists, for example for the formation energies of
[defects](charged-defects.md). For two elements against temperature, see [phase diagrams of
two elements](phase-diagram.md).

## From structures and a potential

Relax each crystal and pass the relaxed systems to the function. It reads the elements
from the `element` column and the energy of the cell from `info["energy"]`, which
[`minimize`](../simulation/minimize.md) sets. The example uses the Al-Zr-Cu potential of
Cheng, Ma and Sheng. Download `ZrCuAl.lammps.eam` from [its authors'
page](https://sites.google.com/site/eampotentials/table/zrcual).

<!-- skip-test -->
```python
from mdapy.build import build_crystal, build_from_space_group
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import phase_stability
from mdapy.simulation import minimize

potential = EAM("ZrCuAl.lammps.eam")
al2cu = build_from_space_group(
    "I4/mcm", ["Cu", "Al"], [(0, 0, 0.25), (0.158, 0.658, 0)], a=6.07, c=4.87
)
cuzr2 = build_from_space_group(
    "I4/mmm", ["Cu", "Zr"], [(0, 0, 0), (0, 0, 1 / 3)], a=3.22, c=11.18
)
crystals = {
    "Al": build_crystal("fcc", 4.05, elements="Al"),
    "Cu": build_crystal("fcc", 3.61, elements="Cu"),
    "Zr": build_crystal("hcp", 3.23, c=5.15, elements="Zr"),
    "Al2Cu": al2cu,
    "AlCu3": build_crystal("d0_3", 5.85, elements=("Cu", "Al")),
    "CuZr": build_crystal("cscl", 3.26, elements=("Cu", "Zr")),
    "CuZr2": cuzr2,
    "Al3Zr": build_crystal("d0_22", 3.9, c=9.0, elements=("Al", "Zr")),
    "Al2Zr": build_crystal("c14", 5.28, c=8.75, elements=("Zr", "Al")),
    "AlZr3": build_crystal("l1_2", 4.39, elements=("Zr", "Al")),
    "Cu2ZrAl": build_crystal("l2_1", 6.22, elements=("Cu", "Zr", "Al")),
}
relaxed = {
    name: minimize(crystal, potential, cell="full", max_stress=0.1).system
    for name, crystal in crystals.items()
}
result = phase_stability(relaxed)
result.table()
```

With this potential every compound of the list is on the hull except Al<sub>3</sub>Zr,
which lies 0.022 eV per atom above it and would decompose into Al and Al<sub>2</sub>Zr.
These are results of this potential for these structures, and a structure that you leave
out of the list cannot compete. For any other calculator, DFT included, set the energy
yourself with
`system.with_info(energy=calculator.compute(system, ("energy",)).energy)`.

!!! warning

    All energies must come from the same method with the same settings. A mixture of
    potentials, functionals or cutoffs gives a hull that means nothing.

## From energies

Instead of a system you can give a pair of a composition and an energy in eV of that many
atoms. Every element needs an entry of its own. If you only have formation energies, give
the elements the energy 0. These are the rounded formation energies of the run above:

```python
from mdapy.properties.thermodynamics import phase_stability

# name: composition, formation energy in eV per atom
known = {
    "Al": ({"Al": 1}, 0.0),
    "Cu": ({"Cu": 1}, 0.0),
    "Zr": ({"Zr": 1}, 0.0),
    "Al2Cu": ({"Al": 2, "Cu": 1}, -0.169),
    "AlCu3": ({"Al": 1, "Cu": 3}, -0.203),
    "CuZr": ({"Cu": 1, "Zr": 1}, -0.137),
    "CuZr2": ({"Cu": 1, "Zr": 2}, -0.095),
    "Al3Zr": ({"Al": 3, "Zr": 1}, -0.323),
    "Al2Zr": ({"Al": 2, "Zr": 1}, -0.459),
    "AlZr3": ({"Al": 1, "Zr": 3}, -0.265),
    "Cu2ZrAl": ({"Al": 1, "Cu": 2, "Zr": 1}, -0.282),
}
entries = {
    name: (composition, energy * sum(composition.values()))
    for name, (composition, energy) in known.items()
}
result = phase_stability(entries)

result.above_hull[result.names.index("Al3Zr")]  # 0.021 eV per atom
result.decomposition("Al3Zr")  # a quarter of the atoms as Al, the rest as Al2Zr
result.decomposition({"Al": 1, "Cu": 1, "Zr": 1})  # the phases at this composition
```

For two or three elements, `plot.convex_hull` draws the hull:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.convex_hull(result, ax=ax)
    plot.save(fig, "images/phase-stability", formats=("png",))
```

![Triangle of Al-Cu-Zr compositions with the phases in equilibrium joined](images/phase-stability.png){ width="65%" }

*The compositions of Al, Cu and Zr. Each black point is a stable phase, and a line joins two
phases that can coexist. The colored point is Al<sub>3</sub>Zr, above the hull.*

## Chemical potentials of a phase

A stable phase exists only while no other phase is more favorable than it. This limits the
chemical potentials of the elements to a region, and `stability_region` returns its
vertices. At each vertex the phase coexists with the other phases named there.

```python
region = result.stability_region("Cu2ZrAl")
for potentials, phases in zip(region.relative, region.coexisting):
    print(potentials.round(3), phases)
region.rich("Al")  # the chemical potentials in eV where Al is most abundant

with plot.style():
    fig, ax = plot.figure("single")
    plot.stability_region(region, ax=ax)
    plot.save(fig, "images/stability-region", formats=("png",))
```

![Region of the chemical potentials of Al and Zr in which Cu2ZrAl is stable](images/stability-region.png){ width="60%" }

*The chemical potentials of Al and Zr, relative to the pure elements, at which
Cu<sub>2</sub>ZrAl is stable. The potential of Cu follows from them. Each side is labelled
with the phase that forms beyond it.*

For the formation energy of a defect, pass one vertex to
[`defect_formation_energy`](charged-defects.md), for example
`defect_formation_energy(perfect, defect, e_perfect, e_defect, region.rich("Al"))`. The
potentials are then on the scale of your energies. For a dopant, put its compounds into the
entries too. The vertex at which the dopant has its highest potential is then the
solubility limit.

An element that the phase does not contain has no lower limit. The region is cut off at
`lowest`, by default -10 eV relative to the pure element, and `bounded` is False at the
vertices there.

## Parameters

| Call | Meaning |
|---|---|
| `phase_stability(entries)` | `entries` maps each name to a `System` with `element` and `info["energy"]` (eV, the whole cell), or to a pair of a composition, a mapping from element to number of atoms, and the energy in eV of these atoms |
| `result.decomposition(which)` | `which` is the name of an entry or a composition |
| `result.hull_energy(composition)` | the formation energy of the best mixture of phases in eV per atom |
| `result.stability_region(name, *, lowest=-10.0)` | `name` is a stable entry, `lowest` is in eV relative to the pure element |
| `region.rich(element)` | the vertex with the highest potential of `element` |
| `plot.convex_hull(result, *, ax=None, labels=True, above=None)` | two or three elements. `above` hides the entries farther above the hull than this in eV per atom |
| `plot.stability_region(region, *, ax=None, axes=None)` | three elements. `axes` are the two elements of the axes |

The energies are at 0 K and at zero pressure. To compare at a temperature or a pressure,
give free energies or enthalpies instead, for gases from
[`gas_chemical_potential`](insertion.md). MDAPY applies no corrections to DFT energies,
such as one for the O<sub>2</sub> molecule.

## Results

`phase_stability` returns a `PhaseStability`. All arrays are read-only and follow the order
of the entries.

| Attribute or method | Type | Meaning |
|---|---|---|
| `elements` | tuple of str | the elements, in alphabetical order |
| `names` | tuple of str | the names of the entries |
| `fractions` | (M, n) float64 | the atom fraction of each element |
| `energy` | (M,) float64 | the energy in eV per atom |
| `references` | (n,) float64 | the lowest energy of each pure element in eV per atom |
| `formation_energy` | (M,) float64 | the energy minus that of the elements in eV per atom |
| `above_hull` | (M,) float64 | the energy above the hull in eV per atom, 0 for a stable entry |
| `without_composition` | (M,) float64 | the energy relative to the hull built without this composition, in eV per atom. It is negative for a stable compound |
| `stable` | (M,) bool | whether the entry is on the hull. Entries up to 1e-8 eV per atom above it count |
| `decompositions` | tuple of dict of str to float64 | the stable phases and the fraction of the atoms in each |
| `table()` | polars.DataFrame | one row for each entry |

The `without_composition` energy is also called the decomposition energy
([Bartel 2022](../reference/references.md#bartel2022)). For a pure element, and for a
composition without a stable entry, it equals `above_hull`.

A `StabilityRegion` contains these:

| Attribute or method | Type | Meaning |
|---|---|---|
| `phase`, `phases` | str, tuple of str | the name you asked for, and all stable entries of its composition |
| `elements` | tuple of str | the elements |
| `fractions` | (n,) float64 | the atom fractions of the phase |
| `vertices` | (V, n) float64 | the chemical potentials in eV on the scale of the energies |
| `relative` | (V, n) float64 | the same relative to the pure elements |
| `coexisting` | tuple of tuple of str | the phases in equilibrium at each vertex |
| `bounded` | (V,) bool | False where an absent element is at `lowest` |
| `lowest` | float64 | the cut-off of absent elements in eV |
| `chemical_potentials` | tuple of dict of str to float64 | one for each vertex |
| `rich(element)` | dict of str to float64 | the vertex where `element` is richest. Of several, the one with the highest potentials of the other elements in alphabetical order |

## Errors

`phase_stability` raises `InvalidParameter` when there are no entries, when an entry, a
composition or an energy is invalid, and when an element has no entry of the pure element.
It raises `MissingProperty` for a system without an `element` column or `info["energy"]`.
`stability_region` raises `InvalidParameter` for an unknown or unstable entry and for a
`lowest` that is not negative or lies above the whole region. `plot.convex_hull` and
`plot.stability_region` raise it for other numbers of elements. Use `table()` and
`chemical_potentials` there.

## Definition

Let $x_i$ be the atom fractions of entry $i$ and $f_i$ its formation energy per atom. The
hull at a composition $b$ is the lowest energy of a mixture of the entries,

$$
H(b) = \min_{w \ge 0} \sum_j w_j f_j \quad \text{with} \quad \sum_j w_j x_j = b .
$$

The energy above the hull is $f_i - H(x_i)$. The chemical potentials $\mu$, relative to the
pure elements, at which a stable phase $p$ exists satisfy

$$
x_p \cdot \mu = f_p, \qquad x_q \cdot \mu \le f_q \text{ for every other stable phase } q.
$$

MDAPY solves the first problem with a simplex method and finds the vertices of the second
with the double description method. The construction of phase diagrams from computed
energies follows [Ong et al. (2008)](../reference/references.md#ong2008).
