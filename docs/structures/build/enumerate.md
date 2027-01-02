# All ordered structures and magnetic orders

To find the ground state of an alloy, or to collect structures for a DFT or MLIP training
set, you need every way to arrange the elements on a lattice, and each way only once.
`ordered_structures` lists these arrangements up to a cell size that you choose.
`magnetic_orders` does the same for collinear magnetic moments, up or down. Both follow the
method of [Hart and Forcade (2008)](../../reference/references.md#hart2008).

```python
from mdapy.build import build_crystal, ordered_structures

sites = build_crystal("fcc", 3.85, elements="Cu")
structures = ordered_structures(sites, ["Cu", "Au"], cells=4)
print(len(structures))  # 29
print(structures.table())
```

Here `cells=4` means supercells of up to four primitive cells of fcc, so up to four atoms.
The number of structures is known at once, before any of them is made. `structures` is not
a list: each `System` is made when a loop asks for it.

Which of these structures does a potential prefer? The next block relaxes each of them with
the [EAM](../../simulation/potentials/eam.md) potential of Zhou and computes its formation
energy per atom, with the relaxed pure metals as the reference.

```python
from mdapy.calculators import EAM
from mdapy.simulation import minimize

calculator = EAM.zhou(["Cu", "Au"])
relaxed = []
for system in structures:
    relaxed.append(minimize(system, calculator, cell="full").system)
energies = [calculator.compute(s, ("energy",)).energy / len(s) for s in relaxed]
gold = [s["element"].tolist().count("Au") / len(s) for s in relaxed]
pure = {x: e for x, e in zip(gold, energies) if x in (0.0, 1.0)}
formation = [e - (1 - x) * pure[0.0] - x * pure[1.0] for x, e in zip(gold, energies)]

lowest = {}  # gold fraction: index of the structure of lowest energy
for i, x in enumerate(gold):
    if x not in lowest or formation[i] < formation[lowest[x]]:
        lowest[x] = i
```

```python
import numpy as np
from mdapy.analysis import SpaceGroup
from mdapy.transform import orthogonal_cell, replicate
from mdapy.visualization import plot, render, write_png

with plot.style():
    fig, ax = plot.figure("single", 60)
    ax.plot(gold, formation, "o", color="0.65", label="all structures")
    ax.plot(
        list(lowest),
        [formation[i] for i in lowest.values()],
        "o",
        color=plot.COLORS[0],
        label="lowest of a composition",
    )
    ax.set_xlabel("fraction of Au")
    ax.set_ylabel("formation energy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/enumerate-energies", formats=("png",))

pictures = []
for x in (0.25, 0.5, 0.75):
    cell = orthogonal_cell(relaxed[lowest[x]], tolerance=1e-3)
    n = [round(7.8 / length) for length in np.linalg.norm(cell.box.matrix, axis=1)]
    block = replicate(cell, n)
    pictures.append(render(block, radius=0.85, width=500, height=500, legend=True))
    print(
        x,
        SpaceGroup(tolerance=1e-2).compute(cell).symbol,
        round(formation[lowest[x]], 3),
    )
write_png("images/enumerate-ground-states.png", np.hstack(pictures))
```

![Formation energies of all Cu-Au structures of up to four atoms](images/enumerate-energies.png)

*Formation energy of every fcc Cu-Au structure of up to four atoms, against the fraction of
gold. Every mixed structure lies below zero, so this potential favors mixing at every
composition.*

![The Cu-Au structures of lowest energy](images/enumerate-ground-states.png)

*The structures of lowest energy at 25, 50 and 75 % gold: L1<sub>2</sub> Cu<sub>3</sub>Au,
L1<sub>0</sub> CuAu and L1<sub>2</sub> CuAu<sub>3</sub>.*

The first two agree with the density functional study of
[Ozolins et al. (1998)](../../reference/references.md#ozolins1998), which finds
L1<sub>2</sub> Cu<sub>3</sub>Au and L1<sub>0</sub> CuAu to be the most stable phases at low
temperature. On the gold side the same study finds other structures below L1<sub>2</sub>, so
do not take the third picture as settled: a potential only ranks the structures that you
give it, and as well as it can. A structure can also leave its lattice when it relaxes;
compare its space group before and after.

[`phase_stability`](../../properties/phase-stability.md) tells from such energies which structures
are stable against all others, for any number of elements.

## Sites, vacancies and compositions

`species` says what the sites may hold. One list, as above, means every site. To change the
sites of one element only, name it in a dict; the other sites keep their elements. A list of
lists gives each atom of the parent its own choice. `"Va"` stands for a vacancy.

```python
rocksalt = build_crystal("rocksalt", 4.2, elements=["Mg", "O"])
doped = ordered_structures(rocksalt, {"Mg": ["Mg", "Ca", "Va"]}, cells=4)

half = ordered_structures(
    sites, ["Cu", "Au"], cells=8, concentrations={"Au": (0.5, 0.5)}
)
print(len(doped), len(half))
```

The fractions of `concentrations` refer to the sites that may hold more than one element, so
in `doped` they would not count the oxygen sites.

The parent may be any cell of the crystal. MDAPY reduces it to the primitive cell of the
crystal in which two sites differ only by what they may hold, and `cells` counts this cell.

## One cell only

With `supercell=` instead of `cells=`, you get all arrangements that repeat in one given
cell, which is what you want when every calculation has to use the same box. The rows of the
matrix are the new vectors in terms of the box of the parent, as in
[`replicate`](transform.md).

```python
# two cubes of four atoms each, side by side
fixed = ordered_structures(
    sites, ["Cu", "Au"], supercell=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]
)
print(len(fixed))
```

Two arrangements count as one if any symmetry operation of the parent turns one crystal into
the other, even an operation that does not keep the box. Arrangements with a smaller period,
such as the pure metals, are included.

## Magnetic orders

`magnetic_orders` puts moments up or down on the atoms of the elements that you name, with
the size in μ<sub>B</sub>. Reversing all moments gives the same order. The other atoms get a
moment of zero. For antiferromagnets, `zero_moment=True` keeps only the orders with as many
moments up as down of each magnetic element.

```python
from mdapy.build import magnetic_orders

oxide = build_crystal("rocksalt", 4.17, elements=["Ni", "O"])
orders = magnetic_orders(oxide, {"Ni": 1.7}, cells=2, zero_moment=True)
first, second = orders
```

```python
pictures = []
for order in orders:
    cell = orthogonal_cell(order, tolerance=1e-3)
    n = [round(8.34 / length) for length in np.linalg.norm(cell.box.matrix, axis=1)]
    pictures.append(
        render(
            replicate(cell, n),
            color="magmoms",
            colormap="coolwarm",
            value_range=(-1.7, 1.7),
            radius=0.8,
            width=500,
            height=500,
        )
    )
write_png("images/enumerate-magnetic.png", np.hstack(pictures))
```

![The two antiferromagnetic orders of NiO with two formula units](images/enumerate-magnetic.png)

*The two antiferromagnetic orders of rock-salt NiO with two Ni atoms in the primitive cell.
Moments up are red, moments down are blue and oxygen, without a moment, is grey. In the left one the
moments alternate between (111) planes, in the right one between (010) planes.*

The moments are in the column `magmoms`, one number per atom. The [DFT](../../dft/index.md)
calculator takes starting moments as its own argument, so pass the column to it:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

for order in orders:
    dft = DFT(900.0, kpoints=(4, 4, 4), magmoms=order["magmoms"])
    energy = dft.compute(order, ("energy",)).energy
```

Calculators of noncollinear moments, such as a magnetic [MIRAP](../../simulation/potentials/mirap.md)
model, need vectors instead:
`order.with_columns(magmoms=np.outer(order["magmoms"], [0, 0, 1]))`.

## Many structures

The number of structures grows very fast with the size of the cell. Up to 16 atoms, fcc has
163 373 binary structures; with 24 atoms alone it has 38 517 429. Look at `len()` or
`table()` first, and narrow the search with `concentrations` or fewer `cells`. Finding the
labelings takes little time, but making a `System` for each takes about 0.1 ms. An index or a
slice, such as `structures[10]`, makes only what you ask for. For arrays instead of
systems, `labels()` returns, for each superlattice, its sites, which species each site holds
in each structure, and the degeneracies.

## Parameters

`ordered_structures(parent, species, *, cells=None, concentrations=None, supercell=None)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `parent` | `System` | | the sites: a crystal, periodic in every direction, of at most 2000 atoms |
| `species` | list of str, dict, or list per atom | | the elements the sites may hold, `"Va"` for a vacancy; at most 36 in total |
| `cells` | int64 or (int64, int64) | `None` | the largest number of primitive parent cells, or the smallest and largest |
| `concentrations` | dict of str to (float64, float64) | `None` | smallest and largest fraction of an element among the sites with a choice |
| `supercell` | (3, 3) int64 | `None` | one cell instead of `cells` |

`magnetic_orders(system, moments, *, cells=None, supercell=None, zero_moment=False)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the crystal, with elements; its `magmoms` are ignored |
| `moments` | dict of str to float64 | | the magnetic elements and their moments (μ<sub>B</sub>), positive |
| `cells`, `supercell` | | `None` | as above; one of the two is needed |
| `zero_moment` | bool | `False` | only orders with no net moment of any magnetic element |

## Results

Both functions return an [`Enumeration`](../../reference/api/build.md). Iterating over it
returns the structures ordered by cell size, superlattice and arrangement, in the same order
in every run. Each structure has unrelaxed positions on the sites of the parent, without the
vacancies, in a box with short vectors. With `supercell=` the box is the one you asked for.

| Entry of `info` | Type | Meaning |
|---|---|---|
| `name` | str | cells, superlattice and arrangement, such as `n2-h1.0.1.0.1.2-01`; the same input gives the same names with the same MDAPY version |
| `cells` | int64 | primitive parent cells in the box |
| `supercell` | (3, 3) int64 | the box vectors in those of the primitive parent |
| `degeneracy` | int64 | the number of arrangements on the sites that the structure stands for |

The degeneracy is the weight of a structure in an average over all arrangements.

| Member | Meaning |
|---|---|
| `len(e)`, `e.count` | the number of structures; use `count` if it may exceed 2<sup>63</sup> |
| `e.table()` | polars table: `cells`, the atoms of each species and `count` |
| `e.species` | what a site can hold, such as `("Cu", "Au")` or `("Ni up", "Ni down", "O")` |
| `e.labels()` | arrays for each superlattice: sites, (M, N) int64 species of each site, (M,) int64 degeneracies |

## Errors

Both functions raise `InvalidParameter` when the parent is not periodic in every direction,
an element is unknown, no site has a choice, or when neither or both of `cells` and
`supercell` are given. A loop raises it too when a single superlattice holds more than ten
million structures.

!!! quote "Please cite"
    [Hart and Forcade (2008)](../../reference/references.md#hart2008).
