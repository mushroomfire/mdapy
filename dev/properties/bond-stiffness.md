# Bond stiffness

`bond_stiffness` describes the vibrations of an alloy by springs along and across its bonds.
The stiffness of a spring depends only on the two elements and the length of the bond. It is
fitted to the forces in a few small crystals. The springs then give the force constants of
any other arrangement of the same elements, and with them its [phonons](phonons.md) and
vibrational free energy ([van de Walle and Ceder
(2002)](../reference/references.md#vandewalle2002)). This is useful for large disordered
cells, such as special quasirandom structures, whose own phonons would take many force
calculations.

The example fits copper and nickel. The data come from the two pure metals, two ordered
compounds and a small random alloy. Each is computed at three sizes, so that its bonds have
several lengths:

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.properties.phonons import bond_stiffness, displaced_supercells, phonons
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu", "Ni"])


def relaxed(system, cell="full"):
    return minimize(
        system, potential, cell=cell, max_force=1e-8, max_stress=1e-7
    ).system


def with_forces(frames):
    return [
        f.with_columns(forces=potential.compute(f, ("forces",)).forces) for f in frames
    ]


alloy = random_alloy(
    build_crystal("fcc", 3.57, elements="Cu", repeat=2), {"Cu": 0.5, "Ni": 0.5}, seed=5
)
crystals = [
    (relaxed(build_crystal("fcc", 3.615, elements="Cu")), 3),
    (relaxed(build_crystal("fcc", 3.52, elements="Ni")), 3),
    (relaxed(build_crystal("l1_2", 3.59, elements=("Cu", "Ni"))), 3),
    (relaxed(build_crystal("l1_2", 3.55, elements=("Ni", "Cu"))), 3),
    (relaxed(alloy), 2),
]
data = []
for cell, supercell in crystals:
    for scale in (0.98, 1.0, 1.02):
        sized = cell.with_box(cell.box.matrix * scale).with_columns(
            positions=cell["positions"] * scale
        )
        sized = relaxed(sized, cell=None)  # the atoms at rest at this size
        moved = displaced_supercells(
            sized, supercell=supercell, method="random", seed=1
        )
        data.append((sized, with_forces(moved)))

springs = bond_stiffness(data, cutoff=(3.0, 4.0))  # nearest and second neighbors
springs.error  # 0.027: the forces the springs leave out
springs.stiffness("Cu", "Ni", 2.53)  # along and across, eV/Å²
```

Test the springs on an arrangement that was not in the fit. Here this is a random alloy of
108 atoms, whose vibrational entropy from the springs is compared with that of the full
calculation:

```python
from mdapy import units

sqs = relaxed(
    random_alloy(
        build_crystal("fcc", 3.57, elements="Cu", repeat=3),
        {"Cu": 0.5, "Ni": 0.5},
        seed=2,
    )
)
model = springs.force_constants(sqs).phonons().thermal([300.0], mesh=4)
full = phonons(sqs, potential, supercell=1, symmetry=False).thermal([300.0], mesh=4)
model.entropy / units.BOLTZMANN, full.entropy / units.BOLTZMANN  # 3.496, 3.479 per atom
```

Plot the stiffness of the nearest neighbors over the bond lengths of the fit:

```python
import numpy as np
from mdapy.visualization import plot

with plot.style():
    fig, (along, across) = plot.figure("single", ncols=2, sharex=True)
    for k, (first, second, shell) in enumerate(springs.pairs):
        if shell:
            continue
        lengths = np.linspace(*springs.lengths[k], 50)
        k_l, k_t = springs.stiffness(first, second, lengths)
        along.plot(lengths, k_l, label=f"{first}–{second}")
        across.plot(lengths, k_t)
    along.set(xlabel="Bond length (Å)", ylabel="Along the bond (eV/Å²)")
    across.set(xlabel="Bond length (Å)", ylabel="Across the bond (eV/Å²)")
    along.legend(frameon=False)
    plot.save(fig, "images/bond-stiffness", formats=("png",))
```

![Stiffness along and across the Cu–Cu, Cu–Ni and Ni–Ni bonds against the bond length](images/bond-stiffness.png)

*Springs between nearest neighbors in copper and nickel with `EAM.zhou`. Left: stiffness
along the bond. It falls as the bond gets longer, and at the same length it is larger
between copper atoms than between nickel atoms. Right: stiffness across the bond, which is
small and negative.*

## Parameters

`bond_stiffness(data, *, cutoff, degree=1)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `data` | sequence of (`System`, sequence of `System`) | | | for each crystal a pair: its cell, and supercells of it in which atoms are displaced. The cell has an `element` column and its atoms are at rest. The supercells have a `forces` column in eV/Å. [`displaced_supercells`](force-constants.md) makes them |
| `cutoff` | float64 or array_like of float64 | | Å | the longest bond, or increasing outer radii of several shells of neighbors, each with springs of its own. The last must be at least 1e-3 Å below half the shortest vector of every supercell |
| `degree` | int32 | 1 | | the degree of the polynomials in the length |

**The crystals.** A cell is periodic in every direction, or a sheet. All frames of all
crystals enter one fit. Each crystal can have a supercell of its own, and its frames are
matched to that supercell by the positions of the atoms, as in
[`force_constants`](force-constants.md).

**The shells.** A bond belongs to the first shell whose radius is not smaller than its
length. Each pair of elements in each shell has its own polynomials. With `cutoff=3.0` only
the nearest neighbors in copper and nickel have springs.

**The degree.** A polynomial of degree d needs bonds of at least d + 1 different lengths.
You get them from cells of different sizes, as in the example. In a simple crystal of a
single size, all bonds of a shell have the same length, so use `degree=0` there.

## Results

`bond_stiffness` returns a `BondStiffness`. Its arrays are read-only.

| Attribute or method | Type | Meaning |
|---|---|---|
| `pairs` | tuple of (str, str, int64) | the two elements in alphabetical order and the number of the shell, from 0, for each set of bonds |
| `shells` | (M,) float64 | the outer radius of each shell in Å |
| `degree` | int64 | the degree of the polynomials |
| `longitudinal` | (P, degree + 1) float64 | the coefficients of the stiffness along the bonds of each pair, for a length in Å and a stiffness in eV/Å². The constant comes first |
| `transverse` | (P, degree + 1) float64 | the same for the stiffness across the bonds |
| `lengths` | (P, 2) float64 | the shortest and the longest bond of each pair in the fit, in Å |
| `error` | float64 | the relative error of the forces: the norm of what the springs leave out, divided by the norm of the forces |
| `stiffness(first, second, length)` | tuple of float64 arrays | the stiffness along and across bonds of the given lengths in eV/Å², for two elements in any order |
| `force_constants(cell, supercell=1)` | `ForceConstants` | the [force constants](force-constants.md) of a crystal with these springs. Half the shortest vector of the supercell must be longer than the last shell. The force constants are zero beyond that shell, which is their `cutoff` |

**How good are the springs?** The springs leave out all forces that do not act between pairs
of atoms, such as the many-body part of an EAM potential, as well as anharmonic forces and
bonds longer than the last shell. They also cannot distinguish bonds of the same length in
different surroundings. Therefore compare the entropy or the free energy of at least one
structure with a full calculation, as above. Outside the range `lengths` the polynomials are
extrapolated.

## Errors

`bond_stiffness` raises `InvalidParameter` when

- there are no crystals, or a crystal has no frames;
- a cell has no atoms or no `element` column;
- a frame has no forces, its box is not that of a supercell of its cell, or its atoms do not
  match the atoms of the supercell one to one;
- `cutoff` is not positive and increasing, or it is too long for a supercell;
- no bond is shorter than the cutoff;
- `degree` is not an integer from 0;
- the bonds of a pair in a shell have fewer different lengths than the degree needs;
- the frames do not determine every coefficient.

`stiffness` raises it for a length that is not positive or lies beyond the last shell, and
for two elements without bonds in the shell of that length. `force_constants` raises it for
a cell without an `element` column, for a bond whose elements and shell were not in the fit,
and for a supercell that is invalid or too small for the shells.

## Definition

A bond from atom $i$ to atom $j$ with the length $r$ and the direction $\mathbf e$ is a
spring with the stiffness $k_\parallel(r)$ along the bond and $k_\perp(r)$ across it. The
force constants are

$$
\Phi_{ij} = -\left[k_\parallel(r)\, \mathbf e \mathbf e^{\mathsf T}
+ k_\perp(r) \left(\mathbf 1 - \mathbf e \mathbf e^{\mathsf T}\right)\right],
\qquad
\Phi_{ii} = -\sum_{j \ne i} \Phi_{ij},
$$

where $\Phi_{ij}$ is the $3 \times 3$ block of force constants between atoms $i$ and $j$,
and $\Phi_{ii}$ is that of atom $i$ with itself. $\mathbf 1$ is the $3 \times 3$ identity,
and $\mathbf e \mathbf e^{\mathsf T}$ projects onto the bond.

Each stiffness is a polynomial $k(r) = \sum_{q=0}^{d} c_q r^q$ of degree $d$ in the length.
Its coefficients $c_q$ minimize the sum of $|\mathbf F - \mathbf F_\text{springs}|^2$ over
all frames ([Wu et al. (2003)](../reference/references.md#wu2003)). Here $\mathbf F$ are the
forces of the frames, and $\mathbf F_\text{springs} = -\Phi \mathbf u$ are those of the
springs at the displacements $\mathbf u$ of the atoms.

For a pair potential $\varphi(r)$ the springs are exact, with $k_\parallel = \varphi''(r)$
and $k_\perp = \varphi'(r)/r$. A bond under tension therefore resists being turned.

!!! quote "Please cite"

    [van de Walle and Ceder (2002)](../reference/references.md#vandewalle2002) and [Wu et
    al. (2003)](../reference/references.md#wu2003), when you use the springs.
