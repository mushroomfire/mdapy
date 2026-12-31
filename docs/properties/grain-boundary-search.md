# Grain boundary structure search

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md)</p>

[`grain_boundary_energy`](grain-boundary-energy.md) relaxes many starts at 0 K, so each start
falls into the nearest minimum. Some boundaries have a lower structure that it cannot reach,
because the atoms must first rearrange, or because the structure repeats only after several
periods of the boundary and contains a part of a lattice plane more or fewer atoms.
`grain_boundary_search` also looks there. It draws random starts in cells of several sizes and
with different numbers of atoms at the boundary, anneals each one with molecular dynamics,
and relaxes it again.

The example searches the boundary Σ5 (210) of copper in cells of five by two periods, with
four fifths of a lattice plane more atoms. It takes about 20 seconds:

```python
from mdapy.build import GrainBoundary, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import grain_boundary_energy, grain_boundary_search
from mdapy.simulation import minimize

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu")
crystal = minimize(crystal, copper, cell="isotropic", max_stress=1e-4).system
boundary = GrainBoundary((0, 0, 1), 5, (2, 1, 0))

result = grain_boundary_search(
    crystal,
    boundary,
    copper,
    temperature=(500, 1000),  # K, each start draws one in between
    starts=6,
    repeats=[(5, 2)],
    excess_atoms=0.8,
    steps=5000,
    thickness=20,
    region=8,
    seed=4,
)
result.lowest.energy  # J/m², about 0.826
result.lowest.excess_atoms  # 0.8 of a lattice plane
result.relaxed_energies.min()  # J/m², about 0.86 before the annealing

simple = grain_boundary_energy(crystal, boundary, copper, thickness=20)
simple.energy  # J/m², about 0.850: the kites, with no additional atoms
```

This draws both structures side by side, with the atoms colored by their [centro-symmetry
parameter](../analysis/csp.md):

```python
import numpy as np

from mdapy.identify import CentroSymmetryParameter
from mdapy.transform import replicate
from mdapy.visualization import render, write_png


def picture(system, repeat):
    wide = replicate(system, repeat)
    csp = CentroSymmetryParameter().compute(wide).csp
    near = np.abs(wide["positions"][:, 2] - wide.box.matrix[2, 2] / 2) < 12
    return render(wide, atoms=near, color=csp, colormap="plasma", value_range=(0, 12),
                  view="right", box=False, width=640, height=480)  # fmt: skip


write_png(
    "images/grain-boundary-search.png",
    np.hstack(
        [picture(simple.system, (4, 8, 1)), picture(result.lowest.system, (1, 4, 1))]
    ),
)
```

![Two structures of one grain boundary](images/grain-boundary-search.png)

*Two structures of the boundary Σ5 (210) of copper, seen along [001]. Left: the kites that
`grain_boundary_energy` finds. Right: the structure of lower energy from the search, with
four fifths of a lattice plane more atoms.*

Without `excess_atoms`, each start draws its own number of atoms. `structures` contains every
different structure that was found. This prints the lowest one for each number of atoms:

```python
lowest = {}
for one in result.structures:  # from the lowest energy up
    lowest.setdefault(round(one.excess_atoms, 3), one)
for atoms, one in sorted(lowest.items()):
    print(atoms, one.repeat, round(one.energy, 3), round(one.excess_volume, 2))
```

## Parameters

`grain_boundary_search(crystal, boundary, calculator, *, temperature, starts=100, repeats=None, excess_atoms=None, steps=10000, timestep=0.002, seed=1, region=10.0, thickness=30.0, max_force=1e-3, max_steps=10000, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the cubic or hexagonal cell, as for [`grain_boundary_energy`](grain-boundary-energy.md#parameters), at the [lattice constant of the calculator](grain-boundary-energy.md#the-crystal-first) |
| `boundary` | `GrainBoundary` or `TwinBoundary` | | | the [boundary](../structures/build/grain-boundaries.md) |
| `calculator` | `Calculator` | | | any [calculator](../simulation/potentials/calculators.md) that gives energies, forces and the virial |
| `temperature` | float64 or 2 float64 | | K | the temperature of the annealing, or a range from which each start draws one |
| `starts` | int32 | `100` | | the number of starts. With the same seed, a longer search begins with the starts of a shorter one |
| `repeats` | sequence of 2 int32 | all from `(1, 1)` to `(3, 3)` | | the cells to search, as numbers of periods of the boundary along both directions. Each start draws one |
| `excess_atoms` | float64 or 2 float64 | `None` | | the number of atoms at the boundary beyond whole lattice planes, as a fraction of a plane from 0 to 1, or a range from which each start draws it. `None` allows every number. Only for crystals of one kind of atoms |
| `steps` | int32 | `10000` | | the steps of molecular dynamics for each start |
| `timestep` | float64 | `0.002` | ps | the time step |
| `seed` | int32 | `1` | | the seed of all random numbers, positive |
| `region` | float64 | `10.0` | Å | the atoms within this distance of the boundary move in the annealing. At most half of `thickness` |
| `thickness` | float64 | `30.0` | Å | the thickness of each grain in the search |
| `max_force` | float64 | `1e-3` | eV/Å | the largest force left after the relaxations |
| `max_steps` | int32 | `10000` | | the largest number of steps of each relaxation |
| `progress` | callable | `None` | | called as `progress(done, total)` with the starts done |
| `cancel` | `CancelToken` | `None` | | [stops the search](../structures/parallelism.md), which raises `Cancelled` |

### What happens to each start

1. **Draw.** MDAPY draws a cell from `repeats`, a shift of the second grain along the boundary
   and, if the crystal can be cut between different planes, the cut. Atoms closer than half the
   nearest distance of the crystal are merged. Then a random number of atoms next to the
   boundary, from none to one less than a whole lattice plane, is removed. `excess_atoms`
   restricts how many atoms remain.
2. **Relax.** The start is relaxed as in `grain_boundary_energy`. Its energy is in
   `relaxed_energies`.
3. **Anneal.** Molecular dynamics runs with a [Langevin](../simulation/controls.md) heat bath on
   the atoms within `region` of the boundary. The first 70 % of the steps are at the drawn
   temperature, and during the rest the atoms cool to a tenth of it. The atoms beyond `region`
   stay perfect crystal: the first grain is held, and the second moves as one rigid body, so it
   can slide along the boundary and settle at the right distance, but it cannot turn.
4. **Relax again.** Now all atoms are free. The energy is in `annealed_energies`.

Both relaxed structures count as results, so an annealing that ends in a worse structure loses
nothing. The structure of lowest energy is finally relaxed with grains twice as thick.

### How to choose the options { #choosing }

- **Temperature.** At low temperature the atoms do not rearrange, and near the melting point the
  boundary is disordered and does not order again in the cooling. The best temperature is not
  known beforehand and differs between boundaries, so give a range, such as 0.3 to 0.8 of the
  melting temperature. Then look at `annealed_energies` against `temperatures`.
- **Cells.** A structure with a fraction of a plane needs a cell in which this fraction is a whole
  number of atoms. The periods are the first two vectors of the [box as
  built](../structures/build/grain-boundaries.md), which can be shorter than those in a paper. For
  Σ5 (210) of an fcc crystal, the second is half the period normal to the tilt axis, so a published
  7×2 cell is `(7, 4)` here. The cells are as close to rectangles as possible. Larger cells contain more structures, but in them each start finds the lowest
  one less often and takes longer. Begin with the default and then add larger cells.
- **Number of atoms.** A large cell allows many numbers of atoms, and most starts then go to numbers
  without a good structure. Plot the lowest energy against `excess_atoms`, and repeat the search
  with `excess_atoms` near a minimum of this curve and more steps.
- **Steps and starts.** Larger cells need longer annealing. The search has converged when more
  starts, or another `seed`, no longer find a lower energy, and when several starts have found the
  lowest one.
- **Several processes.** The starts are independent of each other. To use many cores, run the
  search in several processes with different seeds and one [thread](../structures/parallelism.md)
  each, and take the lowest result.

## Results

The function returns a `GrainBoundarySearchResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `lowest` | `GrainBoundaryStructure` | | the structure of lowest energy, with grains of twice `thickness` |
| `structures` | tuple of `GrainBoundaryStructure` | | all different structures, sorted by energy, with grains of `thickness` |
| `converged` | bool | | whether the energy of `lowest` changes by less than 5 mJ/m², or less than 1 %, when the grains become twice as thick |
| `thickness_change` | float64 | J/m² | this change: the energy with the thicker grains minus that with `thickness` |
| `repeats` | (S, 2) int64 | | the cell of each start, in periods of the boundary |
| `excess_atoms` | (S,) float64 | | the atoms of each start beyond whole planes, as a fraction of a plane |
| `temperatures` | (S,) float64 | K | the temperature at which each start was annealed |
| `relaxed_energies` | (S,) float64 | J/m² | the energy of each start relaxed before the annealing; NaN if it failed |
| `annealed_energies` | (S,) float64 | J/m² | its energy relaxed after the annealing; NaN if it failed |

A `GrainBoundaryStructure` is one relaxed structure:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `energy` | float64 | J/m² | the energy per area |
| `excess_volume` | float64 | Å | the volume that the boundary adds, per area |
| `excess_atoms` | float64 | | the atoms at the boundary beyond whole lattice planes, from 0 to 1 |
| `repeat` | 2 int32 | | the periods of the boundary in the cell |
| `annealed` | bool | | `True` if the structure comes from the annealing, `False` if its start relaxed to it directly |
| `temperature` | float64 | K | the temperature drawn for its start |
| `system` | `System` | | the atoms with the `grain` column. The box contains two equivalent boundaries |

Two structures are the same when they have the same number of atoms beyond whole planes and their
energies and excess volumes agree within 0.2 mJ/m² and 0.002 Å. MDAPY keeps the one in the
smaller cell.

## Limits

- **The search is random.** The lowest energy it finds is an upper bound of the true one.
- **The energies are at 0 K.** At a finite temperature another structure can have the lower free
  energy.
- **The box has two boundaries.** Only one is annealed, and the other is built from it by
  inversion, so the crystal needs an inversion center. `converged` tells you whether the
  boundaries influence each other.
- **Compounds** keep their composition. MDAPY removes no atoms from them and searches only the
  shift, the cut and the arrangement of the atoms.
- **LAMMPS calculators** work, but LAMMPS computes only the forces here. MDAPY moves the atoms, see
  [In LAMMPS](../simulation/in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

## Checks

We compared copper, with the potential of [Mishin et al.
2001](../reference/references.md#mishin2001), with the structures of [Frolov et al.
2013](../reference/references.md#frolov2013). $[n]$ is the number of atoms beyond whole planes:

| Boundary | Structure | `repeats` | $[n]$ | Energy (J/m²) | Published | Excess volume (Å) | Published |
|---|---|---|---|---|---|---|---|
| Σ5 (310) | kites | `(1, 1)` | 0 | 0.9048 | 0.9047 | 0.317 | 0.316 |
| Σ5 (310) | split kites | `(5, 2)`, `(10, 2)` | 2/5 | 0.9108 | 0.911 | 0.234 | 0.233 |
| Σ5 (210) | kites | `(2, 1)` | 0 | 0.9511 | 0.951 | 0.323 | 0.322 |
| Σ5 (210) | split kites | `(15, 2)` | 7/15 | 0.9359 | 0.936 | 0.172 | 0.172 |
| Σ5 (210) | filled kites | `(7, 4)` | 6/7 | 0.9528 | 0.953 | 0.302 | 0.301 |

The filled kites and the split kites of (310) need no long search. With 20 000 steps, 78 of 96
starts led to the filled kites, and only 2 did without the annealing. With 10 000 steps in the cell
`(5, 2)`, 3 of 16 starts led to the split kites of (310), and none did without the annealing.

The split kites of (210) are harder to find: with 100 000 steps between 580 and 900 K, 16 of 120
starts led to them, and none did without the annealing. Smaller cells contain similar structures,
which are also lower than the kites and are found with 20 000 steps: 0.942 J/m²
in `(2, 2)` with $[n]$ = 1/2, and 0.941 J/m² in `(7, 2)` with $[n]$ = 3/7.

The energies of the structures are those of `grain_boundary_energy` where both find the same one, for
copper and for a twin of magnesium.

For the {31-40} tilt boundary of titanium with the potential of Hennig et al. (2008), [Chen et al.
2024](../reference/references.md#chen2024) give 0.351 J/m² for the ground state, and we find 0.350
J/m². With half a lattice plane more, their best structure has 0.509 J/m². In cells of two to four
periods, 48 starts of 6000 steps gave 0.518 J/m², so this structure was not found.

## Errors

`InvalidParameter` is raised when

- the crystal is not the cell that the boundary needs, or has no inversion center;
- no cut keeps the composition of a compound, or `excess_atoms` is given for one;
- `excess_atoms` is not from 0 to 1, or no number of atoms in one of the cells lies in its range;
- `starts`, `steps` or `seed` is not a positive integer, `repeats` is empty, or `timestep`,
  `region`, `thickness`, `max_force` or a temperature is not positive;
- `region` is more than half the thickness of the grains.

`CalculationFailed` is raised when no start relaxes, and `Cancelled` when you cancel the search. A
start whose molecular dynamics or relaxation fails does not stop the search: its energy is NaN.

## Definition

The energy and the excess volume are those of [`grain_boundary_energy`](grain-boundary-energy.md#definition).
The number of atoms at the boundary is counted as in [Frolov et al.
2013](../reference/references.md#frolov2013) and [Chen et al.
2024](../reference/references.md#chen2024). Removing a whole lattice plane from a grain leaves the
same boundary, so only the remainder counts:

$$
[n] = \frac{N \bmod N_\text{plane}}{N_\text{plane}},
$$

where $N$ is the number of atoms of the two grains with one boundary and $N_\text{plane}$ the
number of atoms in one lattice plane of the cell. For the kites of Σ5, $[n] = 0$.

If a lattice plane consists of several planes of atoms, as in many hexagonal twins, the zero of
$[n]$ is a convention. MDAPY counts from two grains that both end at the widest gap between these
planes. Chen et al. count from grains that end at different gaps, so for the {31-40} tilt boundary
of titanium their $[n] = 0.5$ is 0 here.

!!! quote "Please cite"
    [Frolov et al. (2013)](../reference/references.md#frolov2013), who showed that the number of
    atoms at a boundary must vary, and
    [Chen et al. (2024)](../reference/references.md#chen2024) for the search with random starts and
    molecular dynamics. [Zhu et al. (2018)](../reference/references.md#zhu2018) search with an
    evolutionary algorithm instead.

## See also

- [Grain boundary energy](grain-boundary-energy.md) is the faster search at 0 K. Start with it.
- [Grain boundaries](../structures/build/grain-boundaries.md) describes how to build them.
