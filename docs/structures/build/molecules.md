# Packing molecules

`pack_molecules` places molecules at random positions and in random orientations, so that no
two of them overlap. With it you can build a box of water, a mixture of liquids, a solvent
around a solute, or water on a metal surface. It uses geometry only and no potential. The
molecules are rigid and there is no simulation inside.

```python
import mdapy as mp
from mdapy.build import Block, Sphere, add_vacuum, build_crystal, pack_molecules
from mdapy.io import write

# SPC/E water at 1 g/cm³ in a cube of 31 Å, with bonds, angles and charges
water = pack_molecules(mp.Box(31.0), "SPC/E", density=1.0, seed=1)
write("water.data", water)  # a LAMMPS data file with atom_style full

# four water molecules for each ethanol molecule
mixture = pack_molecules(
    mp.Box(31.0), ["water", "ethanol"], density=0.93, fractions=[0.8, 0.2], seed=1
)

# a film of water on copper: the copper atoms stay where they are
slab = add_vacuum(build_crystal("fcc", 3.615, elements="Cu", repeat=(9, 9, 3)), 25.0)
film = pack_molecules(slab, "water", density=1.0, region=Block(z=(0, 24)), seed=1)

# a droplet
ball = Sphere([22.0, 22.0, 22.0], 15.0)
droplet = pack_molecules(mp.Box(44.0), "water", density=1.0, region=ball, seed=1)
```

This draws the four structures:

```python
import numpy as np
from mdapy.visualization import render, write_png

pictures = [
    render(
        system,
        representation="space_filling",
        view=(-0.35, 1.0, -0.3),
        box_radius=0.1,
        width=450,
        height=400,
        legend=True,
    )
    for system in (water, mixture, film, droplet)
]
rows = [np.hstack(pictures[:2]), np.hstack(pictures[2:])]
write_png("images/molecules.png", np.vstack(rows))
```

![Water, a mixture, a film of water on copper and a droplet](images/molecules.png)

*Water (top left), water and ethanol (top right), a film of water on copper (bottom left) and
a droplet in a larger box (bottom right).*

The result is a starting point: the molecules do not overlap, but they do not yet form the
hydrogen bonds of a real liquid. Relax and equilibrate it with a potential of your choice, for
example a classical force field in LAMMPS. You can also use a pretrained
[MIRAP](../../simulation/potentials/mirap.md) model that was trained on the SPICE data set of
molecules. It needs neither charges nor bonds. Because its cutoff is finite, it has no
long-range Coulomb interactions:

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP
from mdapy.simulation import minimize

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-spice2.txt.xz
potential = MIRAP("mirap-m-spice2.txt.xz")  # H C N O F P S Cl Br I
relaxed = minimize(mixture, potential, max_force=0.05).system
```

## Molecules

Name a molecule of the following list, or pass a `System` that contains the atoms of one
molecule. `build_molecule(name)` returns the molecules of the list, and `MOLECULES` contains
their names.

| Name | Geometry from |
|---|---|
| `"water"` | experiment, [Hoy and Bunker (1979)](../../reference/references.md#hoy1979) |
| `"SPC/E"`, `"TIP3P"` | the water models of [Berendsen et al. (1987)](../../reference/references.md#berendsen1987) and [Jorgensen et al. (1983)](../../reference/references.md#jorgensen1983), with their charges |
| `"methanol"` | experiment, [Venkateswarlu and Gordy (1955)](../../reference/references.md#venkateswarlu1955) |
| `"ethanol"` | the anti conformer, [Coussan et al. (1998)](../../reference/references.md#coussan1998) |
| `"methane"` | experiment, [Hirota (1979)](../../reference/references.md#hirota1979) |
| `"ammonia"`, `"carbon dioxide"`, `"benzene"` | experiment, [Herzberg (1966)](../../reference/references.md#herzberg1966) |
| `"nitrogen"`, `"oxygen"` | experiment, [Huber and Herzberg (1979)](../../reference/references.md#huber1979) |

These molecules have bonds and angles but no dihedrals, and only the two water models have
charges. In a mixture, the atoms of the other molecules get the charge 0. Bonds and angles
have one type for each combination of elements, in the order in which they first occur in the
topology.

Your own molecule keeps its topology and its columns, such as charges, masses and types. It
must be in one piece. If it has `image` flags, `pack_molecules` puts it together first. An ion
is a system of one atom:

```python
sodium = mp.System([[0.0, 0.0, 0.0]], elements="Na").with_columns(charge=[1.0])
chloride = mp.System([[0.0, 0.0, 0.0]], elements="Cl").with_columns(charge=[-1.0])
brine = pack_molecules(
    mp.Box(31.0), ["SPC/E", sodium, chloride], [960, 18, 18], tolerance=2.2, seed=1
)
```

## Regions

`region` keeps the molecules in a part of the box. Every atom lies inside it, not only the
center of each molecule.

| Region | Meaning |
|---|---|
| `Sphere(center, radius)` | a sphere |
| `Cylinder(center, radius, axis="z")` | a cylinder along a box vector, through the whole box |
| `Block(x=None, y=None, z=None)` | the part of the box between a lowest and a highest coordinate. `Block(z=(14, 40))` is a slab, and `z=(14, None)` extends from 14 Å to the face of the box |

With `outside=True`, the region is the rest of the box instead, for example the water around
a bubble. A region may cross a periodic boundary, but it must not be larger than the periodic
box. The coordinates of a `Block` in a triclinic box are measured along the normals of the
faces.

Each call has one region. If different molecules belong in different places, use the result of
one call as the starting point of the next:

```python
box = mp.Box([30.0, 30.0, 50.0])
lower = pack_molecules(box, "water", density=1.0, region=Block(z=(0, 25)), seed=1)
layers = pack_molecules(
    lower, "benzene", density=0.87, region=Block(z=(25, 50)), seed=1
)
```

## Parameters

`pack_molecules(into, molecules, counts=None, *, density=None, fractions=None, region=None, tolerance=2.0, seed=None, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `into` | `System`, `Box` or array | | Å | the box to fill, periodic or not, or a system whose atoms stay where they are |
| `molecules` | str, `System` or a list of them | | | the kinds of molecules |
| `counts` | int32 or a list of them | | | the number of molecules of each kind. Give either `counts` or `density` |
| `density` | float64 | | g/cm³ | the mass of the packed molecules divided by the free volume |
| `fractions` | list of float64 | | | with `density`, the share of each kind in the number of molecules. They are normalized to add up to 1. You need them for more than one kind |
| `region` | `Sphere`, `Cylinder` or `Block` | the whole box | Å | where the atoms of the molecules lie |
| `tolerance` | float64 | 2.0 | Å | the smallest distance between atoms of different molecules, and between molecules and the atoms of `into` |
| `seed` | int64 or `numpy.random.Generator` | | | sets the random positions and orientations. The same seed gives the same structure for any number of threads |
| `progress`, `cancel` | callable, `CancelToken` | | | see [Parallelism](../parallelism.md#progress-and-cancellation). `progress` receives the number of molecules without an overlap |

The **free volume** is the part of the region that is at least `tolerance` away from every atom
of `into`. Without a region and without other atoms it is the volume of the box. Otherwise it
is measured with up to about a million random points, to about 0.1 % for the structures on this page.

## Results

`pack_molecules` returns a `System` in the box of `into`. The atoms of `into` come first,
unchanged, and then the molecules, one kind after the other.

- `molecule` numbers the molecules from 1, or from the largest number of `into`. Atoms of
  `into` without a number get 0.
- The atoms are wrapped into the box. `image` tells how to put together the molecules that the
  box cuts, for example with [`unwrap`](transform.md).
- The types of bonds, angles, dihedrals and impropers are numbered on from kind to kind. The
  O–H bonds of water and of ethanol therefore have different types, because a force field
  treats them differently.
- There is a `type` column only if `into` or one of your molecules has one. The types of the
  atoms are then also numbered on from kind to kind. Without it, a LAMMPS file has one atom
  type for each element.

The other columns are filled as in [`combine`](combine.md). Vectors in the columns of a
molecule, such as dipoles, are not turned with it.

## How it works

The molecules start at random points that are spread evenly over the free volume. Then a
penalty for the overlaps is minimized, in which each molecule moves and turns as a rigid body.
Molecules that stay stuck are moved to other places and the penalty is minimized again, a
limited number of times. This is the method of Packmol ([Martínez and Martínez
2003](../../reference/references.md#martinez2003), [Martínez et al.
2009](../../reference/references.md#martinez2009)).

With four threads on an Apple M5, 10 000 water molecules at 1.0 g/cm³ take about 0.1 s and
100 000 about 1 s. It takes longer near the largest density that fits, which is about 2.1 g/cm³
for water with the default tolerance.

## Errors

`pack_molecules` raises `InvalidParameter` when

- the molecules do not fit. The message says for how many of them room was found, so you know
  how far to reduce the number or the density. You can also choose a larger region or a smaller
  tolerance;
- the region lies outside the box, has no free volume, or is larger than the periodic box;
- the periodic box is thinner than `tolerance`;
- both or none of `counts` and `density` are given, several kinds have a density but no
  `fractions`, or a value has the wrong shape or sign;
- a density is given for atoms without elements and masses;
- the name of a molecule is unknown, or the box cuts a bond of your molecule.

## See also

- [Combining systems](combine.md) adds the atoms of one system to another as they are.
- [Topology](../topology.md) describes bonds, angles and dihedrals.
- [Polycrystals](polycrystals.md#molecules) can also consist of whole molecules.
