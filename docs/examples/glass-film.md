# A metallic glass film

A film of metallic glass forms when the vapour of an alloy settles on a cold surface. This
page grows a film of Zr<sub>47</sub>Cu<sub>46</sub>Al<sub>7</sub> on copper with
[`Deposit`](../simulation/deposition.md) and checks that it is a glass. It then compares
the film with the same alloy quenched from the melt.

## The potential

The potential of [Cheng et al. (2009)](../reference/references.md#cheng2009) is fitted to
this alloy. Download `ZrCuAl.lammps.eam` from [its authors'
page](https://sites.google.com/site/eampotentials/table/zrcual). You can use it for atoms
from a vapour, but not for energetic atoms, because two atoms closer than about 1.9 Å may
attract each other.

[`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) has
these elements too, but it is not fitted to their alloys. With it, the aluminium does not
stay in the film and floats on its surface.

## Growing the film

8000 atoms, evaporated at 1400 K, land one by one on a copper crystal. The lowest layer of
the crystal is held, and the two layers above it are kept at 300 K. At the end, the film
has 400 ps to cool through the copper:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deposit, Hold, Langevin

potential = EAM("ZrCuAl.lammps.eam", device="cuda")
copper = build_crystal("fcc", 3.639, elements="Cu", repeat=(16, 16, 3))  # 3072 atoms
matrix = copper.box.matrix.copy()
matrix[2, 2] = 80.0  # Å, atoms arrive at the upper face
copper = copper.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
z = copper["positions"][:, 2]


def layers(atoms):
    """The lowest layer held, a bath in the two above it."""
    more = (0, atoms - len(copper))
    bath = Langevin(np.pad((z > 1.0) & (z < 5.0), more), 300.0, seed=1)
    return [Hold(np.pad(z < 1.0, more)), bath]


rng = np.random.default_rng(1)
vapour = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # eV, evaporated at 1400 K
arrivals = Deposit(
    {"Zr": 0.47, "Cu": 0.46, "Al": 0.07}, every=165, energy=vapour, seed=1, name="film"
)

with MolecularDynamics(copper, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2000, controls=layers(len(copper)))
    md.run(8000 * 165, thermo=5000, controls=[*layers(len(copper)), arrivals])
    md.run(200_000, thermo=5000, controls=layers(len(md.system)))  # 400 ps to cool
    film = md.system
mdapy.io.write("film.xyz", film)
```

This takes 11 minutes on an NVIDIA V100. To run it on the CPU, leave out `device="cuda"`.
The film grows by 1.6 m/s, far faster than in any experiment. If you make `every` much
smaller, the run stops with `CalculationFailed`, because slow atoms are still close to the
plane and there is no place for the next one.

## The same alloy quenched

This takes 19 minutes on the same GPU:

<!-- skip-test -->
```python
from mdapy.build import random_alloy

crystal = build_crystal("fcc", 4.15, elements="Cu", repeat=(13, 13, 13))
alloy = random_alloy(crystal, {"Zr": 0.47, "Cu": 0.46, "Al": 0.07}, seed=1)
npt = dict(ensemble="npt", pressure=0.0, thermo=5000)
with MolecularDynamics(alloy, potential, timestep=0.002) as md:
    md.velocities(2000, seed=1)
    md.run(50_000, temperature=2000, **npt)
    md.run(850_000, temperature=(2000, 300), **npt)  # 1 K/ps
    md.run(50_000, temperature=300, **npt)
    mdapy.io.write("quenched.xyz", md.system)
```

## Is it a glass?

Examine the part of the film between the zone mixed with copper and the surface. In a
glass, [polyhedral template matching](../analysis/ptm.md) finds no crystal. [Voronoi
cells](../analysis/voronoi.md) show which copper atoms are the center of an icosahedron,
with the index ⟨0, 0, 12, 0⟩:

<!-- skip-test -->
```python
from mdapy.analysis import VoronoiAnalysis
from mdapy.identify import PolyhedralTemplateMatching

film, quenched = mdapy.io.read("film.xyz"), mdapy.io.read("quenched.xyz")
height = film["positions"][:, 2]
inside = (height > 22.0) & (height < 42.0)
for system, part in ((film, inside), (quenched, np.ones(len(quenched), dtype=bool))):
    structure = PolyhedralTemplateMatching().compute(system).structure[part]
    cells = VoronoiAnalysis(faces=True).compute(system)
    icosahedra = (cells.index(6) == [0, 0, 12, 0]).all(axis=1)[part]
    elements = np.asarray(system["element"])[part]
    print((structure > 0).mean())  # atoms in a crystal
    print(icosahedra[elements == "Cu"].mean())
    print(cells.volume[part].mean())  # Å³
    print((elements == "Al").mean())
```

| | Film | Quenched |
|---|---|---|
| Atoms in a crystal | 0 % | 0.01 % |
| Copper atoms in icosahedra | 7.4 % | 7.3 % |
| Volume of an atom | 17.53 Å³ | 17.49 Å³ |
| Aluminium | 7.0 % | 7.0 % |

The film is a glass, and by these numbers it is the same as the quenched one.

<!-- skip-test -->
```python
from mdapy.visualization import element_colors, plot, render

picture = render(film, view=(1.0, 2.0, -0.4), width=700, height=700, box=False)
names = ("Zr", "Cu", "Al")
elements = np.asarray(film["element"])
edges = np.arange(0.0, 52.0, 3.0)
counts = np.array([np.histogram(height[elements == e], edges)[0] for e in names])
with plot.style():
    fig, (left, right) = plot.figure("double", 75, ncols=2)
    left.imshow(picture)
    left.axis("off")
    for name, color, part in zip(names, element_colors(names), counts / counts.sum(0)):
        right.plot(part, edges[:-1] + 1.5, color=color, label=name)
    right.set_xlabel("Fraction of the atoms")
    right.set_ylabel("z (Å)")
    right.legend(loc="center right")
    plot.save(fig, "images/glass-film", formats=("png",))
```

![The film on its copper crystal, and its composition along the height](images/glass-film.png)

*Left: the film on the copper crystal, with zirconium in teal, copper in orange and
aluminium in light blue-gray. Right: the fraction of each element in slabs of 3 Å.*

Copper and film mix over a few layers. Above them, the film has the composition of the
vapour.

## In your own film

- Before you use a potential for an alloy, compare the formation energies of some of its
  compounds with published ones.
- Compare films and quenched glasses at the same temperature. While a film grows, it is
  hotter than the bath.
- If you find a few more icosahedra, they may belong to a crystal. See [A crystal hidden
  in a glass](crystal-in-glass.md).

Next: [A crystal hidden in a glass](crystal-in-glass.md).
