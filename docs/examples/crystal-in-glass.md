# A crystal hidden in a glass

Glasses of copper and zirconium are full of icosahedra, and so are the crystals that they
may turn into: the Laves phases, whose smaller atoms all sit in icosahedra
([Ryltsev et al. (2018)](../reference/references.md#ryltsev2018) saw them grow in models of
Cu-Zr-Al glasses held hot for long). A glass that has begun to crystallize so shows
more icosahedra, just as a better relaxed glass does, and the usual tests for crystals see
nothing. This page hides a small Laves crystal in a glass and finds it again with
[Voronoi cells](../analysis/voronoi.md), [clusters](../analysis/clusters.md) and the
[bond-orientational correlation](../analysis/bond-orientational-correlation.md).

## Two glasses

The Laves phase C15 of Cu<sub>2</sub>Zr, 4 × 4 × 4 cells. All of its atoms are scrambled,
melted at 2500 K and quenched in 10 ps for the first glass. For the second, a sphere of
radius 9 Å in the middle is kept still until the rest is a glass around it; then the energy of
both is minimized with every atom free. The potential,
[`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley),
is not fitted to this alloy and stands here for the use of the functions:

```python
import numpy as np
import mdapy as mp
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import Hold
from mdapy.transform import replicate

potential = EAM.zhou(["Cu", "Zr"])
fcc = np.array([[0, 0, 0], [0, 4, 4], [4, 0, 4], [4, 4, 0]])
basis = np.array([[0, 0, 0], [2, 2, 2], [5, 5, 5], [5, 7, 7], [7, 5, 7], [7, 7, 5]])
places = (fcc[:, None] + basis).reshape(-1, 3) % 8 / 8  # Zr, Zr, Cu, Cu, Cu, Cu
a = 6.96  # Å, of this potential
cell = mp.System(places * a, mp.Box(a), elements=(["Zr"] * 2 + ["Cu"] * 4) * 4)
laves = replicate(cell, (4, 4, 4))  # 1536 atoms

middle = laves.box.matrix.diagonal() / 2
nucleus = np.linalg.norm(laves["positions"] - middle, axis=1) < 9.0  # 235 atoms


def quench(held):
    """The crystal turned into a glass but for the atoms held."""
    rng = np.random.default_rng(0)
    move = rng.normal(0, 0.8, (len(laves), 3)) * ~held[:, None]
    system = laves.with_columns(positions=laves["positions"] + move)
    system = minimize(system, potential, max_force=1.0).system
    controls = [Hold(held)] if held.any() else None
    with MolecularDynamics(system, potential, timestep=0.004) as md:
        md.velocities(2500, seed=1)
        md.run(1000, ensemble="nvt", temperature=2500, controls=controls)
        md.run(2500, ensemble="nvt", temperature=(2500, 300), controls=controls)
        system = md.system
    return minimize(system, potential, cell="isotropic", max_steps=5000).system


glass = quench(np.zeros(len(laves), dtype=bool))
hiding = quench(nucleus)
```

## What the usual tests say

```python
from mdapy.analysis import SteinhardtParameters
from mdapy.identify import PolyhedralTemplateMatching

for system in (glass, hiding):
    print(PolyhedralTemplateMatching().compute(system).counts())
    solid = SteinhardtParameters((6,), voronoi=True, solid=True).compute(system).solid
    print(solid.sum())  # atoms with solid-like bonds: about none in both
```

Neither knows the structure: polyhedral template matching has no template of it, and in a
Laves phase the bonds of neighbors are turned against each other, so that none is solid-like.

## The neighborhood of a Laves phase

In a Laves phase the neighborhoods are known. Each smaller atom is the center of an
icosahedron, Voronoi index ⟨0, 0, 12, 0⟩, with 6 others and 6 larger atoms as neighbors; each
larger atom has 16 neighbors, index ⟨0, 0, 12, 4⟩, 12 smaller and 4 larger ones. An atom for
which all this holds has the right neighbors in the right places two shells deep, which
chance hardly gives:

```python
from mdapy.analysis import ClusterAnalysis, VoronoiAnalysis


def laves_atoms(system):
    """The icosahedra, and the atoms with the neighborhood of a Laves phase."""
    cells = VoronoiAnalysis(faces=True).compute(system)
    index, n = cells.index(6), len(system)
    small = (cells.coordination == 12) & (index == [0, 0, 12, 0]).all(axis=1)
    large = (cells.coordination == 16) & (index == [0, 0, 12, 4]).all(axis=1)
    owner = np.repeat(np.arange(n), np.diff(cells.offsets))
    near_small = np.bincount(owner, small[cells.j], minlength=n)
    near_large = np.bincount(owner, large[cells.j], minlength=n)
    found = small & (near_small == 6) & (near_large == 6)
    return small, found | (large & (near_small == 12) & (near_large == 4))


for system in (glass, hiding):
    icosahedra, found = laves_atoms(system)
    print(icosahedra.mean(), found.sum())  # about 0.06 and 0; about 0.18 and 70

crystals = ClusterAnalysis(cutoff=3.6).compute(hiding.filter(found))
crystals.sizes  # one crystal
nucleus[found].mean()  # all of it where it was hidden
```

The test finds the inside of the crystal: atoms at its surface have neighbors of the glass. With
their neighbors they are about 200 atoms, a better estimate of the 235 that were hidden. The box is periodic, so that
every face has an atom across it; with open sides leave out the faces with `cells.j` −1.

```python
from mdapy.visualization import render, write_png

look = dict(width=500, height=500, view=(-1, -0.6, -0.45), box=True)
front = hiding["positions"] @ [1, 0.6, 0.45] < middle @ [1, 0.6, 0.45]
write_png(
    "images/crystal-in-glass.png",
    np.hstack(
        [
            render(hiding, atoms=front, **look),
            render(hiding, atoms=found, **look),
        ]
    ),
)
```

![A glass cut open, and the crystal found in it](images/crystal-in-glass.png)

*Left: the glass that hides the crystal, cut through the middle, copper and zirconium in the
colors of the elements. Right: the atoms found.*

## How far the order reaches

```python
from mdapy.analysis import BondOrientationalCorrelation
from mdapy.visualization import plot

order = BondOrientationalCorrelation(cutoff=12.0, bins=48)
with plot.style():
    fig, ax = plot.figure("single")
    for system, name in ((glass, "glass"), (hiding, "with the crystal")):
        result = order.compute(system)
        ax.plot(result.r, result[6], label=name)
    for n in range(1, 6):  # the distances between equal places of the crystal
        ax.axvline(a * np.sqrt(n / 2), color="0.8", lw=0.8, zorder=0)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("$G_6(r)$")
    ax.set_ylim(-0.3, 0.5)
    ax.legend()
    plot.save(fig, "images/crystal-in-glass-order", formats=("png",))
```

![Correlation of the bond orientations of both glasses](images/crystal-in-glass-order.png)

*Correlation of the bond orientations of pairs at the distance r. The gray lines are the
distances between equal places of the Laves crystal, a√(n/2).*

In the glass the correlation fades within three shells. The hidden crystal, 15 % of the atoms,
adds peaks at the distances of its lattice, out to 11 Å. The peaks need no
knowledge of the phase, but they are an average over all atoms: a smaller crystal, or
one in a larger glass, disappears in them, while the neighborhoods still find it.

## In your own glass

- Look for crystals first when glasses of different history are compared: more icosahedra
  may mean a better relaxed glass or the start of a crystal, and `laves_atoms` tells which.
- Not one such atom does not prove that there is no crystal: another phase has other
  neighborhoods. B2, the crystal CuZr, is found by
  [polyhedral template matching](../analysis/ptm.md).
- The three Laves phases, C14, C15 and C36, have the same neighborhoods; this test does not
  tell them apart.
- How the icosahedra of a glass are connected: [connected clusters](../analysis/voronoi-connections.md).
  How firmly its atoms are held: [atomic vibrations](../analysis/atomic-vibrations.md).
