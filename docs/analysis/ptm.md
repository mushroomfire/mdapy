# Polyhedral template matching

Polyhedral template matching (PTM) recognizes the crystal structure around each atom by
comparing the atom's nearest neighbors with ideal templates. Use it when you need more
than the structure: it also computes the orientation of the crystal at each atom, its
elastic deformation and the chemical ordering of its elements. In MDAPY it is the class
`PolyhedralTemplateMatching`:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.identify import PolyhedralTemplateMatching

# Cu3Au: an fcc lattice ordered in the L1_2 structure, the atoms slightly displaced at random
alloy = build_crystal("l1_2", 3.75, elements=("Cu", "Au"), repeat=(4, 4, 4))
rng = np.random.default_rng(1)
alloy = alloy.with_columns(
    positions=alloy["positions"] + rng.normal(scale=0.05, size=(256, 3))
)

ptm = PolyhedralTemplateMatching(deformation_gradient=True, ordering=True)
result = ptm.compute(alloy)
result.counts()["fcc"]  # 256
result.interatomic_distance.mean()  # about 2.65 Å, 3.75 / sqrt(2)
result.orientation[0]  # near (0, 0, 0, 1): the cubic axes along x, y and z
result.ordering_names[result.ordering[0]]  # "L12_B": an Au site, at a corner
alloy = alloy.with_columns(result)  # structure, rmsd, orientation and more
```

## The structures

PTM recognizes eight structures. An atom that fits none of them is `other`. You choose the
structures to look for with `structures`; by default they are fcc, hcp and bcc, as in
OVITO. Each structure has a template of a fixed number of nearest neighbors:

| Structure | Neighbors matched | For example |
|---|---|---|
| `fcc` | 12 | Cu, Al, Ni, and the A1, L1<sub>0</sub> and L1<sub>2</sub> alloys |
| `hcp` | 12 | Mg, Ti, Zn, and the stacking faults and twins of fcc |
| `bcc` | 14, 8 first and 6 second | Fe, W, Mo, and B2 alloys |
| `ico` | 12 | the centers of icosahedra, in metallic glasses and clusters |
| `sc` | 6 | α-Po, and rocksalt, whose two elements PTM does not tell apart |
| `cubic_diamond` | 4 first and 12 second | Si, Ge, diamond, and zincblende |
| `hexagonal_diamond` | 4 first and 12 second | lonsdaleite, and wurtzite |
| `graphene` | 3 first and 6 second | graphene, and hexagonal boron nitride |

Look only for the structures that your system can have. Each additional structure is one
more template that an atom of another structure or of a defect may match by accident. The
atoms of liquids, surfaces and grain boundaries are mostly `other`.

This example analyzes seven crystals and a Mackay icosahedron of 309 atoms, and looks for
all eight structures in each:

```python
import itertools
import mdapy as mp
from mdapy.visualization import render, write_png


def mackay(shells, d):
    """A Mackay icosahedron: on each shell, triangular lattices on 20 faces."""
    g = (1 + 5**0.5) / 2
    corners = [(0, s, t * g) for s, t in itertools.product((-1, 1), repeat=2)]
    corners = np.array([np.roll(c, k) for c in corners for k in range(3)]) * d / 2
    faces = [
        f
        for f in itertools.combinations(range(12), 3)
        if all(
            np.isclose(np.linalg.norm(corners[i] - corners[j]), d)
            for i, j in itertools.combinations(f, 2)
        )
    ]
    points = [np.zeros(3)]
    for n in range(1, shells + 1):
        for a, b, c in faces:
            for i in range(n + 1):
                for j in range(n + 1 - i):
                    points.append(
                        i * corners[a] + j * corners[b] + (n - i - j) * corners[c]
                    )
    points = np.unique(np.round(points, 6), axis=0)
    return mp.System(points + 30.0, mp.Box(60.0, pbc=False), elements="Cu")


everything = PolyhedralTemplateMatching(PolyhedralTemplateMatching.NAMES[1:])
crystals = [
    build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)),
    build_crystal("hcp", 3.21, c=5.21, elements="Mg", repeat=(4, 4, 3)),
    build_crystal("bcc", 2.865, elements="Fe", repeat=(4, 4, 4)),
    build_crystal("sc", 3.35, elements="Po", repeat=(4, 4, 4)),
    build_crystal("diamond", 5.431, elements="Si", repeat=(2, 2, 2)),
    build_crystal("lonsdaleite", 2.52, c=4.12, elements="C", repeat=(4, 4, 3)),
    build_crystal("graphene", 2.46, c=10.0, elements="C", repeat=(5, 5, 1)),
]
pictures = []
for crystal in crystals:
    found = everything.compute(crystal)
    pictures.append(render(crystal, color=found, legend=True, width=520, height=440))
icosahedron = mackay(4, 2.55)
found = everything.compute(icosahedron)
found.counts()  # 1 ico at the center, 90 hcp, 20 fcc, 198 other
pictures.append(
    render(
        icosahedron,
        atoms=icosahedron["positions.z"] < 30.5,
        color=found,
        view="top",
        box=False,
        legend=True,
        width=520,
        height=440,
    )
)
write_png(
    "images/ptm-structures.png",
    np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])]),
)
```

![The structures of polyhedral template matching](images/ptm-structures.png)

*Eight structures, with each atom in the color of its type. Top: fcc copper, hcp
magnesium, bcc iron and simple cubic polonium. Bottom: silicon in the cubic diamond
structure, hexagonal diamond (lonsdaleite), graphene, and half of the Mackay icosahedron.
The central atom of the icosahedron is icosahedral, the planes between its twenty
tetrahedra are hcp, the insides of the tetrahedra are fcc, and the surface is other.*

## The RMSD and its cutoff

Thermal motion moves the neighbors away from the ideal template. PTM scales and rotates
the template to fit them as well as possible. The root-mean-square deviation (RMSD) that
remains measures how distorted the surroundings of the atom are. If the smallest RMSD of
all templates is above `rmsd_cutoff`, the atom is `other`.

Without a cutoff you can see how the RMSD of all atoms is distributed, and choose a cutoff
from that:

```python
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
rng = np.random.default_rng(3)
no_cutoff = PolyhedralTemplateMatching(rmsd_cutoff=0)
with plot.style():
    fig, ax = plot.figure("single")
    for shake in (0.05, 0.1, 0.2, 0.4):
        moved = crystal["positions"] + rng.normal(0, shake, (len(crystal), 3))
        rmsd = no_cutoff.compute(crystal.with_columns(positions=moved)).rmsd
        ax.hist(rmsd, bins=np.linspace(0, 0.4, 81), histtype="step", label=f"{shake} Å")
    ax.axvline(0.1, color="0.5", ls="--")
    ax.set_xlabel("RMSD")
    ax.set_ylabel("Atoms")
    ax.legend(title="shaken by")
    plot.save(fig, "images/ptm-rmsd", formats=("png",))
```

![The RMSD of shaken copper](images/ptm-rmsd.png)

*Histograms of the RMSD in copper crystals whose atoms were displaced at random, by a
normal distribution with a width of 0.05 to 0.4 Å along each axis. At room temperature,
copper atoms vibrate by about 0.08 Å along each axis. The default cutoff of 0.1 (dashed)
keeps nearly all atoms for displacements of 0.05 and 0.1 Å, but only a small part for
0.2 Å. A crystal with displacements of 0.4 Å is no longer a crystal.*

Raise the cutoff for hot crystals, or set it to 0 to give every atom the structure of its
best template.

## Orientations

`orientation` is the rotation of the lattice at each atom from its standard orientation.
For cubic structures, the standard orientation has the cubic axes along x, y and z. The
rotation is a quaternion (x, y, z, w). Of all equivalent rotations of the lattice, MDAPY
chooses the one in the fundamental zone of its symmetry.

The atoms of one grain have nearly the same orientation, and [grain
segmentation](grain-segmentation.md) uses this to find the grains. Here the x, y and z of
the quaternion set the color of each atom:

```python
from mdapy.build import build_polycrystal

grains = build_polycrystal(
    build_crystal("fcc", 3.615, elements="Cu"), mp.Box(50.0), 8, seed=3
)
grains = grains.with_columns(
    positions=grains["positions"] + rng.normal(0, 0.05, (len(grains), 3))
)
found = PolyhedralTemplateMatching().compute(grains)
rotation = np.clip(0.5 + 1.25 * found.orientation[:, :3], 0, 1)
rotation[found.structure == 0] = 0.95  # other
write_png(
    "images/ptm.png",
    np.hstack(
        [
            render(grains, color=found, legend=True, width=520, height=440),
            render(grains, color=rotation, width=440, height=440),
        ]
    ),
)
```

![Structures and orientations](images/ptm.png)

*A copper polycrystal of eight grains. Left: the structure of each atom. The insides of
the grains are fcc and the boundaries are other, with some hcp where two grains share a
plane of atoms. Right: the orientation of each atom, which gives each grain its own
color.*

`interatomic_distance` is the distance between nearest neighbors in the lattice that fits
the atom best. With `deformation_gradient=True`, PTM also computes the elastic deformation
gradient. It maps the template, scaled to this distance, onto the actual neighbors. The
[elastic strain](elastic-strain.md) of each atom follows from it.

## Chemical ordering

With `ordering=True`, PTM also compares the elements of the neighbors with the ordered
crystals of each structure. The system needs an `element` column for this. PTM tells these
orderings apart:

| Ordering | Structure | Its atoms |
|---|---|---|
| `pure` | any | all neighbors are of the same element as the atom |
| `L10` | `fcc` | layers of two elements alternate along a cube axis, as in CuAu |
| `L12_A` | `fcc` | the face centers of L1<sub>2</sub>, such as Cu in Cu<sub>3</sub>Au |
| `L12_B` | `fcc` | the corners of L1<sub>2</sub>, such as Au in Cu<sub>3</sub>Au |
| `B2` | `bcc` | the eight first neighbors are of the other element and the six second ones of the atom's own, as in CuZn |
| `zincblende_wurtzite` | `cubic_diamond`, `hexagonal_diamond` | the four first neighbors are of the other element and the twelve second ones of the atom's own, as in GaAs and ZnO |
| `boron_nitride` | `graphene` | the three first neighbors are of the other element and the six second ones of the atom's own, as in hexagonal BN |
| `other` | any | none of these, as for most atoms of a random alloy |

```python
ordered = PolyhedralTemplateMatching(
    PolyhedralTemplateMatching.NAMES[1:], ordering=True
)
alloys = [
    build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)),
    build_crystal("fcc", 3.8, elements=("Cu", "Au"), repeat=(3, 3, 3)),
    build_crystal("l1_2", 3.75, elements=("Cu", "Au"), repeat=(3, 3, 3)),
    build_crystal("cscl", 2.95, elements=("Cu", "Zn"), repeat=(4, 4, 4)),
    build_crystal("zincblende", 5.65, elements=("Ga", "As"), repeat=(2, 2, 2)),
    build_crystal("wurtzite", 3.25, c=5.21, elements=("Zn", "O"), repeat=(4, 4, 3)),
    build_crystal("graphene", 2.50, c=10.0, elements=("B", "N"), repeat=(5, 5, 1)),
]
side = [1.0, 0.5, 0.35]  # off the rows of atoms along [111]
pictures = []
for crystal in alloys:
    found = ordered.compute(crystal)
    title = ", ".join(found.ordering_names[k] for k in np.unique(found.ordering))
    pictures.append(
        render(crystal, radius=0.8, view=side, legend=title, width=520, height=440)
    )

# Cu3Au with 4 pairs of Cu and Au swapped: the atoms around them are other
mixed = build_crystal("l1_2", 3.75, elements=("Cu", "Au"), repeat=(4, 4, 4))
element = np.asarray(mixed["element"]).copy()
copper = rng.choice(np.flatnonzero(element == "Cu"), 4, replace=False)
gold = rng.choice(np.flatnonzero(element == "Au"), 4, replace=False)
element[copper], element[gold] = "Au", "Cu"
found = ordered.compute(mixed.with_columns(element=element))
colors = np.array(PolyhedralTemplateMatching.ORDERING_COLORS)
names = {found.ordering_names[k]: colors[k] for k in np.unique(found.ordering)}
pictures.append(
    render(
        mixed,
        color=colors[found.ordering],
        radius=0.8,
        view=side,
        legend=names,
        width=520,
        height=440,
    )
)
write_png(
    "images/ptm-ordering.png",
    np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])]),
)
```

![Chemical ordering](images/ptm-ordering.png)

*Ordered crystals in the colors of their elements. The title of each picture lists the
orderings that PTM found. Top: pure copper, L1<sub>0</sub> CuAu, L1<sub>2</sub>
Cu<sub>3</sub>Au with its two sublattices, and B2 CuZn. Bottom: zincblende GaAs, wurtzite
ZnO, hexagonal boron nitride, and Cu<sub>3</sub>Au in which 4 of the 64 Au atoms were
swapped with Cu atoms. The last picture shows the colors of the orderings instead: where
the neighbors of an atom no longer match a sublattice, the atom is other.*

The ordering belongs to the best template of the atom. An atom that is `other` because its
RMSD is above the cutoff therefore keeps the ordering of that template. An atom that
matches no template has the ordering `other`.

The fraction of atoms with an ordering measures the chemical order of an alloy. The
[Warren–Cowley parameters](warren-cowley.md) are another measure of it.

## Parameters

`PolyhedralTemplateMatching(structures=("fcc", "hcp", "bcc"), *, rmsd_cutoff=0.1, deformation_gradient=False, ordering=False, template_neighbors=False)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `structures` | iterable of str | `("fcc", "hcp", "bcc")` | | the structures to look for: `fcc`, `hcp`, `bcc`, `ico`, `sc`, `cubic_diamond`, `hexagonal_diamond` and `graphene` |
| `rmsd_cutoff` | float64 | 0.1 | | an atom whose RMSD is larger is `other`; 0 means no cutoff |
| `deformation_gradient` | bool | `False` | | also compute the elastic deformation gradient of each atom |
| `ordering` | bool | `False` | | also find the chemical ordering, from the `element` column |
| `template_neighbors` | bool | `False` | | also return the neighbors of each atom in the order of its template |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, it must contain the 18
nearest neighbors of every atom.

Without a list, PTM finds the neighbors as it needs them, which takes less memory. For the
diamond and graphene structures it also looks at the neighbors of the neighbors. If you
look for these structures, a list from `NeighborList.build(system, num_neighbors=18)`
makes the analysis faster.

## Results

`compute` returns a `PTMResult`. It is a [`StructureResult`](index.md#results) with the
types `other`, `fcc`, `hcp`, `bcc`, `ico`, `sc`, `cubic_diamond`, `hexagonal_diamond` and
`graphene`, numbered as in OVITO. It has these further attributes:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `rmsd` | (N,) float64 | | the root-mean-square deviation from the best template, after scaling; 0 where no template matches |
| `interatomic_distance` | (N,) float64 | Å | the distance between nearest neighbors in the matched lattice |
| `orientation` | (N, 4) float64 | | the rotation of the lattice from its standard orientation, a quaternion (x, y, z, w) |
| `deformation_gradient` | (N, 3, 3) float64 or `None` | | the elastic deformation gradient; it maps the template, scaled to the interatomic distance, onto the neighbors |
| `ordering` | (N,) int8 or `None` | | the chemical ordering, an index into `ordering_names`: `other`, `pure`, `L10`, `L12_A`, `L12_B`, `B2`, `zincblende_wurtzite` and `boron_nitride` |
| `correspondences` | (N,) uint64 | | the order of the neighbors that matches the template, encoded as OVITO's Correspondences |
| `template_index` | (N,) int8 | | which of the equivalent templates of the structure was matched |
| `neighbors` | (N, 16) `index_dtype` or `None` | | the neighbors of each atom in the order of the points of its template; unused places are -1 |

The columns are `ptm_structure`, `ptm_rmsd`, `ptm_interatomic_distance` and
`ptm_orientation`. If you asked for them, there are also `ptm_deformation_gradient`, with
9 values per atom, row by row, and `ptm_ordering`.

An atom whose RMSD is above the cutoff is `other`, but keeps all other results of its best
template, as in OVITO. An atom that matches no template gets zeros, and −1 in `neighbors`.

## Errors

The constructor raises `InvalidParameter`

- when `structures` is empty or contains an unknown name;
- when `rmsd_cutoff` is negative.

`compute` raises

- `InvalidParameter` when the neighbor list does not belong to the system or does not
  contain the 18 nearest neighbors of every atom;
- `MissingProperty` when you ask for the ordering and the system has no `element` column.

## Definition

**The neighbors.** PTM takes the 18 nearest neighbors of an atom. It sorts them by the
solid angle of the face that each shares with the atom in the Voronoi construction, the
largest first.

**The mappings.** For fcc, hcp, icosahedral, bcc and simple cubic, the first 12, 14 or 6
of these neighbors form a convex hull. PTM brings the graph of the edges of this hull into
a canonical form. It then finds the templates with the same graph, and with them every way
in which the neighbors can correspond to the points of a template. The diamond structures
and graphene use only the 13 nearest neighbors of each atom, in the same order of the
solid angle. For the diamond structures, PTM matches the first 4 of them together with 3
neighbors of each of these. For graphene, it matches the first 3 and 2 neighbors of each.

**The fit.** For every mapping, PTM centers and scales the neighbors and finds the
rotation that brings the template closest to them, by the quaternion method. The mapping
and the structure with the smallest RMSD are chosen. The interatomic distance follows from
the scale of this fit. The deformation gradient is the linear map that brings the scaled
template closest to the neighbors. For the chemical ordering, PTM compares the elements of
the neighbors with the sublattices of the ordered structures on the same template.

**Difference from OVITO.** In a perfect crystal, several neighbors are at exactly the same
distance, and MDAPY may take them in another order than OVITO. The structure types are the
same, but an atom that matches no structure may report another best template.

## See also

- [Common neighbor analysis](cna.md) is faster, but computes no orientations.
- OVITO has the same analysis as [Polyhedral template
  matching](https://docs.ovito.org/reference/pipelines/modifiers/polyhedral_template_matching.html).

!!! quote "Please cite"
    [Larsen, Schmidt and Schiøtz (2016)](../reference/references.md#larsen2016).
