# Dislocation analysis

The dislocation analysis finds the dislocations of a crystal as lines. It gives the
Burgers vector of each line and the junctions where lines meet. It also finds the partial
dislocations at the edges of stacking faults. In MDAPY it is the class
`DislocationAnalysis`, which uses the dislocation extraction algorithm (DXA) of OVITO.

Defects that are not dislocations, such as grain boundaries, free surfaces and voids, are
enclosed by a surface, the defect mesh.

The example analyzes a crystal of copper with an edge dislocation and an opposite one,
each split into two Shockley partials 10 Å apart:

```python
import numpy as np
from mdapy.analysis import DislocationAnalysis
from mdapy.build import dislocation_quadrupole

# one edge dislocation of copper and its opposite, each split into two
# Shockley partials 10 Å apart
system = dislocation_quadrupole(
    "fcc edge", 3.615, (168.4, 121.4, 75.4), (14, 8, 6), elements="Cu", dissociation=10
)
result = DislocationAnalysis("fcc").compute(system)
len(result.lines)  # 4 partials
line = result.lines[0]
line.family  # 1/6<112>: a Shockley partial
line.burgers  # [-1/6, -1/3, 1/6] in the lattice frame, units of a
line.spatial_burgers  # Å, [-1.278, 0, 0.738] along the axes of the box
line.loop, line.infinite  # True, True: straight through the periodic box
line.length  # Å, 26.6
result.lengths()  # Å, {"1/2<110>": 0, "1/6<112>": 106.3, ..., "other": 0}
result.counts()  # atoms, {"other": 120, "fcc": 3630, "hcp": 138, ...}
system = system.with_columns(result)  # dxa_structure, dxa_crystal_cluster
```

In the next example a disc of vacancies in a (111) plane of copper collapses into a Frank
loop, which turns into a stacking-fault tetrahedron. Its edges are six Shockley partials
and six stair-rod dislocations, which meet at junctions:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

copper = build_crystal(
    "fcc",
    3.615,
    elements="Cu",
    orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    repeat=(14, 8, 4),
)
p = copper["positions"] - copper.box.matrix.diagonal() / 2
plane = p[np.argmin(np.abs(p[:, 2])), 2]  # the (111) plane through the middle
disc = (np.abs(p[:, 2] - plane) < 0.3) & (np.linalg.norm(p[:, :2], axis=1) < 10)
relaxed = minimize(copper.filter(~disc), EAM.zhou(["Cu"]), max_force=1e-2).system

tetrahedron = DislocationAnalysis("fcc").compute(relaxed)
len(tetrahedron.lines), len(tetrahedron.junctions)  # 12 lines, 6 junctions
tetrahedron.lengths()  # Å, {"1/6<112>": 68.8, "1/6<110>": 56.7, ...}
tetrahedron.lines[0].junctions  # the junctions at its first and last point
```

The [renderer](visualization/rendering.md) draws the partials with the stacking faults
between them, and the tetrahedron. The lines have the colors of their families, and a
legend names the atoms and the lines shown:

```python
from mdapy.visualization import render, write_png

kinds = {"1/2<110>": "perfect", "1/6<112>": "Shockley", "1/6<110>": "stair-rod",
         "1/3<100>": "Hirth", "1/3<111>": "Frank"}  # fmt: skip


def legend(found, shown):
    """The structures of the atoms shown and the families of the lines."""
    names = {found.names[k]: found.colors[k] for k in np.unique(found.structure[shown])}
    palette = DislocationAnalysis.FAMILY_COLORS[found.crystal]
    for family in sorted({line.family for line in found.lines}):
        names[f"{kinds.get(family, 'other')} {family}"] = palette[family]
    return names


hcp = result.structure == result.names.index("hcp")
not_fcc = tetrahedron.structure != tetrahedron.names.index("fcc")
pictures = [
    render(
        system,
        atoms=hcp,
        color=result,
        legend=legend(result, hcp),
        radius=0.8,
        dislocations=result,
        burgers_vectors=True,
        burgers_scale=5,
        width=640,
        height=500,
    ),
    render(
        relaxed,
        atoms=not_fcc,
        color=tetrahedron,
        legend=legend(tetrahedron, not_fcc),
        radius=0.6,
        dislocations=tetrahedron,
        width=640,
        height=500,
    ),
]
write_png("images/dislocations.png", np.hstack(pictures))
```

![Partial dislocations and a stacking-fault tetrahedron](images/dislocations.png)

*Left: the four Shockley partials (amber) with their Burgers vectors (gray arrows).
Between the two partials of each pair lies a stacking fault, two layers of hcp atoms
(red). One of the faults crosses the periodic boundary. Right: the stacking-fault
tetrahedron that the Frank loop relaxed into. Shockley partials (amber) and stair-rods
(magenta) run along its edges. The hcp atoms are those of its faces, and the white atoms
those of its edges and corners.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | str | | | the crystal: `fcc`, `hcp`, `bcc`, `cubic_diamond` or `hexagonal_diamond` |
| `circuit_length` | int32 | 14 | | the number of edges of the longest Burgers circuit that finds a line; at least 3 |
| `stretch` | int32 | 9 | | how many edges longer a circuit may become while it follows a line |
| `perfect_only` | bool | `False` | | find perfect dislocations only: the atoms of stacking faults count as `other`, and two partials make one line |
| `point_separation` | float64 | 2.5 | | how sparse the points along the lines are: each point is the mean of several points found, of more where the line is wider; 0 keeps all points |
| `smoothing` | int32 | 1 | | the number of smoothing steps of the lines |
| `mesh_smoothing` | int32 | 8 | | the number of smoothing steps of the defect mesh |
| `interface_mesh` | bool | `False` | | also give the interface mesh, on which the circuits run |
| `low_ca_ratio` | bool | `False` | | for `hcp` with a low c/a, [below](#hcp-crystals-with-a-low-ca) |
| `core_atoms` | bool | `False` | | also give the atoms of the core of each line, [below](#core-atoms) |

`compute(system, *, progress=None, cancel=None)` takes `progress` and `cancel` as [every
analysis](index.md#parameters) does, but no neighbor list. Two atoms must not be at the
same position. The analysis does not check this.

**Structures.** The analysis looks for the structures that belong to the crystal, as OVITO
does:

- For `fcc` and `hcp` it looks for both, because each is the stacking fault of the other.
- For `bcc` it looks for bcc.
- For the two diamonds it looks for cubic and hexagonal diamond.

**Longer circuits.** A larger `circuit_length` finds dislocations with wider cores, but
takes longer.

### hcp crystals with a low c/a

When the c/a of an hcp crystal is low, the 12 nearest neighbors of an atom are no longer
those of hcp, and the atoms count as `other`. In our tests this happened below a c/a of
about 1.1 in a perfect crystal, and below about 1.15 to 1.2 when the atoms vibrate.

`low_ca_ratio=True` helps in this case. An atom that is not recognized is tried again. Its
c axis is found from the two triangles of its 6 nearest neighbors, and its 14 nearest
neighbors are stretched along this axis to the ideal c/a. OVITO has the same option. It
has no effect for the other crystals.

With it, a nearly perfect crystal is recognized down to a c/a of about 0.75. The more the
atoms vibrate, the earlier it fails: with random displacements of 0.06 Å along each axis
in a crystal with a = 3 Å, 99 % of the atoms were hcp at a c/a of 0.85, and 57 % at 0.75.

```python
from mdapy.build import build_crystal

hcp = build_crystal("hcp", 3.0, c=3.0, elements="Mg", repeat=(8, 5, 5))
DislocationAnalysis("hcp").compute(hcp).counts()["hcp"]  # 0
DislocationAnalysis("hcp", low_ca_ratio=True).compute(hcp).counts()["hcp"]  # 400, all
```

## Results

`compute` returns a `DislocationResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `crystal` | str | the crystal analyzed |
| `lines` | tuple of `DislocationLine` | the dislocation lines |
| `junctions` | (J, 3) float64 | the points in Å where three or more lines meet, in the box |
| `structure` | (N,) int8 | the structure of each atom, an index into `names`; its column `dxa_structure` |
| `names` | tuple of str | `other`, `fcc`, `hcp`, `bcc`, `cubic_diamond`, `hexagonal_diamond` |
| `colors` | tuple of (3,) float64 | the default color of each structure |
| `crystal_cluster` | (N,) int64 | the crystal cluster of each atom, −1 for none; its column `dxa_crystal_cluster` |
| `clusters` | `CrystalClusters` | the crystal clusters |
| `defect_mesh` | `TriangleMesh` | the surface around the defects that are not dislocations, closed over the free ends of the lines, its normals pointing into the crystal |
| `defect_atoms` | (V,) int64 | the atom at each vertex of the defect mesh, −1 at the end of a line |
| `interface_mesh` | `TriangleMesh` or `None` | the mesh between the good crystal and the rest, with `interface_mesh=True` |
| `interface_atoms` | (V,) int64 or `None` | the atom at each of its vertices |
| `core_atoms` | (N,) int64 or `None` | the index into `lines` of the line whose core holds each atom, −1 for the atoms in no core, with `core_atoms=True`; its column `dxa_core_atoms` |
| `lengths()` | dict of str to float64 | the total length of the lines of each family of the crystal in Å, `other` last |
| `total_length` | float64 | the total length of the lines in Å |
| `densities()` | dict of str to float64 | the length of the lines of each family per volume of the box in Å⁻², `other` last; times 10<sup>20</sup> in m⁻² |
| `density` | float64 | the total length of the lines per volume of the box in Å⁻² |
| `counts()` | dict of str to int64 | the number of atoms of each structure, by name |
| `write(path)` | | writes the lines, the crystal clusters and the defect mesh as a CA file, below |

A `DislocationLine` has these attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `points` | (P, 3) float64 | the points along the line in Å, unwrapped: consecutive points are close also across a periodic boundary |
| `burgers` | (3,) float64 | the Burgers vector in the lattice frame of its crystal cluster, in units of the lattice constant |
| `spatial_burgers` | (3,) float64 | the Burgers vector in Å along the axes of the box. It follows from `burgers` with the orientation and the stretch of the crystal cluster. Where the lattice within 7 Å of the line is turned by more than 3° from the cluster, for example because the cluster holds two grains, the orientation of that lattice is used |
| `cluster` | int32 | the crystal cluster of the lattice frame |
| `family` | str | the family of the Burgers vector, or `other` |
| `length` | float64 | the length in Å |
| `loop` | bool | whether the line closes on itself: a loop, or a line through periodic boundaries |
| `infinite` | bool | whether it closes through periodic boundaries |
| `junctions` | (int32, int32) | the junctions at its first and last point, −1 for a free end and for the ends of a closed line |
| `character()` | (P,) float64 | the angle in degrees between the line and `spatial_burgers` at each point: 0 for screw, 90 for edge |

These are the families of Burgers vectors of each crystal:

| Crystal | Families |
|---|---|
| `fcc` | `1/2<110>` perfect, `1/6<112>` Shockley, `1/6<110>` stair-rod of the Lomer–Cottrell lock, `1/3<100>` Hirth, `1/3<111>` Frank, `1/6<310>` and `1/3<110>` the stair-rods where Shockley partials on two {111} planes meet in other ways |
| `bcc` | `1/2<111>`, `<100>`, `<110>` |
| `cubic_diamond` | `1/2<110>`, `1/6<112>`, `1/6<110>`, `1/3<111>` |
| `hcp` | `1/3<11-20>`, `<0001>`, `<1-100>`, `1/3<1-100>`, `1/3<11-23>` |
| `hexagonal_diamond` | `1/3<11-20>`, `<0001>`, `<1-100>`, `1/3<1-100>` |

A `CrystalClusters` describes the crystal clusters, the regions of the crystal with one
lattice frame:

| Attribute | Type | Meaning |
|---|---|---|
| `structure` | (C,) int8 | the structure of each cluster, an index into `names` |
| `sizes` | (C,) int64 | the number of atoms of each |
| `orientation` | (C, 3, 3) float64 | the matrix that takes vectors of its lattice frame, in units of the lattice constant, to vectors in Å along the axes of the box |

**Lattice frame.** The lattice frame of a cubic crystal is that of its cubic cell. For hcp
and hexagonal diamond, c is along z and a<sub>1</sub> along x. Their unit of length is the
lattice constant of the cubic crystal with the same distance between nearest neighbors, √2
a for hcp.

The symmetry of a lattice allows several frames. MDAPY takes the one that is closest to
the axes of the box. For a crystal whose axes lie along the box, the Burgers vectors
therefore have their usual form.

**Pictures.** `render(system, dislocations=result)` draws the lines as tubes and cuts them
at the periodic boundaries. These options change the picture:

- `dislocation_color` sets one color for all lines, or colors them by their
  [character](#screw-and-edge). By default, each line has the color of its family from
  `DislocationAnalysis.FAMILY_COLORS[crystal]`.
- `burgers_vectors=True` draws the Burgers vector in space as an arrow from the middle of
  each line, `burgers_scale` times as long as the vector.
- `mesh=result.defect_mesh` draws the defect mesh.

### Screw and edge

`line.character()` gives the angle between the line and its Burgers vector at each point.
It is 0° where the line is a screw dislocation and 90° where it is an edge dislocation.
The direction of the line at a point follows from the points before and after it, also
across the ends of a closed line.

In fcc, the Shockley partials of an edge dislocation are 60° partials, as in the first
example. Those of a screw dislocation are 30° partials:

```python
angles = result.lines[0].character()  # degrees, about 60 at every point
weights = np.linalg.norm(np.gradient(result.lines[0].points, axis=0), axis=1)
np.average(angles, weights=weights)  # 60, the mean along the line
```

Around a loop the angle changes. The line is screw where it runs along its Burgers vector
and edge where it runs across it.

`render(..., dislocation_color="character")` colors each piece of a line by this angle,
from blue for screw to red for edge, with the colormap coolwarm. The next picture compares
the 60° partials of edge dislocations with the 30° partials of screw dislocations:

```python
from mdapy.visualization import colormap

screws = dislocation_quadrupole(
    "fcc screw", 3.615, (168.4, 121.4, 75.4), (6, 8, 10), elements="Cu", dissociation=10
)
split = DislocationAnalysis("fcc").compute(screws)
shades = colormap(np.array([0.0, 30.0, 60.0, 90.0]), "coolwarm", value_range=(0, 90))
angles = dict(zip(("0°, screw", "30°", "60°", "90°, edge"), shades))
pictures = [
    render(
        crystal,
        atoms=found.structure == found.names.index("hcp"),
        color=(0.75, 0.75, 0.75),  # gray, apart from the colors of the lines
        radius=0.6,
        dislocations=found,
        dislocation_color="character",
        legend=angles,
        width=640,
        height=500,
    )
    for crystal, found in ((system, result), (screws, split))
]
write_png("images/dislocation-character.png", np.hstack(pictures))
```

![Partial dislocations colored by their angle to the Burgers vector](images/dislocation-character.png)

*The Shockley partials of edge dislocations (left), at 60° to their Burgers vectors, and
of screw dislocations (right), at 30°. The color of the lines runs from blue for screw to
red for edge. The gray atoms are the hcp atoms of the stacking fault between the partials
of each pair.*

### Core atoms

With `core_atoms=True`, the result tells which atoms form the core of each line.
`core_atoms` holds the index into `lines` for each atom, and −1 for the atoms that are in
no core. The core of a line is the bad crystal that its Burgers circuits enclose, as the
[definition](#definition) explains. The structure of an atom does not matter, so an fcc
atom at the rim of the bad crystal is a core atom too:

```python
cores = DislocationAnalysis("fcc", core_atoms=True).compute(system)
core = cores.core_atoms  # the line of each atom, -1 for none
np.bincount(core[core >= 0])  # atoms, [42, 42, 42, 42] in the cores of the partials
np.bincount(cores.structure[core >= 0])  # [120, 23, 25]: other, fcc and hcp
system.with_columns(cores)  # with the column dxa_core_atoms too

shown = core >= 0
picture = render(
    system,
    atoms=shown,
    color=cores,
    legend=legend(cores, shown),
    radius=0.8,
    dislocations=cores,
    width=640,
    height=500,
)
write_png("images/dislocation_cores.png", picture)
```

![The atoms of the cores of four partial dislocations](images/dislocation_cores.png)

*The core atoms of the four Shockley partials of the first example, in the colors of their
structures, around the lines (amber).*

Some lines need a rule:

- **A line ends on a free surface.** Its core contains the bad crystal up to the surface,
  but not the atoms of the surface over which its circuits spread.
- **A line ends in other bad crystal**, such as a grain boundary. The atoms that are
  nearer to its last circuits than to the rest of the boundary belong to its core.
- **An atom is in the cores of two lines**, as at a junction. It belongs to the line that
  comes first in `lines`.

### Some atoms only

To analyze only some of the atoms, such as one sublattice of a compound, analyze a system
that contains only these atoms. The others are then ignored. For example, gallium arsenide
is a zinc blende crystal, which consists of two fcc lattices, so its gallium atoms alone
are fcc:

```python
from mdapy.build import dislocation_quadrupole

gaas = dislocation_quadrupole(
    "diamond screw", 5.65, (119.0, 53.8, 59.5), (6, 10, 3), elements=("Ga", "As")
)
gallium = gaas["element"] == "Ga"
found = DislocationAnalysis("fcc").compute(gaas.filter(gallium))
[line.family for line in found.lines]  # ["1/2<110>", "1/2<110>"]
structure = np.zeros(len(gaas), dtype=np.int8)  # of every atom, other for As
structure[gallium] = found.structure
```

The values per atom are those of the atoms that you analyzed, in their order.

### CA files

`result.write("dislocations.ca")` writes the result as a crystal analysis file of OVITO,
version 6. OVITO opens it like the files of its own dislocation analysis.
`read_dislocations` reads such a file back, and also reads the files that OVITO writes:

```python
from mdapy.analysis import read_dislocations

result.write("dislocations.ca")
again = read_dislocations("dislocations.ca")
again.lengths()  # Å, as result.lengths()
```

**What the file holds.** The file holds

- the box;
- the structures and their families of Burgers vectors, with the colors of
  `FAMILY_COLORS`;
- the structure, the orientation and the size of each crystal cluster;
- the points, the Burgers vector in the lattice frame and the cluster of each line;
- the junctions;
- the defect mesh, whose triangles run the other way round, as OVITO keeps them.

It holds no atoms. The result that you read back therefore has an empty `structure` and
`crystal_cluster`, and its `defect_atoms` is −1 at every vertex.

**What differs after reading.** The `spatial_burgers` follow from the orientation of each
cluster, also where the lattice around a line is turned from it. `crystal` is the one that
the file names. The files of OVITO do not name it, so for them it is the structure whose
clusters hold the most atoms.

**In OVITO.** OVITO keeps the orientations of the clusters in float32, so its Burgers
vectors in space differ from `spatial_burgers` by about $10^{-6}$ Å. In its statistics it
names each family by one of its vectors, such as `1/2<011>`.

**Files that can be read.** `read_dislocations` reads versions 5 to 7, and from a file
with several frames the first one. It raises `FileFormatError` when a file does not follow
the format. `mdapy.io.read` and `read_trajectory` read systems of atoms, so they do not
read these files. Their error for a `.ca` file refers to `read_dislocations`.

**Compression.** With the suffix `.gz`, `.bz2`, `.xz` or `.zst` the file is compressed.
OVITO reads `.gz`.

## Errors

The constructor raises `InvalidParameter`

- when `crystal` is unknown;
- when `circuit_length` is not an integer of at least 3;
- when `stretch`, `smoothing` or `mesh_smoothing` is not an integer of at least 0;
- when `point_separation` is negative or not finite.

`compute` raises `InvalidParameter` when the box is so short along a periodic direction
that an atom meets its own periodic image, or that an edge of the mesh spans half the box.
[Replicate](../structures/build/transform.md) the system first.

## Limits

- **Grain boundaries.** The analysis finds the dislocations of low-angle grain boundaries
  and of twin boundaries well. In general grain boundaries it finds only some of them, and
  it is not clear what the lines found there mean. Their number and length depend on the
  grain to which the atoms of the boundary are assigned. Draw no conclusions from the
  lines in such boundaries. OVITO says the same of its own analysis.
- **Small loops** come out shorter than 2πR, because the lines are smoothed. For test
  loops in copper and iron, the length was too short by 4 to 9 % at a radius of 10 Å and
  by 1 to 3 % at 18 Å.
- **Lines that meet over a long stretch.** When lines end on one elongated defect, they
  are drawn to its center, and their length comes out too large. Two crossing loops of
  17 Å radius in iron gave 298 Å (OVITO 287 Å), against about 210 Å for the two loops
  alone.
- **Wide partials.** With `perfect_only`, two partials that are far apart are not joined
  into one perfect line and are left out. In our tests with straight dislocations in
  copper, they were joined up to a distance of 14 Å. With a `circuit_length` of 20 and a
  `stretch` of 12, they were joined up to 20 Å.
- **Disorder.** The analysis tolerates random displacements of the atoms of 0.15 Å along
  each axis. At 0.2 Å the lines break into pieces, and half of their length or more can be
  missing. At 0.25 Å no line is found. For comparison, the atoms of copper vibrate by
  about 0.08 Å at room temperature.
- **Units.** Positions must be in Å, because the result depends on the unit. The analysis
  recognizes empty space between atoms by comparing a length with the square of another
  one, as OVITO does. With lengths in pm it finds nothing. With lengths in nm it still
  finds lines, but the surfaces around voids differ.
- **Order of the atoms.** Where a circuit could go two ways, the order of the atoms
  decides. In our tests another order changed the total length by about 0.1 % for the
  straight partials above, and by up to 3 % for the tetrahedron. For the same order, the
  results are the same in every run and for any number of threads.
- **Turned lattices.** A cluster can hold two grains, or a strongly bent crystal. Where
  the lattice around a line is turned by more than 3° from the mean orientation of its
  cluster, the spatial Burgers vector is that of the lattice around the line. At a
  junction of lines in differently turned lattices, the spatial vectors then need not add
  up to zero. The lattice vectors `burgers` of one cluster always do.

## Where the results differ from OVITO

The two programs find the same lines in most cases: for straight, split and bent
dislocations, loops, locks, stacking-fault tetrahedra, twins, low-angle boundaries and
crystals at a finite temperature. The families and the Burgers vectors are the same, and
the lengths agree within about 0.5 %. The results differ in these cases:

- **Junctions.** Where lines meet, one program can give a short line between two junctions
  where the other gives a single node, or it can split a line in two. The Burgers vectors
  add up to the same. Two crossing loops of bcc made one node of eight lines in MDAPY, and
  in OVITO two nodes joined by a short ⟨100⟩ line. The total length in MDAPY was 4 %
  larger.
- **Slivers of crystal.** Some lines are found in a cluster of fewer than 100 atoms, such
  as the layer of crystal inside an extrinsic fault next to a lock. MDAPY gives such a
  line in the largest crystal cluster that is related to it. OVITO keeps the frame of the
  small cluster, whose orientation is not well determined. Its Burgers vector there is off
  by up to 0.5 Å and need not be a lattice vector.
- **Grain boundaries.** MDAPY assigns an atom outside the crystal to the cluster to which
  most of the crystal atoms around it belong. OVITO takes the cluster of the first such
  atom that its tessellation lists. The interface mesh of MDAPY therefore lies on the
  atoms of the boundary, and that of OVITO one layer further out. In general boundaries
  MDAPY finds 6 to 11 % more line length. The length in OVITO itself changes by about 4 %
  with the order of the atoms.
- **Turned lattices.** MDAPY gives the spatial Burgers vector of the lattice around a
  line, as described above. OVITO gives that of the mean orientation of the cluster.
- **Families.** OVITO counts the stair-rods `1/6<310>` and `1/3<110>` of fcc as "Other".
- **Ties of the tessellation.** In a perfect lattice, four atoms on a circle can be
  divided into triangles along either diagonal. MDAPY decides this by moving the atoms by
  up to $10^{-4}$ Å, and OVITO has its own rule. The triangles of the meshes can therefore
  differ there, but their areas do not.
- **Lattice frames.** Both programs give a cluster the lattice frame that is closest to
  the axes of the box. When two frames are equally close, they may choose different ones.
  The lattice Burgers vectors then differ by a rotation of the lattice. The spatial ones
  do not.
- **Core atoms.** `core_atoms=True` corresponds to the option of OVITO that marks the
  atoms of the dislocation cores, whose particle property is `Dislocation`. The numbers of
  the lines can differ. In these cases both programs mark the same atoms, except for up to
  three where their tessellations differ (see the ties above):
    - loops, and loops that cross with junctions;
    - a loop through a region of bad crystal 7 Å in radius, or past a void 4.5 Å in
      radius;
    - straight lines through periodic boxes that are 7 to 11 Å long along the line.

    This holds for OVITO on macOS. On Linux, OVITO marks up to 11 more atoms of the good
    crystal next to some loops. MDAPY gives the same atoms on both systems.

    In these cases the core atoms differ:

    - **Longer periodic boxes.** From a length along the line of about 9 Å in copper and
      12 Å in iron, OVITO 3.18.0 marks 3 to 15 atoms of the good crystal at one place next
      to the core. They are not on or inside its interface mesh. In boxes of 25 Å and
      more, OVITO can also leave a part of the line without core atoms, such as 37 Å of a
      partial in a box of 53 Å. MDAPY marks the same atoms in every period of such a line.
    - **Free surfaces.** Where lines end on a free surface, the two programs place the
      ends a few Å apart, so the core atoms next to them differ. For two partials through
      a plate 13 Å thick, 3 of 44 atoms differ.
    - **Large regions of bad crystal.** Where a line ends in bad crystal that its circuits
      do not pass around, the two programs divide the atoms differently, and the lines
      differ too. For a region of bad crystal 9 Å in radius that breaks a loop, MDAPY
      marks 103 of 146 atoms and OVITO 80, and 67 of them are the same.
    - **Large voids.** Around a void 6 Å in radius on a loop, MDAPY marks 4 more atoms,
      of 169. The tetrahedra there are close to the size that counts as empty space.

OVITO also has an option to analyze only the selected atoms. In MDAPY, analyze a system
that contains only [those atoms](#some-atoms-only).

## Definition

**Crystal clusters.** Common neighbor analysis with adaptive cutoffs finds the atoms of
the crystal, with the rules of OVITO's dislocation analysis. The neighbors of each of
these atoms are put in the order of the ideal neighbors of its lattice. Neighboring atoms
of one structure belong to the same crystal cluster, with one lattice frame, when their
neighbors map onto each other by a rotation of the lattice. Two clusters that touch, or
that both touch a third one, are related by the rotation between their frames.

**Ideal vectors.** The Delaunay tessellation divides space into tetrahedra with the atoms
at their corners. Each edge gets an ideal vector, which is the vector between its two
atoms in the perfect crystal. It is found by going from neighbor to neighbor through the
crystal atoms, in at most four steps. An atom that belongs to no cluster takes the cluster
to which most of the crystal atoms next to it belong.

**Interface mesh.** A tetrahedron is good when the ideal vectors of its six edges are
known and add up to zero around each of its faces, and when the rotations between the
frames are consistent as well. In these tetrahedra the atoms map onto the perfect crystal
without a contradiction. The interface mesh consists of the faces between the good
tetrahedra and the rest.

**Burgers circuits.** A Burgers circuit is a closed path of $n$ edges on this mesh. Its
Burgers vector is the sum of the ideal vectors $\mathbf v_k$ of its edges, each turned by
$\mathsf R_k$ into the frame of the first:

$$
\mathbf b = \sum_{k=1}^{n} \mathsf R_k \, \mathbf v_k
$$

A circuit with $\mathbf b \neq 0$ encloses a dislocation. MDAPY looks for such circuits
from the shortest up to `circuit_length` edges. It then moves each circuit along its line
in both directions over the triangles of the mesh. The triangles that it passes belong to
the line, and the centers of the circuit on the way are the points of the line.

**Junctions.** Lines whose circuits meet are joined in a junction, or into one line when
there are only two. Holes that remain between the circuits are searched with circuits
around them, which finds the lines that are still missing there.

**Defect mesh.** The triangles of the mesh that no circuit passed form the defect mesh. It
is closed over the free ends of the lines.

**Final lines.** Each Burgers vector is given in the frame of a cluster of the crystal.
Each line is directed forward along the axis that it follows most closely. The lines are
then coarsened and smoothed.

**Core atoms.** The core of a line consists of bad tetrahedra, which are the tetrahedra
that are neither good nor empty space. It contains those behind the triangles that the
circuits of the line passed, and those that are connected to them through other bad
tetrahedra. Some bad tetrahedra can be reached from the triangles of several lines, or
from those of the defect mesh. Each of them belongs to the one that is the fewest steps
away, from tetrahedron to tetrahedron. If two are equally near, a line comes before the
defect mesh, and the first line before the others. The core atoms of a line are the atoms
at the corners of its tetrahedra.

**Sign of the Burgers vector.** The direction of a line and the sign of its Burgers vector
follow OVITO. [`insert_dislocation`](../structures/build/dislocations.md) and the
dislocation models of the structure builder use the same convention, so for a line along
+z the analysis finds the Burgers vector that you put in. In the convention of Hirth and
Lothe (FS/RH) the sign is the opposite.

!!! quote "Please cite"
    [Stukowski and Albe (2010)](../reference/references.md#stukowski2010)
    and [Stukowski, Bulatov and Arsenlis (2012)](../reference/references.md#stukowski2012dxa).

## See also

- OVITO [Dislocation analysis
  (DXA)](https://docs.ovito.org/reference/pipelines/modifiers/dislocation_analysis.html)
  is the same method and the reference for this page.
- [Dislocations](../structures/build/dislocations.md) explains how to build dislocations.
- [Common neighbor analysis](cna.md) and [planar faults](planar-faults.md) identify the
  atoms of the defects.
- The [surface mesh](surface-mesh.md) finds free surfaces and voids.
