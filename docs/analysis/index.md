---
hide:
  - toc
---

# Analysis

This part answers questions about structures and trajectories, wherever they come from:
MDAPY's own runs, LAMMPS dumps, VASP outputs or any other file MDAPY reads. An analysis
gives a value for each atom, such as its crystal structure or its strain, or one for the
whole system, such as a radial distribution function.

**Start here:** lesson [2. Asking the atoms questions](../getting-started/learn/analyses.md),
then [Common neighbor analysis](cna.md) and the [radial distribution function](rdf.md).
Every analysis is [used the same way](#how-an-analysis-is-used).

<div class="grid cards overview" markdown>

-   [![A copper polycrystal: fcc grains in blue, and the atoms of their boundaries alone](images/cna.png)](#structure-identification)

    **[Structure identification](#structure-identification)**

    Which crystal is around each atom? Where are the grains, twins and faults?

-   [![The Voronoi cells of an fcc atom, of a bcc atom and of atoms packed at random](images/voronoi.png)](#neighbors-and-their-shapes)

    **[Neighbors and their shapes](#neighbors-and-their-shapes)**

    How far, how many, at which angles? Which cells and rings do they form?

-   [![Domains of the two variants of an ordered alloy, in red and blue](images/sublattice-order.png)](#order-and-disorder)

    **[Order and disorder](#order-and-disorder)**

    Solid or liquid? Is the alloy ordered, and how far does the order reach?

-   [![Electron diffraction of a crystal along two axes, and of a liquid](images/electron-diffraction.png)](#scattering-and-diffraction)

    **[Scattering and diffraction](#scattering-and-diffraction)**

    What would X-rays, neutrons or electrons see?

-   [![Partial dislocations beside their stacking faults, and a stacking-fault tetrahedron](images/dislocations.png)](#defects-and-deformation)

    **[Defects and deformation](#defects-and-deformation)**

    Where are the dislocations and vacancies? How strained is each atom?

-   [![Particles colored by the cluster they belong to](images/clusters.png)](#clusters-surfaces-and-molecules)

    **[Clusters, surfaces and molecules](#clusters-surfaces-and-molecules)**

    Which atoms belong together? Where is the surface, and which molecules are there?

-   [![The dynamic structure factor of aluminium, bright along its phonon bands](images/dynamic-structure-factor.png)](#dynamics)

    **[Dynamics](#dynamics)**

    How do the atoms diffuse and vibrate, and when does a solid melt?

-   [![The paths of atoms through a periodic box](images/trajectory-lines.png)](#trajectories-and-statistics)

    **[Trajectories and statistics](#trajectories-and-statistics)**

    Averages and series over the frames, profiles along the box, histograms.

-   [![Strontium titanate with the octahedra of oxygen around titanium](visualization/images/polyhedra.png)](#pictures-figures-and-fits)

    **[Pictures, figures and fits](#pictures-figures-and-fits)**

    Ray-traced pictures and movies, plots, splines, fitted curves.

</div>

## Structure identification

<div class="features" markdown>

- **[Common neighbor analysis](cna.md)** fcc, hcp, bcc or icosahedral: the default for
  metals.
- **[Polyhedral template matching](ptm.md)** Nine structures, with the orientation, the
  strain and the chemical order of each atom.
- **[Ackland–Jones analysis](ackland-jones.md)** fcc, hcp, bcc or icosahedral, from the
  angles between bonds.
- **[Centro-symmetry parameter](csp.md)** How far the neighbors of each atom are from
  opposite pairs: zero in perfect fcc and bcc.
- **[Common neighbor parameter](cnp.md)** Zero in perfect fcc, bcc and diamond, large at
  defects and surfaces; for any structure.
- **[Diamond structure](diamond.md)** Cubic or hexagonal diamond, in silicon, germanium
  and carbon.
- **[CHILL+](chill-plus.md)** Hexagonal or cubic ice, clathrates, their interfaces, or
  liquid water.
- **[Planar faults](planar-faults.md)** Stacking faults and coherent twin boundaries of
  fcc, with their areas.
- **[Grain segmentation](grain-segmentation.md)** The grains of a polycrystal, their sizes
  and orientations.
- **[Space group](space-group.md)** The space group of a crystal and its symmetry
  operations.

</div>

??? note "Which structure analysis to use"

    | Analysis | Tells apart | Also gives | Use it for |
    |---|---|---|---|
    | [CNA](cna.md) | fcc, hcp, bcc, icosahedral, other | | metals: the default, and the fastest |
    | [PTM](ptm.md) | fcc, hcp, bcc, icosahedral, simple cubic, cubic and hexagonal diamond, graphene | the orientation, the elastic strain and the chemical order of each atom | grains, strained crystals, ordered alloys |
    | [Ackland–Jones](ackland-jones.md) | fcc, hcp, bcc, icosahedral, other | | crystals whose neighbors are too spread for CNA |
    | [centro-symmetry](csp.md) | no types: a number per atom | | dislocation cores, faults and surfaces in fcc and bcc |
    | [common neighbor parameter](cnp.md) | no types: a number per atom | | defects in any structure |
    | [diamond structure](diamond.md) | cubic and hexagonal diamond and their neighbors | | silicon, germanium, carbon |
    | [CHILL+](chill-plus.md) | hexagonal and cubic ice, clathrates, interfaces, liquid | | water |

## Neighbors and their shapes

<div class="features" markdown>

- **[Radial distribution function](rdf.md)** g(r), in total and for each pair of elements.
- **[Coordination number](coordination.md)** The neighbors of each atom within a cutoff,
  in total and by element.
- **[Bond angle distribution](bond-angles.md)** The angles between bonds, for each triplet
  of elements.
- **[Bond length distribution](bond-lengths.md)** The lengths of the bonds of a topology,
  for each pair of elements.
- **[Voronoi analysis](voronoi.md)** The cell of each atom: its volume, its faces and its
  index.
- **[Connected clusters](voronoi-connections.md)** How the icosahedra of a glass, or other
  clusters, are connected: by a vertex, an edge, a face, or through each other.
- **[Ring statistics](rings.md)** The rings of a network, such as silica, carbon or ice.

</div>

## Order and disorder

<div class="features" markdown>

- **[Steinhardt parameters](steinhardt.md)** Bond-orientational order, and solid-like
  atoms told from liquid-like ones.
- **[Entropy fingerprint](entropy.md)** The order around each atom, without a reference
  structure.
- **[Spatial correlation function](spatial-correlation.md)** How a property at one place
  goes with one at a distance.
- **[Bond-orientational correlation](bond-orientational-correlation.md)** How far
  crystalline order reaches.
- **[Warren–Cowley parameters](warren-cowley.md)** The chemical short-range order of an
  alloy.
- **[Sublattice order](sublattice-order.md)** The long-range B2 order of a bcc crystal.

</div>

## Scattering and diffraction

<div class="features" markdown>

- **[Structure factor](structure-factor.md)** S(q), in total and for each pair of
  elements.
- **[Total scattering](total-scattering.md)** S(q) and G(r) as an X-ray or neutron
  experiment gives them.
- **[Diffuse scattering](diffuse-scattering.md)** The intensity between and around the
  Bragg peaks.
- **[Powder diffraction](powder-diffraction.md)** The X-ray or neutron powder pattern.
- **[Electron diffraction](electron-diffraction.md)** The selected area pattern along a
  zone axis.

</div>

## Defects and deformation

<div class="features" markdown>

- **[Dislocation analysis](dislocations.md)** Dislocation lines, their Burgers vectors and
  junctions.
- **[Dislocation cores](dislocation-cores.md)** Differential displacements, the Nye tensor
  and the disregistry of a core.
- **[Wigner–Seitz analysis](wigner-seitz.md)** Vacancies and interstitials against a
  reference lattice.
- **[Atomic displacement](displacement.md)** How far each atom moved from a reference.
- **[Atomic strain](atomic-strain.md)** The shear and volumetric strain of each atom
  against a reference.
- **[Elastic strain](elastic-strain.md)** The strain of the lattice at each atom, without
  a reference configuration.

</div>

## Clusters, surfaces and molecules

<div class="features" markdown>

- **[Cluster analysis](clusters.md)** The groups of atoms joined by bonds.
- **[Surface mesh](surface-mesh.md)** The surface of a solid, its volume and its pores.
- **[Isosurfaces and voxels](isosurface.md)** The surface where a field on a grid crosses
  a level.
- **[Chemical species](species.md)** The molecules of a system and their formulas.

</div>

## Dynamics

<div class="features" markdown>

- **[Mean squared displacement](msd.md)** How far the atoms wander, and the diffusion
  coefficient.
- **[Self Van Hove function](van-hove.md)** Whether all atoms move alike, or some jump
  while others stay.
- **[Lindemann index](lindemann.md)** A criterion of melting for clusters and
  nanoparticles.
- **[Atomic vibrations](atomic-vibrations.md)** How far each atom vibrates about its
  place.
- **[Velocity autocorrelation](velocity-autocorrelation.md)** The vibrational density of
  states, and diffusion.
- **[Dynamic structure factor](dynamic-structure-factor.md)** What neutrons and X-rays
  measure: phonons at a temperature, sound and relaxation in liquids and glasses.
- **[Spin structure factor](spin-structure-factor.md)** The spin waves of moving moments.
- **[Atomic temperature](temperature.md)** How hot the surroundings of each atom are.
- **[Center-of-mass drift](drift.md)** The drift of the whole system, taken away.

</div>

## Trajectories and statistics

<div class="features" markdown>

- **[Time averages](time-average.md)** The mean of any quantity over the frames.
- **[Time series](time-series.md)** One number from each frame.
- **[Difference between frames](frame-difference.md)** The change of a value of each atom
  since a reference frame.
- **[Frozen values](freeze.md)** The values of one frame carried to the others.
- **[Smoothed trajectories](smooth-trajectory.md)** The vibrations averaged out, the slow
  motion kept.
- **[Trajectory lines](trajectory-lines.md)** The path of each atom, to draw.
- **[Spatial binning](spatial-binning.md)** Profiles along the box, and maps over a plane.
- **[Histograms](histogram.md)** How the values of the atoms are spread.
- **[Reductions](reduce.md)** A mean, a sum, an extreme or another number of a column.

</div>

## Pictures, figures and fits

<div class="features" markdown>

- **[Rendering](visualization/rendering.md)** Ray-traced pictures of atoms, bonds,
  surfaces and dislocations.
- **[Coloring atoms](visualization/colors.md)** By the values of a column, by type, or one
  color for chosen atoms.
- **[Coordination polyhedra](visualization/polyhedra.md)** The octahedra and tetrahedra
  around chosen atoms.
- **[Movies](visualization/movies.md)** Pictures written as a movie, with FFmpeg.
- **[Plots](visualization/plots.md)** Figures of the results of MDAPY, as journals print
  them.
- **[Interpolation](fitting/interpolation.md)** Splines through values on a line or a
  grid.
- **[Curve fitting](fitting/curve-fitting.md)** Polynomials, surfaces and any function, by
  least squares.
- **[Equations of state](fitting/equation-of-state.md)** Volume, energy and bulk modulus
  from energies at volumes.

</div>

## How an analysis is used

Every analysis in MDAPY is used the same way: a class named after what it
computes takes the parameters, and its `compute` method takes a system and
returns a result.

```python
import mdapy as mp
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.identify import CommonNeighborAnalysis

system = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))

result = CommonNeighborAnalysis().compute(system)
result.counts()  # {'other': 0, 'fcc': 256, ...}
system = system.with_columns(result)  # adds the column cna_structure

nl = mp.NeighborList.build(system, 6.0)  # one search for several analyses
rdf = RadialDistributionFunction(cutoff=6.0).compute(system, neighbors=nl)
```

Structure identification is in `mdapy.identify`; every other analysis, the
space group among them, is in `mdapy.analysis`.

### Parameters

The constructor of an analysis takes its parameters and checks them, so a
wrong value fails before any computation. `compute` takes:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the atoms, with the columns the analysis needs, such as `element` or `velocities` |
| `neighbors` | `NeighborList` | `None` | a neighbor list of this system to use instead of a new search, for analyses that take one |
| `progress`, `cancel` | | `None` | progress reports and cancellation, as described in [Parallelism](../structures/parallelism.md#progress-and-cancellation) |

Analyses of a trajectory, such as the mean squared displacement and the
Lindemann index, take a sequence of systems, `frames`, instead of `system`. The
Voronoi analysis and the connected clusters take no neighbor list: they search as
far as each cell needs.

A neighbor list passed as `neighbors` must fit the system: the one it was
built for, or any with the same positions in the same box. An analysis of the neighbors within a cutoff needs a list with at
least that cutoff. An analysis of the k nearest neighbors of each atom takes
either a list of nearest neighbors or a list within a cutoff, with at least
k neighbors for every atom. The results are those of the analysis's own
search: for nearest neighbors exactly, for a cutoff up to the order in which
values are summed.

Without `neighbors`, most analyses within a cutoff count each atom's
neighbors as the search finds them, without storing the pairs, which keeps
the memory small for large systems. Pass a list when several analyses need
the same neighbors.

### Results

A result is an immutable object whose arrays are read-only; all derive from
`mdapy.core.Result`.

| Method | Returns |
|---|---|
| `columns()` | the per-atom values by column name; empty for results of a whole system, such as a radial distribution function |

`system.with_columns(result)` adds these columns to a system, for example
to write them to a file.

Structure identification returns a `StructureResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `structure` | (N,) int8 | the type of each atom, an index into `names`; its column is named after the method, as `cna_structure` |
| `names` | tuple of str | the name of each type, in lower case, such as `"fcc"`; type 0 is always `"other"` |
| `colors` | tuple of (3,) float64 | the default color of each type, from 0 to 1 |
| `counts()` | dict of str to int64 | the number of atoms of each type, by name |

### Errors

The constructors raise
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) for
invalid parameters. `compute` raises `InvalidParameter` for a neighbor list
that does not fit, as above;
[`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty) when
the system lacks a column the analysis needs; and
[`Cancelled`](../reference/api/utilities.md#mdapy.errors.Cancelled) when cancelled.

