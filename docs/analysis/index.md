# Analysis

This part answers questions about structures and trajectories, wherever they come from:
the frames of MDAPY's own runs, LAMMPS dumps, VASP outputs or any file MDAPY reads. An
analysis gives each atom a value, such as its crystal structure or its strain, or the
whole system one, such as a radial distribution function; [pictures](visualization/rendering.md)
draw the atoms colored by those values, and [figures](visualization/plots.md) plot the
rest.

**Start here:** lesson [2. Asking the atoms questions](../getting-started/learn/analyses.md),
then [Common neighbor analysis](cna.md) and the
[radial distribution function](rdf.md).

## Which analysis answers which question

The groups are those of the navigation.

| Question | Analysis |
|---|---|
| **Structure identification** | |
| which crystal structure surrounds each atom? | [CNA](cna.md), [PTM](ptm.md), [Ackland–Jones](ackland-jones.md): see [below](#which-structure-analysis) |
| how far is each atom from a perfect lattice? | [centro-symmetry](csp.md), [common neighbor parameter](cnp.md) |
| cubic or hexagonal diamond? which ice, or liquid water? | [diamond structure](diamond.md), [CHILL+](chill-plus.md) |
| where are the stacking faults and twin boundaries? | [planar faults](planar-faults.md) |
| which atoms belong to which grain, at what orientation? | [grain segmentation](grain-segmentation.md) |
| what is the space group of a crystal? | [space group](space-group.md) |
| **Local order** | |
| how are the neighbors spread in distance, number, angle and bond length? | [RDF](rdf.md), [coordination](coordination.md), [bond angles](bond-angles.md), [bond lengths](bond-lengths.md) |
| how far does order reach? | [spatial correlation](spatial-correlation.md), [bond-orientational correlation](bond-orientational-correlation.md) |
| solid or liquid, and which local symmetry? | [Steinhardt parameters](steinhardt.md), [entropy fingerprint](entropy.md) |
| is an alloy ordered at short range, and on which sublattices? | [Warren–Cowley](warren-cowley.md), [sublattice order](sublattice-order.md) |
| what is the volume and the shape of each atom's cell? | [Voronoi analysis](voronoi.md) |
| how are the icosahedra of a glass connected? | [connected clusters](voronoi-connections.md) |
| what rings does a network form? | [ring statistics](rings.md) |
| **Scattering and diffraction** | |
| what would X-rays, neutrons or electrons see? | [structure factor](structure-factor.md), [total scattering](total-scattering.md), [diffuse scattering](diffuse-scattering.md), [powder diffraction](powder-diffraction.md), [electron diffraction](electron-diffraction.md) |
| **Defects and deformation** | |
| where are the dislocations and what are their Burgers vectors? | [dislocation analysis](dislocations.md) |
| what does the core of a dislocation look like? | [dislocation cores](dislocation-cores.md) |
| where are the vacancies and interstitials? | [Wigner–Seitz analysis](wigner-seitz.md) |
| how far did each atom move, and how strained is its neighborhood? | [displacement](displacement.md), [atomic strain](atomic-strain.md), [elastic strain](elastic-strain.md) |
| **Clusters, surfaces and molecules** | |
| which atoms form connected clusters? | [cluster analysis](clusters.md) |
| where is the surface, and how large are the solid and its pores? | [surface mesh](surface-mesh.md), [isosurfaces](isosurface.md) |
| which molecules are there? | [chemical species](species.md) |
| **Dynamics** | |
| how fast do atoms diffuse, and when does a solid melt? | [mean squared displacement](msd.md), [Lindemann index](lindemann.md) |
| do all the atoms move alike, or do some jump while others stay? | [self Van Hove function](van-hove.md) |
| how do the atoms vibrate at a temperature, and what do inelastic neutrons and X-rays see? | [velocity autocorrelation](velocity-autocorrelation.md), [dynamic structure factor](dynamic-structure-factor.md) |
| what are the spin waves of moving moments at a temperature? | [spin structure factor](spin-structure-factor.md) |
| how far does each atom vibrate about its place? | [atomic vibrations](atomic-vibrations.md) |
| how hot is each region? | [atomic temperature](temperature.md), [center-of-mass drift](drift.md) |
| **Along a trajectory** | |
| a value averaged, followed or compared over the frames | [time averages](time-average.md), [time series](time-series.md), [differences](frame-difference.md), [frozen values](freeze.md), [smoothing](smooth-trajectory.md), [lines](trajectory-lines.md) |
| **Binning and statistics** | |
| a profile along the box, a histogram, a sum by group | [spatial binning](spatial-binning.md), [histograms](histogram.md), [reductions](reduce.md) |
| **Pictures** and **figures** | |
| a picture or a movie of the atoms, colored by a value | [rendering](visualization/rendering.md), [colors](visualization/colors.md), [polyhedra](visualization/polyhedra.md), [movies](visualization/movies.md) |
| a plot, an interpolation, a fit, an equation of state | [plots](visualization/plots.md), [interpolation](fitting/interpolation.md), [curve fitting](fitting/curve-fitting.md), [equations of state](fitting/equation-of-state.md) |

## Which structure analysis

| Analysis | Tells apart | Also gives | Use it for |
|---|---|---|---|
| [CNA](cna.md) | fcc, hcp, bcc, icosahedral, other | | metals: the default, and the fastest |
| [PTM](ptm.md) | fcc, hcp, bcc, icosahedral, simple cubic, cubic and hexagonal diamond, graphene | the orientation, the elastic strain and the chemical order of each atom | grains, strained crystals, ordered alloys |
| [Ackland–Jones](ackland-jones.md) | fcc, hcp, bcc, icosahedral, other | | crystals whose neighbors are too spread for CNA |
| [centro-symmetry](csp.md) | no types: a number per atom | | dislocation cores, faults and surfaces in fcc and bcc |
| [common neighbor parameter](cnp.md) | no types: a number per atom | | defects in any structure |
| [diamond structure](diamond.md) | cubic and hexagonal diamond and their neighbors | | silicon, germanium, carbon |
| [CHILL+](chill-plus.md) | hexagonal and cubic ice, clathrates, interfaces, liquid | | water |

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

