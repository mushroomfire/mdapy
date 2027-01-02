---
hide:
  - toc
---

# Analysis

An analysis answers a question about a structure or a trajectory. The atoms can come from
anywhere: a run of MDAPY, a LAMMPS dump, a VASP output or any other file that MDAPY reads.
Some analyses compute a value for each atom, such as its crystal structure or its strain.
Others compute one result for the whole system, such as a radial distribution function.

**Start here:** Lesson [2. Asking the atoms
questions](../getting-started/learn/analyses.md) introduces the analyses. Then read
[Common neighbor analysis](cna.md) and the [radial distribution function](rdf.md). Nearly
all analyses are [used in the same way](#how-an-analysis-is-used).

<div class="grid cards overview" markdown>

-   [![A copper polycrystal: fcc grains in blue, and the atoms of their boundaries alone](images/cna.png)](#structure-identification)

    **[Structure identification](#structure-identification)**

    Which crystal structure surrounds each atom? Where are the grains, twins and faults?

-   [![The Voronoi cells of an fcc atom, of a bcc atom and of atoms packed at random](images/voronoi.png)](#neighbors-and-their-shapes)

    **[Neighbors and their shapes](#neighbors-and-their-shapes)**

    How many neighbors does an atom have, how far away and at which angles? Which cells and rings do they form?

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

-   [![The dynamic structure factor of aluminum, bright along its phonon bands](images/dynamic-structure-factor.png)](#dynamics)

    **[Dynamics](#dynamics)**

    How do the atoms diffuse and vibrate, and when does a solid melt?

-   [![The paths of atoms through a periodic box](images/trajectory-lines.png)](#trajectories-and-statistics)

    **[Trajectories and statistics](#trajectories-and-statistics)**

    Average over the frames, follow a value in time, draw profiles along the box and histograms.

-   [![Strontium titanate with the octahedra of oxygen around titanium](visualization/images/polyhedra.png)](#pictures-figures-and-fits)

    **[Pictures, figures and fits](#pictures-figures-and-fits)**

    Render pictures and movies, plot results, interpolate, and fit curves.

</div>

## Structure identification

<div class="features" markdown>

- **[Common neighbor analysis](cna.md)** Tells fcc, hcp, bcc and icosahedral atoms apart.
  It is the default for metals.
- **[Polyhedral template matching](ptm.md)** Recognizes eight structures. It also computes
  the orientation, the elastic deformation and the chemical order of each atom.
- **[Ackland–Jones analysis](ackland-jones.md)** Tells fcc, hcp, bcc and icosahedral atoms
  apart by the angles between bonds.
- **[Centro-symmetry parameter](csp.md)** Measures how far the neighbors of each atom are
  from opposite pairs. It is zero in perfect fcc and bcc.
- **[Common neighbor parameter](cnp.md)** Shows defects and surfaces, where it is large.
  It is zero in perfect fcc, bcc and diamond, and defined for any structure.
- **[Diamond structure](diamond.md)** Tells cubic from hexagonal diamond in silicon,
  germanium and carbon.
- **[CHILL+](chill-plus.md)** Tells hexagonal ice, cubic ice, clathrate hydrates and their
  interfaces from liquid water.
- **[Planar faults](planar-faults.md)** Finds the stacking faults and coherent twin
  boundaries of fcc crystals and their areas.
- **[Grain segmentation](grain-segmentation.md)** Finds the grains of a polycrystal, their
  sizes and their orientations.
- **[Grain tracking](grain-tracking.md)** Follows the grains of a polycrystal through a
  trajectory, with their boundaries and what happens to them.
- **[Space group](space-group.md)** Finds the space group of a crystal and its symmetry
  operations.

</div>

??? note "Which structure analysis to use"

    | Analysis | Tells apart | Also gives | Use it for |
    |---|---|---|---|
    | [CNA](cna.md) | fcc, hcp, bcc, icosahedral, other | | metals; the default, and the fastest of the first three |
    | [PTM](ptm.md) | fcc, hcp, bcc, icosahedral, simple cubic, cubic and hexagonal diamond, graphene | the orientation, the elastic strain and the chemical order of each atom | grains, strained crystals, ordered alloys |
    | [Ackland–Jones](ackland-jones.md) | fcc, hcp, bcc, icosahedral, other | | comparing with work that used it |
    | [centro-symmetry](csp.md) | no types: a number per atom | | dislocation cores, faults and surfaces in fcc and bcc |
    | [common neighbor parameter](cnp.md) | no types: a number per atom | | defects in any structure |
    | [diamond structure](diamond.md) | cubic and hexagonal diamond and their neighbors | | silicon, germanium, carbon |
    | [CHILL+](chill-plus.md) | hexagonal and cubic ice, clathrates, interfaces, liquid | | water |

## Neighbors and their shapes

<div class="features" markdown>

- **[Radial distribution function](rdf.md)** Computes g(r), in total and for each pair of
  elements.
- **[Coordination number](coordination.md)** Counts the neighbors of each atom within a
  cutoff, in total and by element.
- **[Bond angle distribution](bond-angles.md)** Counts the angles between bonds for each
  triplet of elements.
- **[Bond length distribution](bond-lengths.md)** Counts the lengths of the bonds of a
  topology for each pair of elements.
- **[Voronoi analysis](voronoi.md)** Builds the cell of each atom and computes its volume,
  its faces and its index.
- **[Connected clusters](voronoi-connections.md)** Shows how the icosahedra or other
  clusters of a glass are connected: by a vertex, an edge, a face, or through each other.
- **[Ring statistics](rings.md)** Counts the rings of a network, such as silica, carbon or
  ice.

</div>

## Order and disorder

<div class="features" markdown>

- **[Steinhardt parameters](steinhardt.md)** Measure the bond-orientational order and tell
  solid-like from liquid-like atoms.
- **[Entropy fingerprint](entropy.md)** Measures the order around each atom without a
  reference structure.
- **[Spatial correlation function](spatial-correlation.md)** Shows how a property at one
  place is related to a property at a distance.
- **[Bond-orientational correlation](bond-orientational-correlation.md)** Shows how far
  crystalline order reaches.
- **[Warren–Cowley parameters](warren-cowley.md)** Measure the chemical short-range order
  of an alloy.
- **[Sublattice order](sublattice-order.md)** Measures the long-range B2 order of a bcc
  crystal.

</div>

## Scattering and diffraction

<div class="features" markdown>

- **[Structure factor](structure-factor.md)** Computes S(q), in total and for each pair of
  elements.
- **[Total scattering](total-scattering.md)** Computes S(q) and G(r) as an X-ray or
  neutron experiment measures them.
- **[Diffuse scattering](diffuse-scattering.md)** Computes the intensity between and
  around the Bragg peaks.
- **[Powder diffraction](powder-diffraction.md)** Computes the X-ray or neutron powder
  pattern.
- **[X-ray detector images](xray-detector.md)** Computes what a flat detector records in an
  X-ray beam: Laue spots, powder rings and the streaks of faults.
- **[EXAFS](exafs.md)** Computes the fine structure above an X-ray absorption edge, which shows the
  neighbors of one element.
- **[Electron diffraction](electron-diffraction.md)** Computes the selected area pattern
  along a zone axis.
- **[Transmission electron microscopy](electron-microscopy.md)** Computes high-resolution
  images and diffraction patterns with multiple scattering.
- **[Scanning transmission electron microscopy](scanning-microscopy.md)** Computes HAADF, ABF
  and phase images of a focused probe, and 4D-STEM data.
- **[Diffraction contrast](diffraction-contrast.md)** Computes bright-field, dark-field and
  weak-beam images of dislocations, loops and faults in samples of millions of atoms.
- **[Atom probe tomography](atom-probe.md)** Evaporates a tip atom by atom, computes the
  hits on the detector, and reconstructs the volume from simulated or measured hits.

</div>

## Defects and deformation

<div class="features" markdown>

- **[Dislocation analysis](dislocations.md)** Finds dislocation lines, their Burgers
  vectors and their junctions.
- **[Dislocation cores](dislocation-cores.md)** Computes the differential displacements,
  the Nye tensor and the disregistry of a core.
- **[Wigner–Seitz analysis](wigner-seitz.md)** Finds vacancies and interstitials by
  comparing with a reference lattice.
- **[Atomic displacement](displacement.md)** Computes how far each atom moved from a
  reference.
- **[Atomic strain](atomic-strain.md)** Computes the shear and volumetric strain of each
  atom relative to a reference.
- **[Elastic strain](elastic-strain.md)** Computes the strain of the lattice at each atom
  without a reference configuration.

</div>

## Clusters, surfaces and molecules

<div class="features" markdown>

- **[Cluster analysis](clusters.md)** Finds the groups of atoms that are joined by bonds.
- **[Surface mesh](surface-mesh.md)** Builds the surface of a solid and measures its
  volume and its pores.
- **[Isosurfaces and voxels](isosurface.md)** Find the surface where a field on a grid
  crosses a level.
- **[Chemical species](species.md)** Finds the molecules of a system and their formulas.

</div>

## Dynamics

<div class="features" markdown>

- **[Mean squared displacement](msd.md)** Shows how far the atoms move over time and gives
  the diffusion coefficient.
- **[Self Van Hove function](van-hove.md)** Shows whether all atoms move alike, or some
  jump while others stay.
- **[Lindemann index](lindemann.md)** Tells whether a cluster or a nanoparticle has
  melted.
- **[Atomic vibrations](atomic-vibrations.md)** Computes how far each atom vibrates about
  its mean position.
- **[Velocity autocorrelation](velocity-autocorrelation.md)** Gives the vibrational
  density of states and the diffusion coefficient.
- **[Dynamic structure factor](dynamic-structure-factor.md)** Computes what neutrons and
  X-rays measure: phonons at a temperature, and sound and relaxation in liquids and
  glasses.
- **[Spin structure factor](spin-structure-factor.md)** Shows the spin waves of moving
  moments.
- **[Atomic temperature](temperature.md)** Computes the temperature of the surroundings of
  each atom.
- **[Center-of-mass drift](drift.md)** Removes the drift of the whole system.

</div>

## Trajectories and statistics

<div class="features" markdown>

- **[Time averages](time-average.md)** Compute the mean of any quantity over the frames.
- **[Time series](time-series.md)** Collect one number from each frame.
- **[Difference between frames](frame-difference.md)** Computes how a value of each atom
  has changed since a reference frame.
- **[Frozen values](freeze.md)** Carry the values of one frame to the other frames.
- **[Smoothed trajectories](smooth-trajectory.md)** Average out the vibrations and keep
  the slow motion.
- **[Trajectory lines](trajectory-lines.md)** Follow the path of each atom, ready to draw.
- **[Spatial binning](spatial-binning.md)** Computes profiles along the box and maps over
  a plane.
- **[Histograms](histogram.md)** Show how the values of the atoms are distributed.
- **[Reductions](reduce.md)** Turn a column into one number, such as its mean, sum or
  maximum.

</div>

## Pictures, figures and fits

<div class="features" markdown>

- **[Rendering](visualization/rendering.md)** Draws ray-traced pictures of atoms, bonds,
  surfaces and dislocations.
- **[Coloring atoms](visualization/colors.md)** Colors atoms by the values of a column or
  by type, or gives chosen atoms one color.
- **[Coordination polyhedra](visualization/polyhedra.md)** Draws the octahedra and
  tetrahedra around chosen atoms.
- **[Movies](visualization/movies.md)** Writes a series of pictures as a movie, with
  FFmpeg.
- **[Vibrations and magnetic structures](visualization/vibrations-and-moments.md)** Draws how
  the atoms move in a phonon and how magnetic moments are ordered, as pictures and movies.
- **[Plots](visualization/plots.md)** Draws figures of results in the style of journals.
- **[Interpolation](fitting/interpolation.md)** Puts splines through values on a line or a
  grid.
- **[Curve fitting](fitting/curve-fitting.md)** Fits polynomials, surfaces and any other
  function by least squares.
- **[Equations of state](fitting/equation-of-state.md)** Computes the equilibrium volume,
  the energy and the bulk modulus from energies at several volumes.

</div>

## How an analysis is used

Nearly every analysis in MDAPY is a class named after what it computes. You give the
parameters when you create it, and then call its `compute` method with a system. The
method returns a result:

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

Structure identification is in `mdapy.identify`. All other analyses, including the space
group, are in `mdapy.analysis`. A few of them are functions that you call directly, such
as `isosurface` and `reduce`.

### Parameters

You give the parameters of an analysis to its constructor, which checks them at once. A
wrong value therefore fails before any computation starts.

The arguments of `compute` are the same for most analyses:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the atoms, with the columns that the analysis needs, such as `element` or `velocities` |
| `neighbors` | `NeighborList` | `None` | a neighbor list of this system, used instead of a new search |
| `progress`, `cancel` | | `None` | report the progress and stop the computation, as described in [Parallelism](../structures/parallelism.md#progress-and-cancellation) |

All of them except `system` are keyword-only. Not every analysis accepts all of them: the
Voronoi analysis, for example, has no `neighbors`, because it searches as far as each cell
needs, and quick analyses have no `progress` and `cancel`. Analyses of a trajectory, such
as the mean squared displacement and the Lindemann index, take a sequence of systems,
`frames`, instead of `system`. The page of each analysis shows its arguments.

**When to pass a neighbor list.** Pass one when several analyses need the same neighbors,
so that MDAPY searches only once. Without it, most analyses within a cutoff count the
neighbors of each atom as the search finds them and do not store the pairs. This keeps the
memory small for large systems.

**Which list fits.** The list must belong to the system: it was built for this system, or
for one with the same positions in the same box. It must also contain enough neighbors:

- An analysis of the neighbors within a cutoff needs a list with at least that cutoff.
- An analysis of the k nearest neighbors needs at least k neighbors for every atom. It
  accepts a list of nearest neighbors or a list within a cutoff.

The results are the same as with the analysis's own search. For nearest neighbors they are
exactly equal. For a cutoff they are equal up to rounding, because the values may be
summed in another order.

### Results

A result is an immutable object: you cannot change its attributes, and its arrays are
read-only. All results derive from `mdapy.core.Result` and have one method in common:

| Method | Returns |
|---|---|
| `columns()` | the values of the atoms by column name; empty when the result describes the whole system, as a radial distribution function does |

`system.with_columns(result)` returns the system with these columns added, for example to
write them to a file.

The analyses that sort atoms into structures return a `StructureResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `structure` | (N,) int8 | the type of each atom, an index into `names`; its column is named after the method, such as `cna_structure` |
| `names` | tuple of str | the name of each type, in lower case, such as `"fcc"`; type 0 is always `"other"` |
| `colors` | tuple of (3,) float64 | the default color of each type, from 0 to 1 |
| `counts()` | dict of str to int64 | the number of atoms of each type, by name |

### Errors

The constructors raise
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) for
invalid parameters. `compute` raises:

- `InvalidParameter` when the neighbor list does not fit, as described above;
- [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty) when the
  system lacks a column that the analysis needs;
- [`Cancelled`](../reference/api/utilities.md#mdapy.errors.Cancelled) when you cancel the
  computation.
