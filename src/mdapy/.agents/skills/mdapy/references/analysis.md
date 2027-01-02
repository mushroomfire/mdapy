# Analyses, trajectories and figures

Read this before identifying structures, averaging over a trajectory or plotting.

## Which structure analysis

- `CommonNeighborAnalysis()`: the default. Its cutoff adapts to each atom; leave
  `cutoff=None` unless a paper is to be repeated.
- `PolyhedralTemplateMatching()`: hot or strongly strained crystals, where CNA misses atoms;
  it also gives orientations and, with `ordering=True`, ordered alloys. It looks for fcc, hcp
  and bcc only: name others in `structures=`.
- `DiamondStructure()`: silicon, diamond, zincblende. CNA calls all their atoms "other".
- `PlanarFaults()`: tells intrinsic stacking faults, twins and hcp apart in fcc. Counting hcp
  atoms does not: an intrinsic fault holds two layers of them, a twin boundary one.
- `GrainTracking().compute(frames)` (`mdapy.analysis`): grains numbered through a trajectory,
  boundaries and events; a fixed `GrainSegmentation(threshold=)` must suit the last frame too.
- `SteinhardtParameters(solid=True)`: solid and liquid atoms.

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import CoordinationNumber, RadialDistributionFunction
from mdapy.build import build_crystal, random_alloy
from mdapy.identify import CommonNeighborAnalysis, PolyhedralTemplateMatching

crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(6, 6, 6))
alloy = random_alloy(crystal, {"Cu": 0.5, "Ni": 0.5}, seed=1)
rng = np.random.default_rng(0)
hot = alloy.with_columns(
    positions=alloy["positions"] + rng.normal(0, 0.15, (len(alloy), 3))
)

cna = CommonNeighborAnalysis().compute(hot)
cna.structure, cna.names  # (N,) int8 and what each number means
cna.counts()  # {"other": ..., "fcc": ..., "hcp": ..., "bcc": ..., "ico": ...}
ptm = PolyhedralTemplateMatching(rmsd_cutoff=0.15).compute(hot)
is_fcc = ptm.structure == ptm.names.index("fcc")  # a mask
hot = hot.with_columns(
    cna, ptm
)  # the columns cna_structure, ptm_structure, ptm_rmsd, ...
core = hot.filter(~is_fcc)

nl = mp.NeighborList.build(hot, 8.0)  # one search for several analyses
rdf = RadialDistributionFunction(8.0, bins=200).compute(hot, neighbors=nl)
rdf.r, rdf.g, rdf.pair("Cu", "Ni"), rdf.coordination
near = CoordinationNumber(cutoff=3.1).compute(hot, neighbors=nl)
```

A cutoff that counts nearest neighbors goes at the first minimum of g(r): look at the RDF
rather than guess it.

## Trajectories

```python
from mdapy.analysis import MeanSquaredDisplacement, TimeSeries
from mdapy.io import read_trajectory, write

walk = np.cumsum(rng.normal(scale=0.05, size=(40, 256, 3)), axis=0)
start = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
write(
    "run.dump",
    (start.with_columns(positions=start["positions"] + step) for step in walk),
)

with read_trajectory("run.dump") as trajectory:
    msd = MeanSquaredDisplacement().compute(trajectory)
    fcc = TimeSeries(
        lambda frame: CommonNeighborAnalysis().compute(frame).counts()["fcc"]
    ).compute(trajectory)

interval = 0.1  # ps between frames: the file does not know it, the user does
time = msd.lag * interval  # lag counts frames
slope = np.polyfit(time[2:20], msd.msd[2:20], 1)[0]  # where the curve is straight
diffusion = slope / 6 * 1e-8  # Å²/ps to m²/s
fcc.values  # one number for each frame
```

- The MSD follows atoms through the periodic faces by itself; do not unwrap before. It needs
  frames so close that no atom moves half the box between two of them, or image flags.
- Fit the MSD where it is linear, not at the first lags, nor at the last, which average over
  few origins. In a crystal without defects it is flat: there is no diffusion to report.
- `AtomicStrain`, `AtomicDisplacement` and `WignerSeitz` take the reference configuration
  first: `AtomicStrain(reference, cutoff).compute(system)`.
- `DislocationAnalysis("fcc")` gives `lines`, `lengths()` in Å by family, and `density` in
  1/Å²: times 1e20 for 1/m². It needs a crystal around the lines; grain boundaries are not
  dislocations and end up in the defect mesh.

## Pictures and figures

```python
from mdapy.visualization import plot, render

render(hot, "all.png", color=cna, legend=True)  # colors of the structures
render(hot, "defects.png", color=cna, atoms=~is_fcc)  # some atoms, by a mask
render(hot, "height.png", color="positions.z", width=600, height=600)
with plot.style():  # everything, saving too, inside the with
    fig, ax = plot.figure("single")
    plot.rdf(rdf, ax=ax, partial=True)
    plot.save(fig, "rdf", formats=("pdf", "png"))
```

Results have no `.plot()`: the function for a result is in `mdapy.visualization.plot`, such as
`plot.msd`, `plot.band_structure`, `plot.stacking_fault`; the list is
`analysis/visualization/plots.md`. Rendering needs no display.

## More analyses

Scattering, microscope images, atom probe: [experiments.md](experiments.md). Pictures, fitting:
[tools.md](tools.md). All run on the processor unless their page says otherwise.

- Structure (`mdapy.identify`): `AcklandJonesAnalysis`, `CentroSymmetryParameter`,
  `CommonNeighborParameter`, `ChillPlus` (ice, water). Pages `analysis/ackland-jones.md`,
  `analysis/csp.md`, `analysis/chill-plus.md`.
- Bonds, order, disorder: `BondAngleDistribution`, `BondLengthDistribution`,
  `BondOrientationalCorrelation`, `EntropyFingerprint`, `SublatticeOrder`, `SpaceGroup`,
  `RingStatistics`, `ChemicalSpecies`, `ClusterAnalysis` (`CrystalClusters`),
  `VoronoiConnections`. Pages `analysis/rings.md`, `analysis/species.md`,
  `analysis/space-group.md`, `analysis/clusters.md`.
- Surfaces, volumes: `SurfaceMesh` (`SurfaceRegions`), `TriangleMesh`, `isosurface`,
  `CoordinationPolyhedra`. Pages `analysis/surface-mesh.md`,
  `analysis/visualization/polyhedra.md`.
- Defects and strain: `ElasticStrain`, `NyeTensor`, `DifferentialDisplacement`, `disregistry`,
  `read_dislocations`; the lines of `DislocationAnalysis` are `DislocationLine`. Pages `analysis/elastic-strain.md`, `analysis/dislocation-cores.md`.
- Trajectories: `SelfVanHove`, `LindemannIndex`, `AtomicVibrations`,
  `VelocityAutocorrelation` (vibrational DOS), `TimeAverage`, `FrameDifference`,
  `AtomicTemperature`, `trajectory_lines`. Pages `analysis/van-hove.md`,
  `analysis/velocity-autocorrelation.md`, `analysis/time-average.md`.
- Columns: `SpatialBinning`, `SpatialCorrelation`, `Histogram`, `reduce` (pages
  `analysis/spatial-binning.md`, `analysis/histogram.md`); `OPERATIONS`, `REDUCTIONS`,
  `LATTICES` list the choices.
- A result is returned by its analysis, as `WignerSeitzResult` by `WignerSeitz`.
