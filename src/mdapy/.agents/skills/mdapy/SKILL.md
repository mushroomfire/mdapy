---
name: mdapy
description: >-
  Correct use of the Python package mdapy 2.x (MDAPY) for atomistic simulation in
  materials science: read and write LAMMPS, VASP, XYZ and CIF files; build crystals,
  alloys, polycrystals and dislocations; plane-wave and orbital-free DFT, real-time TDDFT;
  train and check machine-learned potentials; molecular dynamics, NEB and Monte Carlo with
  EAM, NEP, MIRAP, LAMMPS or other potentials; defects, elastic constants, phonons, heat
  transport, free energies, positron lifetimes; analyse structures and trajectories (CNA, PTM,
  RDF, dislocations); simulate microscope images and diffraction; render and plot. Use it whenever code imports mdapy or the user
  mentions MDAPY. The API of 2.x has nothing in common with 1.x, so code recalled from
  1.x does not run.
license: MPL-2.0
---

# MDAPY 2.x

MDAPY builds, simulates and analyses systems of atoms from Python: DFT (plane-wave,
orbital-free, real-time TDDFT), potentials, molecular dynamics, Monte Carlo, properties such
as positron lifetimes, and experiment images. This skill comes with the installed version. **Do not write `mdapy` calls from memory**: most of what was
published before 2.0 (`mp.System("file.dump")`, `system.cal_*`, `system.data`) is gone.

## The ideas everything rests on

- **A `System` is a table of atoms in a box.** `system["positions"]` is (N, 3) float64,
  `system["element"]` the elements, `system["positions.z"]` one component; `len(system)`,
  `system.box.matrix` (rows are the box vectors), `system.box.pbc`, `system.info` (global
  values), `system.table` (a polars DataFrame). There is no `x`, `y` or `z` column.
- **Nothing changes in place.** Systems, boxes, results and their arrays are read-only.
  `with_columns`, `with_box`, `with_info`, `filter`, `gather` and `sort` return a new
  system: keep it, `system = system.with_columns(...)`.
- **Selections are boolean masks**, (N,) bool: `mask = system.where("positions.z > 10")`
  or any NumPy comparison; `system.filter(mask)` keeps those atoms.
- **An analysis is a class**: `result = Analysis(parameters).compute(system)`. The result
  has named attributes; `system.with_columns(result)` adds its values per atom.
- **A calculator gives energies and forces**, and all have one interface, from EAM to DFT:
  `calculator.compute(system, ("energy", "forces", "virial"))`. It is an argument of what
  uses it, `minimize(system, calculator)`, never attached to the system.
- **Import from the modules**: `mdapy.io`, `build`, `transform`, `identify`, `analysis`,
  `calculators`, `simulation`, `properties.*`, `mlip`, `fitting`, `visualization`,
  `interop`. The top level has only `System`, `Box`, `Topology`, `NeighborList` and the
  threads.
- **Units**: Å, eV, ps, K, amu; velocity Å/ps, force eV/Å; stress and pressure **GPa**
  (not bar); stress is positive in tension, pressure in compression. `result.stress` and
  `result.virial` of a calculator are (3, 3) arrays; the `stress` column of `md.thermo` has
  six components, in the order xx yy zz yz xz xy. The time step is in **ps**: 1 fs is `0.001`.

## A whole script

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory, write
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.visualization import plot, render

potential = EAM.zhou(["Cu"])  # built in; EAM("Cu.eam.alloy") reads a file
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))  # 500 atoms
relaxed = minimize(crystal, potential, cell="full")  # cell=None keeps the box
assert relaxed.converged

with MolecularDynamics(relaxed.system, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)  # twice 300 K: half goes into the potential energy
    md.run(1000, ensemble="npt", temperature=300, pressure=0.0)  # equilibration
    start = md.system.info["timestep"]
    md.run(1000, ensemble="nvt", temperature=300, thermo=10, save_every=100)
    thermo, frames = md.thermo, md.frames  # polars DataFrame, list of System

production = thermo.filter(thermo["step"] >= start)
stress = np.stack(production["stress"].to_numpy())  # (M, 6) GPa
print(production["temperature"].mean(), stress.mean(axis=0))
write("run.dump", frames)

with read_trajectory("run.dump", elements=["Cu"]) as trajectory:
    last = trajectory[-1]
structure = CommonNeighborAnalysis().compute(last)
print(structure.counts())  # {"other": ..., "fcc": ..., ...}
last = last.with_columns(structure)  # the column cna_structure, integers
faulted = last.filter(structure.structure != structure.names.index("fcc"))

rdf = RadialDistributionFunction(8.0, bins=200).compute(last)  # rdf.r, rdf.g
with plot.style():
    fig, ax = plot.figure()
    plot.rdf(rdf, ax=ax)
    plot.save(fig, "rdf", formats=("png",))
render(last, "atoms.png", color=structure, legend=True)
```

## Task, function, page

Pages are paths in the documentation; [how to open them](#look-it-up). For a kind of task
marked with a file, read that file first: it holds what goes wrong there.

| Task | Function | Page |
|---|---|---|
| **Structures** ([references/structures.md](references/structures.md)) | | |
| read, write a file | `mdapy.io.read`, `mdapy.io.write` | `structures/io.md` |
| many frames | `mdapy.io.read_trajectory` | `structures/trajectory.md` |
| crystal, any orientation | `mdapy.build.build_crystal` | `structures/build/crystals.md` |
| random alloy, SQS | `mdapy.build.random_alloy`, `mdapy.build.sqs_alloy` | `structures/build/alloys.md` |
| polycrystal, twins | `mdapy.build.build_polycrystal` | `structures/build/polycrystals.md` |
| dislocation | `mdapy.build.insert_dislocation`, `mdapy.build.dislocation_quadrupole` | `structures/build/dislocations.md` |
| vacancies, slab | `mdapy.build.add_vacancies`, `mdapy.build.add_vacuum` | `structures/build/defects.md` |
| supercell, wrap, cut | `mdapy.transform.replicate`, `mdapy.transform.wrap`, `mdapy.transform.slice` | `structures/build/transform.md` |
| ASE, pymatgen, OVITO | `mdapy.interop.to_ase`, `mdapy.interop.from_ase` | `structures/interop/ase.md` |
| **DFT**, on a GPU ([references/dft.md](references/dft.md), [references/electrons.md](references/electrons.md)) | | |
| energy, forces, stress | `mdapy.calculators.DFT` | `dft/dft.md` |
| bands, density of states | `mdapy.properties.electronic.electronic_structure` | `dft/electronic-structure.md` |
| orbital-free (processor too); laser pulse | `mdapy.calculators.OrbitalFreeDFT`, `mdapy.properties.electronic.laser_excitation` | `dft/orbital-free.md` |
| **Machine-learned potentials** ([references/mlip.md](references/mlip.md)) | | |
| use one | `mdapy.calculators.MIRAP`, `mdapy.calculators.NEP` | `simulation/potentials/mirap.md` |
| make, check frames | `mdapy.mlip.perturb`, `mdapy.mlip.check_frames` | `mlip/index.md` |
| train; test | `mdapy.mlip.train_mirap`, `mdapy.mlip.predict` | `mlip/training.md` |
| **Simulation** ([references/simulation.md](references/simulation.md)) | | |
| choose a potential | `mdapy.calculators` | `simulation/potentials/calculators.md` |
| relax atoms, box | `mdapy.simulation.minimize` | `simulation/minimize.md` |
| molecular dynamics | `mdapy.simulation.MolecularDynamics` | `simulation/running.md` |
| tension, shear | `mdapy.simulation.controls.Deform` | `simulation/deformation.md` |
| hold, push, indent | `mdapy.simulation.controls` | `simulation/controls.md` |
| migration barrier | `mdapy.simulation.neb` | `simulation/neb.md` |
| swaps, events, kinetic Monte Carlo, tempering ([references/monte-carlo.md](references/monte-carlo.md)) | `mdapy.simulation.monte_carlo`, `mdapy.simulation.ParallelTempering` | `simulation/monte-carlo.md` |
| **Properties** ([references/properties.md](references/properties.md)) | | |
| vacancy, surface, stacking fault | `mdapy.properties.defects.vacancy_formation_energy`, `mdapy.properties.defects.surface_energy`, `mdapy.properties.defects.stacking_fault_energy` | `properties/defect-energies.md` |
| elastic constants at 0 K, at T | `mdapy.properties.elastic.elastic_constants`, `mdapy.properties.elastic.md_elastic_constants` | `properties/elastic-constants.md` |
| equation of state | `mdapy.fitting.fit_eos` | `analysis/fitting/equation-of-state.md` |
| phonons | `mdapy.properties.phonons.phonons` | `properties/phonons.md` |
| spin waves | `mdapy.properties.magnetism.spin_waves` | `properties/spin-waves.md` |
| thermal expansion | `mdapy.properties.thermodynamics.quasi_harmonic` | `properties/quasi-harmonic.md` |
| melting point; free energy | `mdapy.properties.thermodynamics.melting_point`, `mdapy.properties.thermodynamics.free_energy` | `properties/melting-point.md` |
| thermal conductivity | `mdapy.properties.transport.thermal_conductivity`, `mdapy.properties.transport.green_kubo` | `properties/index.md` |
| viscosity of a liquid | `mdapy.properties.transport.viscosity` | `properties/viscosity.md` |
| anharmonic phonons, line shapes ([references/phonons.md](references/phonons.md)) | `mdapy.properties.phonons` | `properties/phonon-line-shapes.md` |
| **Experiment images** ([references/experiments.md](references/experiments.md)) | | |
| TEM, diffraction; positrons | `mdapy.analysis.microscopy`, `mdapy.analysis.PowderDiffraction`, `mdapy.properties.defects.positron_lifetime` | `analysis/electron-microscopy.md` |
| atom probe, its files | `mdapy.analysis.atom_probe` | `analysis/atom-probe.md` |
| **Analysis** ([references/analysis.md](references/analysis.md)) | | |
| fcc, bcc, hcp atoms | `mdapy.identify.CommonNeighborAnalysis` | `analysis/cna.md` |
| the same in hot crystals | `mdapy.identify.PolyhedralTemplateMatching` | `analysis/ptm.md` |
| grains; stacking faults | `mdapy.identify.GrainSegmentation`, `mdapy.identify.PlanarFaults` | `analysis/grain-segmentation.md` |
| dislocation lines | `mdapy.analysis.DislocationAnalysis` | `analysis/dislocations.md` |
| g(r); S(q) | `mdapy.analysis.RadialDistributionFunction`, `mdapy.analysis.StructureFactor` | `analysis/rdf.md` |
| diffusion | `mdapy.analysis.MeanSquaredDisplacement` | `analysis/msd.md` |
| Voronoi volumes | `mdapy.analysis.VoronoiAnalysis` | `analysis/voronoi.md` |
| short-range order | `mdapy.analysis.WarrenCowley` | `analysis/warren-cowley.md` |
| atomic strain; vacancies of a cascade | `mdapy.analysis.AtomicStrain`, `mdapy.analysis.WignerSeitz` | `analysis/atomic-strain.md` |
| some 50 more | | `analysis/index.md` |
| picture; figure | `mdapy.visualization.render`, `mdapy.visualization.plot` | `analysis/visualization/plots.md` |
| fit, movies, ASE, errors ([references/tools.md](references/tools.md)) | `mdapy.fitting`, `mdapy.interop` | `analysis/fitting/curve-fitting.md` |

If a function above does the task, use it rather than writing the loop yourself: it
handles periodic images, relaxation and units.

## Mistakes to expect

**Calls from 1.x.** All of these fail:

| 1.x | 2.x |
|---|---|
| `mp.System("a.dump")` | `read("a.dump")` |
| `mp.System(pos=x, box=10)` | `mp.System(x, mp.Box(10.0), elements="Cu")` |
| `mp.build_crystal("Cu", "fcc", 3.6, nx=5, ny=5, nz=5)` | `build_crystal("fcc", 3.6, elements="Cu", repeat=(5, 5, 5))` |
| `system.data`, `system.N`, `system.pos` | `system.table`, `len(system)`, `system["positions"]` |
| `system.cal_common_neighbor_analysis()` and every `cal_*` | `CommonNeighborAnalysis().compute(system)` |
| `rc=`, `nbin=` | `cutoff=`, `bins=` |
| `system.build_neighbor(5.0)` | `nl = mp.NeighborList.build(system, 5.0)`, then `compute(system, neighbors=nl)` |
| `system.calc = potential; system.get_force()` | `potential.compute(system, ("forces",)).forces` |
| `system.write_dump("a.dump")` | `write("a.dump", system)` |

The full list is the page `getting-started/from-1x.md`.

**What runs and gives a wrong answer:**

- `build_crystal` without `elements=`, and a LAMMPS file with types only, have no
  elements a potential knows: `read("a.dump", elements=["Cu", "Ni"])` names types 1, 2.
- Dynamics without `md.velocities(...)` starts at 0 K, and the default Nosé–Hoover
  thermostat only rescales velocities, so a relaxed crystal stays near 0 K for many
  picoseconds.
- `minimize` that runs out of steps does not raise: check `.converged`.
- `with_columns` of a result of the whole system, such as an RDF, adds nothing: use the
  attributes of the result.
- `md.thermo` and `md.frames` go on through all runs of one `MolecularDynamics`: leave
  out the equilibration before averaging.
- Structure types are integers, not names: `result.names.index("fcc")`.

**What needs physical judgement.** A script that runs is not yet a result. Before
reporting a number:

- **The potential** must be made for the elements and for the property. `EAM.zhou` serves
  examples: it was not fitted to alloys, and energies of defects in fcc metals drift with size. Compute the lattice constant and an
  elastic constant or energy with it and compare with a reference; name the potential.
- **Relax first**: elastic constants, phonons and defect energies are of the crystal as
  given. Use the lattice constant of the potential, not that of experiment.
- **Size**: repeat with a larger cell (a thicker slab, more layers from fault to fault)
  until the result stops changing, and say how much it still changes.
- **Dynamics**: a time step of 0.001 to 0.002 ps for metals, 0.0005 or less with
  hydrogen; check that the energy is conserved in `"nve"`. Equilibrate; average over
  blocks or seeds and give the error. Strain rates are ten or more orders of magnitude
  above those of a laboratory: state them.
- **DFT**: the default `kspacing` and smearing are a start only. Converge `encut` and `kspacing` for
  the quantity itself; see [references/dft.md](references/dft.md).

## Look it up

1. The docstring gives every parameter with type, unit and default, offline:
   `python -c "from mdapy.simulation import minimize; help(minimize)"`. The names of a
   module: `python -c "import mdapy.analysis as m; print(m.__all__)"`.
2. The page gives the method, runnable examples, results and errors. Take `PAGE` from the
   table and the tag from `mdapy.__version__`:
   `https://raw.githubusercontent.com/mushroomfire/mdapy/vVERSION/docs/PAGE`. A version
   that is not released yet has no tag and answers 404: put `master` in place of `vVERSION`,
   `https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/PAGE`. On the site the same page is, for
   example, `https://mushroomfire.github.io/mdapy/latest/analysis/rdf/`; keep `latest/`.
3. All pages, one line each: `https://mushroomfire.github.io/mdapy/latest/llms.txt`.
   For a pre-release (`a`, `b` or `rc` in the version) put `dev/` in place of `latest/`.
   Whole studies: `examples/index.md`. Common calls on one page:
   `getting-started/learn/cheat-sheet.md`. Units: `reference/units.md`.

An `mdapy.errors.InvalidParameter` says what was wrong with which argument: read it
before trying another call.
