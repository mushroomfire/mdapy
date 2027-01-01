# Cheat sheet

This page collects the calls of the lessons, and the most used calls of the other parts
from [Compute with DFT](#compute-with-dft) on. Each section links the pages that explain
more. All of them assume these two imports:

<!-- skip-test -->
```python
import numpy as np
import mdapy as mp
```

The other names come from the modules in [the table at the
end](#where-each-thing-is-imported-from).

## Get a system

| I want | Write |
|---|---|
| a file | `system = read("file.data")` |
| a crystal | `build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))` |
| a crystal along chosen directions | `build_crystal("fcc", 3.615, elements="Cu", orientation=[[1, 1, 1], [-1, 1, 0], [-1, -1, 2]])` |
| a polycrystal | `build_polycrystal(crystal, mp.Box(100.0), 8, seed=1)` |
| an alloy | `random_alloy(crystal, {"Cu": 0.5, "Ni": 0.5}, seed=1)` |
| vacancies | `add_vacancies(crystal, 10, seed=1)` |
| copies of it side by side | `replicate(crystal, (2, 2, 1))` |
| the same crystal in a box with right angles | `orthogonal_cell(crystal)` |
| atoms of my own | `mp.System(positions, mp.Box(20.0), elements="Cu")` |
| to see what it contains | `print(system)` |

## Read it

| I want | Write |
|---|---|
| a column | `system["positions"]`, `system["element"]` |
| a component | `system["positions.z"]` |
| an expression | `system["positions.x**2 + positions.y**2"]` |
| the number of atoms | `len(system)` |
| the box | `system.box.matrix`, `system.box.volume`, `system.box.pbc` |
| global values | `system.info["timestep"]` |
| anything else | `system.table`, a polars DataFrame |

## Change it

A system never changes. Each of these calls returns a new one:

| I want | Write |
|---|---|
| a new or changed column | `system.with_columns(charge=values)` |
| the columns of an analysis | `system.with_columns(result)`; their names are fixed, such as `cna_structure` |
| the same analysis twice, under names of my own | `system.with_columns(near=first, far=second)` |
| to move atoms | `system.with_columns(positions=new_positions)` |
| another box | `system.with_box(matrix, scale_positions=True)` |
| global values | `system.with_info(energy=-3.54)` |
| some atoms, by condition | `system.filter("positions.z > 10", element="Cu")` |
| some atoms, by index | `system.gather(indices)` |
| the atoms in another order | `system.sort("id")` |
| to drop columns | `system.drop("velocities")` |

## Ask it

Every analysis has the same three steps:

<!-- skip-test -->
```python
# Analysis: any analysis, such as CoordinationNumber; parameters: its parameters
result = Analysis(parameters).compute(system)
system = system.with_columns(result)  # per-atom values, as columns
```

| I want | Write |
|---|---|
| the structure of each atom | `CommonNeighborAnalysis()`, `PolyhedralTemplateMatching()` |
| the number of atoms of each structure | `result.counts()` |
| the number of neighbors | `CoordinationNumber(cutoff=3.0)` |
| the radial distribution | `RadialDistributionFunction(cutoff=8.0)`, then `result.r`, `result.g` |
| the dislocations | `DislocationAnalysis("fcc")`, then `result.lines`, `result.density` |
| a file of the dislocations for OVITO | `result.write("lines.ca")`; `read_dislocations("lines.ca")` reads it back |
| one list for several analyses | `nl = mp.NeighborList.build(system, 5.0)`, then `compute(system, neighbors=nl)` |

## Compute energies

| I want | Write |
|---|---|
| a potential | `EAM.zhou(["Cu"])` or `EAM("Cu.eam.alloy")` |
| a machine-learned potential | `MIRAP("mirap-m-omat.txt.xz")`, a universal model, or `MIRAP("mirap.txt")` of your own |
| a potential on the GPU | `EAM.zhou(["Cu"], device="cuda")`, `MIRAP("mirap.txt", device="cuda")` |
| the DFT | `DFT(500.0, kspacing=0.2)`, on a GPU |
| a potential of LAMMPS | `LAMMPS("pair_style eam/alloy\npair_coeff * * Cu.eam.alloy Cu", elements=["Cu"])` |
| energy and forces | `potential.compute(system, ("energy", "forces"))` |
| to relax the atoms | `minimize(system, potential)`, then `result.system` |
| to relax the box as well | `minimize(system, potential, cell="full")` |

## Follow a trajectory

| I want | Write |
|---|---|
| to open a file | `with read_trajectory("dump.*.lammpstrj") as trajectory:` |
| a frame, or some frames | `trajectory[0]`, `trajectory[::10]` |
| to apply a function to each frame | `trajectory.map(function)` |
| one number per frame | `TimeSeries(function).compute(trajectory)` |
| to write them | `write("out.xyz", trajectory.map(function))` |

## Show and save it

| I want | Write |
|---|---|
| a file | `write("out.xyz", system)` |
| a picture | `render(system, "picture.png")` |
| colors by a column | `render(system, "picture.png", color="coordination")` |
| colors by structure | `render(system, "picture.png", color=result)` |
| what the colors mean | `render(system, "picture.png", color=result, legend=True)` |
| some atoms only | `render(system, "picture.png", atoms=system["positions.x"] < 20)` |
| a picture traced on the GPU | `render(system, "picture.png", device="gpu")` |
| a figure | `with plot.style(): fig, ax = plot.figure("single")` |
| to save a figure | `plot.save(fig, "figure")` |

## Simulate

Molecular dynamics runs with any calculator. MDAPY runs it on the CPU, or on the GPU if
the potential is there. With a `LAMMPS` calculator, LAMMPS runs it. The same is true for
most properties that use molecular dynamics.

Some controls and methods run only in MDAPY, as the line "Runs on" at the top of their
pages says. The heat flux of `green_kubo` and `hnemd` needs EAM, a pair potential, MIRAP
with at most one message layer, NEP, Stillinger–Weber or Tersoff. `green_kubo` also runs
in LAMMPS with a `LAMMPS` calculator, but `hnemd` does not.

See [Molecular dynamics](../../simulation/running.md),
[Controls](../../simulation/controls.md), [Deformation](../../simulation/deformation.md),
[Defect energies](../../properties/defect-energies.md), [Melting
point](../../properties/melting-point.md) and [Free
energy](../../properties/free-energy.md).

| I want | Write |
|---|---|
| molecular dynamics | `with MolecularDynamics(system, potential, timestep=0.002) as md:` |
| to start it at a temperature | `md.velocities(600, seed=1)` |
| to run it | `md.run(10000, ensemble="npt", temperature=300, pressure=0.0, save_every=500)` |
| its results | `md.thermo`, `md.frames`, `md.system` |
| the stress over time | `np.stack(md.thermo["stress"].to_numpy())`, in GPa and in the order xx yy zz yz xz xy |
| to stretch the box, 2 % per ps along x | `md.run(5000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso", controls=[Deform(xx=0.02)])` |
| to hold atoms, or move them at a velocity | `controls=[Hold(bottom), Move(top, (0.2, 0.0, 0.0))]`, each group a boolean mask, the velocity in Å/ps |
| the energy of a vacancy | `vacancy_formation_energy(crystal, potential).energy` |
| the lifetime of a positron | `positron_lifetime(system).lifetime`, in ps |
| the energy of a self-interstitial | `interstitial_formation_energy(crystal, potential, dumbbell=(1, 0, 0)).energy` |
| the energy of a surface | `surface_energy(crystal, potential).energy` |
| the melting point | `melting_point(crystal, potential, 1000.0).temperature` |
| the Hugoniot of a shock | `shock_hugoniot(crystal, (e0, v0, p0), temperatures, runs)` |
| free energies | `free_energy(crystal, potential, temperatures)` |

## Properties

Compute these for a relaxed crystal,
`relaxed = minimize(crystal, potential, cell="full").system`, or for its primitive cell,
`cell = primitive_cell(relaxed)`.

See [Elastic constants](../../properties/elastic-constants.md),
[Phonons](../../properties/phonons.md), [Force
constants](../../properties/force-constants.md), [Quasi-harmonic
approximation](../../properties/quasi-harmonic.md) and [Thermal
conductivity](../../properties/thermal-conductivity.md).

| I want | Write |
|---|---|
| elastic constants | `result = elastic_constants(relaxed, potential)`, then `result.constants` in GPa |
| the moduli of a polycrystal | `result.bulk_modulus()`, `result.shear_modulus()`, `result.young_modulus()` |
| a modulus along a direction | `result.young_modulus([1, 1, 1])`, `result.poisson_ratio([1, 0, 0], [0, 1, 0])` |
| Young's modulus along every direction | `plot.elastic_surface(result)` |
| elastic constants under pressure | `pressure_elastic_constants(relaxed, potential, [0, 10, 20])` in GPa |
| elastic constants at a temperature | `md_elastic_constants(relaxed, potential, 300.0)` |
| phonons | `result = phonons(cell, potential)`, then `result.frequencies([0.5, 0.5, 0.5])` in THz |
| the bands and the density of states of the phonons | `plot.band_structure(result.band_structure("fcc"))`, `plot.phonon_dos(result.dos(20))` |
| the free energy of the phonons | `result.thermal([100, 300, 600])` |
| force constants of DFT or any calculator | `displaced_supercells(cell, supercell=4)`, compute their forces, then `force_constants(cell, frames)` |
| force constants in the format of phonopy | `read_force_constants("FORCE_CONSTANTS", cell, 4)`, and `constants.write("FORCE_CONSTANTS")` |
| the thermal expansion | `quasi_harmonic(cell, potential, temperatures)`, then `result.volume`; for copper of `EAM.zhou`, add `volumes=np.linspace(0.97, 1.06, 7)` |
| the thermal conductivity | `thermal_conductivity(constants, temperatures, mesh=11)`, then `result.kappa` |
| the third-order force constants for it | `force_constants(cell, frames, cutoff_third=4.5)` of `displaced_supercells(cell, supercell=4, method="random", count=2)` |
| the thermal conductivity from molecular dynamics | `green_kubo(system, potential, 300.0)`, then `result.kappa` |
| the viscosity of a liquid | `viscosity(liquid, potential, 1600.0, runs=4)`, then `result.shear` in mPa s |

## Compute with DFT

The DFT needs a GPU, and pseudopotentials in the folder that `MDAPY_PSEUDO_DIR` names.

See [A first calculation](../../dft/first.md), [The DFT calculator](../../dft/dft.md) and
[Electronic structure](../../dft/electronic-structure.md).

| I want | Write |
|---|---|
| a calculator of DFT | `dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)` |
| a magnet | `DFT(600.0, magmoms={"Fe": 2.5})` |
| energy, forces and virial | `dft.compute(system, ("energy", "forces", "virial"))`, then `dft.last` |
| the bands of the electrons | `structure = electronic_structure(cell, dft)`, then `plot.electronic_bands(structure.band_structure("fcc"))` |
| the density of states of the electrons | `plot.electronic_dos(structure.dos())`, states per eV of the cell |
| the electron density on a grid | `structure.density()`, then `.isosurface(0.4)` for `render(..., mesh=...)` |

## Fit data

See [Interpolation](../../analysis/fitting/interpolation.md), [Curve
fitting](../../analysis/fitting/curve-fitting.md) and [Equations of
state](../../analysis/fitting/equation-of-state.md).

| I want | Write |
|---|---|
| a smooth curve through points | `curve = Spline(x, y)`, then `curve(new_x)`, and its slope `curve(new_x, 1)` |
| a smooth surface through a grid | `GridSpline(x, y, z)` |
| a polynomial | `line = fit_polynomial(x, y, 2)`, then `line.coefficients`, `line(new_x)` |
| a polynomial of two variables | `fit_surface(x, y, z, 2)` |
| a peak, a decay, an Arrhenius law | `fit = fit_curve(gaussian, x, y)`, then `fit["center"]`, `fit.errors` |
| a function of my own | `fit_curve(lambda x, a, b: a * np.exp(-x / b), x, y, guess=[1.0, 10.0])`, then `fit.parameters` |
| an equation of state | `eos = fit_eos(volumes, energies)`, then `eos.v0`, `eos.b0`, `eos.pressure(11.0)` |

## Training sets

See [Perturbed structures](../../mlip/perturbation.md), [Checking
frames](../../mlip/checks.md), [Errors of a model](../../mlip/errors.md) and [Choosing
frames](../../mlip/selection.md).

| I want | Write |
|---|---|
| shaken and strained copies | `frames = perturb(crystal, 50, seed=1)` |
| to check frames | `check_frames(frames)` |
| the errors of a model | `p = predict(frames, MIRAP("mirap.txt"))`, then `p.rmse()`, `p.worst(10)` |
| the parity plot of a model | `plot.parity(p.forces[:, 0], p.forces[:, 1], unit="eV/Å")` |
| the frames most unlike each other | `farthest_point_sampling(structure_descriptors(frames, mirap), 100)` |

## Where each thing is imported from

| Module | Contains |
|---|---|
| `mdapy` | `System`, `Box`, `Topology`, `NeighborList`, `set_num_threads` |
| `mdapy.io` | `read`, `write`, `read_trajectory` |
| `mdapy.build` | `build_crystal`, `build_polycrystal`, `random_alloy`, `add_vacancies` and others |
| `mdapy.transform` | `replicate`, `orthogonal_cell`, `wrap`, `combine`, `slice` and others |
| `mdapy.identify` | the structure analyses |
| `mdapy.analysis` | every other analysis, `DislocationAnalysis` and `read_dislocations` among them |
| `mdapy.analysis.atom_probe` | `cut_tip`, `evaporate`, `reconstruct`, `degrade`, `read_ranges`: atom probe tomography |
| `mdapy.calculators` | `EAM`, `MEAM`, `Tersoff`, `MIRAP`, `NEP`, `Overlay`, `D3`, `DFT`, `LAMMPS`, `VASP` and others |
| `mdapy.simulation` | `MolecularDynamics`, `minimize`, `thermal_velocities`, `set_pka`; the controls in `mdapy.simulation.controls` |
| `mdapy.properties.defects` | `vacancy_formation_energy`, `interstitial_formation_energy`, `surface_energy`, `stacking_fault_energy`, `grain_boundary_energy`, `grain_boundary_search`, `stacking_fault_free_energy`, `finite_size_correction`, `defect_formation_energy`, `charge_transition_levels`, `huang_rhys`, `positron_lifetime` |
| `mdapy.properties.elastic` | `elastic_constants`, `pressure_elastic_constants`, `third_order_elastic_constants`, `thermal_elastic_constants`, `md_elastic_constants` |
| `mdapy.properties.electronic` | `electronic_structure` |
| `mdapy.properties.phonons` | `phonons`, `force_constants`, `thermal_phonons`, `bond_stiffness` and others |
| `mdapy.properties.transport` | `thermal_conductivity`, `green_kubo`, `hnemd`, `nemd`, `viscosity` |
| `mdapy.properties.thermodynamics` | `quasi_harmonic`, `free_energy`, `melting_point`, phase diagrams, `shock_hugoniot` |
| `mdapy.fitting` | `Spline`, `GridSpline`, `fit_polynomial`, `fit_curve`, `fit_eos` and others |
| `mdapy.mlip` | `perturb`, `generate_structures`, `check_frames`, `predict`, `farthest_point_sampling`, descriptors |
| `mdapy.visualization` | `render`, `plot`, `write_movie` |
| `mdapy.interop` | `to_ase`, `from_ase`, `to_ovito`, `from_ovito` and others |
