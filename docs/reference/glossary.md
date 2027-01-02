# Glossary

These are the names MDAPY uses. Every module follows them, so a concept has
one name everywhere. The sections follow the parts of this documentation; the search at
the top of the page finds any name.

## Structures

| Name | Meaning |
|---|---|
| `System` | One atomic configuration: a `Box`, a table of per-atom properties and global information. Immutable: operations return a new `System`. |
| `Box` | The simulation box: three lattice vectors, an origin and periodicity flags. |
| `box.matrix` | (3, 3) array whose rows are the lattice vectors **a**, **b**, **c**. |
| `box.pbc` | (3,) bool array, `True` where the box is periodic. |
| `Trajectory` | A sequence of frames, read lazily. |
| frame | One `System` of a `Trajectory`. |
| `table` | The per-atom table of a `System`, a polars DataFrame with one row per atom. |
| `system["name"]` | The values of a column, a component or an expression over the columns, one per atom, as a read-only NumPy array. |
| condition | A Python expression over the columns of a system that `System.filter` keeps atoms by, such as `"positions.z > 10 and element == 'Cu'"`. See [Selecting and ordering atoms](../structures/selecting.md). |
| component | One value of an array column, written `column.component`: `x`, `y`, `z` for 3 values, `x`, `y`, `z`, `w` for 4, `xx` … `zz` by rows for 9, and the index from 0 for any number, such as `positions.z` or `group.1`. |
| `info` | Global information of a `System`, such as `energy` or `timestep`. |
| `NeighborList` | Pairs of atoms within a cutoff, the nearest neighbors of each atom, or the atoms that share a Voronoi face, including periodic images. |
| pair | One entry of a `NeighborList`: atoms `i` and `j` and the periodic image `shifts` of `j`. |
| `shifts` | Periodic image of the second atom of a pair, (3,) int8: the pair vector is `x[j] - x[i] + shifts @ box.matrix`. |
| `index_dtype` | Integer type of atom indices in results such as `NeighborList.j`: int32, or int64 in a build with 64-bit indices. |
| `TriangleMesh` | A mesh of triangles, which may cross the periodic boundaries of a box: `vertices`, `faces` and the periodic image `shifts` of each corner. |
| `Topology` | Bonds, angles, dihedrals and impropers of a system; each a table with `atoms` (0-based row indices), `type` and optional `type_label`. |
| format | Name of a file format, passed as `format=`, such as `extxyz`. See [Reading and writing files](../structures/io.md). |
| `interop` | The module that converts to and from the objects of other packages: `to_ase`, `from_ase`, `to_ase_calculator`, `from_ase_calculator`, `to_ovito`, `from_ovito`, `to_pymatgen`, `from_pymatgen`, `to_freud`, `from_freud`. |
| affine transformation | A map of positions x to M x + t, with a (3, 3) matrix M and a translation t: a rotation, shear, scaling or move, or a mix of them; vectors such as velocities turn with M alone. |
| chiral indices | The two integers (n, m) of a nanotube: its circumference is n a1 + m a2 in the lattice vectors of the flat layer; armchair for n = m, zigzag for m = 0. `build_nanotube`. |
| neutral plane | The plane of a bent sheet or slab whose distances along the arc do not change; `bend` takes it midway through the thickness by default. |
| selection | Some atoms of a system, given as a boolean mask of one value per atom or as their indices. |
| mask | (N,) bool, true for the atoms of a selection; `System.where` gives the mask of conditions, and analyses take one as `atoms`. |
| overlapping atoms | Atoms closer than a distance to another, such as the copies of an atom or the atoms where structures put together clash; `find_overlapping` selects them. |
| orthogonal cell | A box of the same crystal whose lattice vectors lie along x, y and z: along each, the shortest combination of the lattice vectors of the box that lies along it; `orthogonal_cell` makes one. |
| Wulff shape | The shape of least surface energy at a given volume: each face is at a distance from the center proportional to its surface energy; `WulffShape`. See [Nanoparticles and nanowires](../structures/build/nanoparticles.md). |
| Mackay icosahedron | An atom with closed icosahedral shells around it, of 13, 55, 147, … atoms; `build_icosahedron`. |
| primitive cell | the smallest periodic cell of a crystal, from `primitive_cell` |
| derivative structure | a crystal made by putting species on the sites of a parent crystal in a supercell; `ordered_structures` lists all of them up to a size, each once |
| degeneracy | of a structure from `ordered_structures`: the number of arrangements on the sites that symmetry turns into it, `info["degeneracy"]` |
| copy | One of the systems `replicate` places side by side; copy (i, j, l) of (n<sub>a</sub>, n<sub>b</sub>, n<sub>c</sub>) is number i + n<sub>a</sub>(j + n<sub>b</sub> l). |
| combined system | The atoms of two systems in one, in the box of the first, as `combine` makes it; OVITO calls it combining datasets. |
| file pattern | A file name with `*`, standing for the files it matches, in the order of the numbers in their names, such as `dump.*.lammpstrj`. |
| topology of a trajectory | A system, usually read from a LAMMPS data file, whose bonds, charges, molecules and other columns the frames of a trajectory take, their atoms matched by id. |
| file of a frame | `Trajectory.file_of(i)`, the path of the file that holds frame `i` of a trajectory, without reading the frame. |
| molecular polycrystal | A polycrystal of whole molecules, from a unit with a `molecule` column: `build_polycrystal`. |
| gradient polycrystal | A polycrystal whose grain size changes along one direction, from the seeds of `gradient_seeds`. |
| packing | Molecules placed at random positions and in random orientations, no two atoms of different molecules closer than a `tolerance`: `pack_molecules`. See [Packing molecules](../structures/build/molecules.md). |
| free volume | The part of a region at least a `tolerance` away from every atom already there, which the `density` of `pack_molecules` refers to. |
| nanoporous structure | A solid and pores that both run through the whole sample (bicontinuous), as after dealloying: `build_porous`. |
| solid fraction | The fraction of the atoms of the solid that `build_porous` keeps. |
| bicrystal | Two grains of one crystal in a periodic box, with two like boundaries between them: `build_bicrystal`. See [Grain boundaries](../structures/build/grain-boundaries.md). |
| coincidence site lattice | The lattice sites that two grains have in common; one in sigma (Σ) sites belongs to it, `GrainBoundary.sigma`. |
| tilt and twist boundary | A grain boundary with the rotation axis in its plane, or normal to it: `GrainBoundary.kind`; a tilt boundary is symmetric when its plane is of the same family {hkl} in both grains. |
| lattice match | A cell that fits the surfaces of two crystals when one of them, the film, is strained a little and turned on the other, the substrate: `LatticeMatch`, from `match_lattices`. See [Interfaces and twisted layers](../structures/build/matched-interfaces.md). |
| commensurate twist | An angle at which two equal layers, such as graphene, have a common cell without strain: `commensurate_twists`. |
| termination | The plane of atoms at which a crystal ends at a surface or an interface: `terminations` of `build_interface`. |
| twin boundary | The boundary between two grains that are mirror images of each other in its plane: `TwinBoundary` in hexagonal crystals, `twin_lamellae` in fcc. |

## Potentials

| Name | Meaning |
|---|---|
| `Calculator` | Interface that computes energy, forces and virial for a `System`. |
| average atom | The single species of an average-atom potential, standing for a random alloy; `A` in potential files. |
| `eam/alloy`, `eam/fs` | The LAMMPS styles and file formats of embedded atom method potentials that `EAM` reads: in `eam/alloy` (setfl) each element gives every element the same electron density, in `eam/fs` (Finnis–Sinclair) each element its own. |
| funcfl | The file format of LAMMPS `pair_style eam`, of DYNAMO: one element, its embedding energy, effective charge and electron density; several files make an alloy, the pairs from the charges. |
| MEAM | The modified embedded atom method: an embedding energy in a density of partial densities of orders 0 to 3, of the angles of the neighbors, and pairs screened by their common neighbors; `MEAM` reads the library and parameter files of LAMMPS `pair_style meam`. |
| screening | In MEAM, the factor S<sub>ij</sub> from 0 to 1 by which the atoms near a pair, inside an ellipse of C below C<sub>max</sub> about it, weaken it; fully screened below C<sub>min</sub>. |
| reference structure | In MEAM, the crystal of an element or a pair (`lattce`: fcc, bcc, hcp, dia, dim, sc, b1, b2, l12) whose energy against the distance of the neighbors is the Rose function, which sets the pair function. |
| ADP | The angular-dependent potential: the embedded atom method with the dipole and quadrupole of the neighbors of each atom; `ADP` reads the files of LAMMPS `pair_style adp`. |
| bond order | In the Tersoff potential, the factor b<sub>ij</sub> of the attraction of a bond, falling with the number of the other neighbors of the atom and their angles. |
| `.tersoff`, `.sw` | The files of LAMMPS `pair_style tersoff` and `sw`: an entry of numbers for each triplet of elements i j k, the two-body ones of a pair i–j in the entry i j j. |
| label (of a potential file) | A name of a potential file that is not an element, as `Si(D)` of a Tersoff file or `AlS` of a MEAM library; `elements={"Si": "Si(D)"}` maps the element of the atoms to it. |
| mixing rule | How the parameters of a pair of two elements follow from those of each, as the geometric or arithmetic means of `LennardJones` (`pair_modify mix` of LAMMPS). |
| net force | The sum of the forces on all atoms of a frame: zero for a crystal or a cluster in vacuum. |
| `energy` | total energy (eV) |
| `atomic_energies` | per-atom energies (eV) |
| `virial` | total virial, (3, 3) (eV) |
| `atomic_virials` | per-atom virials, (N, 3, 3) (eV) |
| `stress` | stress, (3, 3) (GPa), positive under tension: −`virial` / volume |
| ZBL | the universal screened repulsion of two nuclei of Ziegler, Biersack and Littmark, Z_i Z_j e²/r φ(r/a); `ZBL` switches it off between `inner` and `cutoff`, as LAMMPS's `pair_style zbl` |
| overlay | of `Overlay`: calculators added together, their energies, forces and virials summed, as LAMMPS's `pair_style hybrid/overlay` |
| DFT-D3, `D3` | the dispersion correction of Grimme et al. (2010): pairs −s6 C6/r⁶ − s8 C8/r⁸, damped at short distances, with C6 interpolated from reference systems by the coordination number of each atom, and optionally the three-body term of Axilrod, Teller and Muto |
| damping (of D3) | how D3 takes away its pairs at short distances: Becke–Johnson (`"bj"`, rational) replaces rⁿ by rⁿ + R0ⁿ, so that a pair levels off; zero damping (`"zero"`) multiplies each term by 1/(1 + 6 (r/s_r R0)^−α), so that it goes to zero |
| coordination number (of D3) | the number of neighbors of an atom counted by 1/(1 + e^(−16 ((R_cov,i + R_cov,j)/r − 1))) over the atoms within `cn_cutoff`, which picks the C6 of its reference systems |

## Simulation

| Name | Meaning |
|---|---|
| `thermo` | the thermodynamic state of a molecular dynamics run, a table of `step`, `time`, `temperature`, `potential_energy`, `kinetic_energy`, `total_energy`, `pressure`, `volume` and `stress`, and the columns that ensembles and controls add; see [Records and frames](../simulation/records.md) |
| ensemble | what a run of molecular dynamics keeps: `"nve"`, `"nvt"`, `"npt"`, `"nph"`, or for a shock `"nphug"` or `"msst"`; see [Ensembles](../simulation/ensembles.md) |
| thermostat | of molecular dynamics: `"nose-hoover"`, a chain of three Nosé–Hoover thermostats, or `"langevin"`, friction and random forces on every atom |
| MDAPY's own dynamics | molecular dynamics that `MolecularDynamics` runs in MDAPY with any calculator but a LAMMPS one, or with a LAMMPS one given `engine="mdapy"`: the same equations and steps as LAMMPS's fixes `nve`, `nvt`, `npt` and `nph`, for small systems |
| device | where a calculator computes: `"cpu"`, or `"cuda"` on a GPU: NVIDIA's with CUDA, or AMD's with ROCm |
| GPU part | the compiled code of MDAPY for the GPU, the package `mdapy-cuda12` (NVIDIA) or `mdapy-rocm6` (AMD), or built into MDAPY: the module `_cuda` or `_hip` of the potentials and molecular dynamics, and `_dft` of the plane-wave DFT, which with CUDA and `kernels="vendor"` loads NVIDIA's cuBLAS, cuFFT and cuSOLVER, of the extra `cuda12-vendor` |
| mixed precision | on the GPU, the distance and the terms of each pair in single precision, the positions, the velocities and the sums in double |
| `iterate` | of `MolecularDynamics`: a run that gives the atoms every `save_every` steps as it reaches them and keeps none, going on as they are read |
| group | of molecular dynamics: an (N,) bool mask over the atoms of the system, on which a control acts |
| controls | of a run of molecular dynamics: `Hold`, `Move`, `AddForce` and `Langevin`, what is done to groups of atoms during the run, `Deform`, what is done to the box, `AdaptiveTimestep`, how long the steps are, `Switch`, the potential turned into another, `Wall`, flat walls that reflect the atoms, `Indenter`, indenters that push them, `ElectronicStopping`, the friction of the electrons on the fast atoms, `TwoTemperature`, the electrons of a two-temperature model, `SpinLangevin`, the bath of magnetic moments, `SwapAtoms`, atoms of different elements that trade places, `ChangeElements`, atoms that become of another element, `ExchangeAtoms`, atoms of one element that come and go, and `Deposit`, the atoms that arrive at a surface, given by `controls` of `run` or `iterate` |
| wall | of `Wall`: a plane across an axis that reflects the atoms that pass it, each put back by as far as it passed with its velocity across the plane turned to 2u − v, u that of the wall; a still wall is a momentum mirror, a moving one a piston |
| piston, momentum mirror | a wall that moves into a crystal and drives a shock wave into it, and a still wall that a crystal moving towards it hits, the same shock seen from the piston |
| electronic stopping | of `ElectronicStopping`: the energy a fast atom loses to the electrons it passes through, as a friction F = −S_e(E) v/|v| on the atoms of a kinetic energy E above a threshold, S_e the stopping power in eV/Å, from a table of each element as LAMMPS's `fix electron/stopping`; `electronic_loss` is the energy the electrons took |
| two-temperature model | of `TwoTemperature`: the electrons of a metal with a temperature of their own on a grid of cells over the box, which conduct heat between the cells and exchange it with the atoms of each cell, at the rate G (T_e − T) per volume by a Langevin bath at the temperature of the cell, as LAMMPS's `fix ttm`; only the cells with atoms hold electrons, from a tenth of the atoms of a cell of the material on, and the energy of the electrons is kept as cells gain and lose them; `electron_temperature` is their mean temperature, `electron_energy` their energy, and `md.electron_temperatures` the grid, NaN in the cells without electrons |
| spin-lattice dynamics | molecular dynamics in which the magnetic moments of the atoms, the column `magmoms`, precess about the fields the potential gives them (`mforces`, as of a `SpinHamiltonian`) while the atoms move, the exchange of a pair changing with its distance; the sizes of the moments stay unless the bath has `longitudinal` |
| exchange (of moments) | J of a pair of magnetic moments, in the energy −Σ J e_i · e_j over the directions of the moments with every pair counted twice, the moments inside J; positive J aligns the two |
| easy axis | of `anisotropy`: the energy −K (e · n)² of a magnetic moment along the axis n, lowest along it for positive K |
| Gilbert damping | of `SpinLangevin`: α, a number without unit, by which a magnetic moment that precesses about its field turns toward it |
| `magnetization`, `mean_moment`, `magnetic_energy`, `spin_temperature` | of `thermo` with moments that move: the mean magnetic moment of the atoms that have one (μB), the mean size of those moments (μB), the energy of the moments of a `SpinHamiltonian` (eV), and the temperature of the moments (K): of their directions, the mean square of their torques over the mean curvature of their energy, or with sizes that change the mean of m · ∂E/∂m over 3 k<sub>B</sub> |
| Landau energy (of a moment) | of `SpinHamiltonian(landau=...)`: the energy A m² + B m⁴ + C m⁶ of the size m of the magnetic moment of each atom, a well about the size of lowest energy for negative A |
| longitudinal bath | of `SpinLangevin(longitudinal=...)`: γ in μB²/(eV ps), by which each magnetic moment moves as a vector along its field −∂E/∂m with a random motion of the temperature, so that its size changes; across the moment it is a Gilbert damping of γ ħ / (g m) |
| precession (of a moment) | the turn of a magnetic moment about its field, at g / ħ times the field; `SpinLangevin(precession=False)` leaves it out, the bath alone moving the moments, which gives their averages at a temperature with one computation of the potential in a step and no meaning to their time |
| beads, ring polymer | of path-integral molecular dynamics: each atom a ring of P beads joined by springs of frequency P k_B T/ħ, each feeling the whole potential, whose averages are those of quantum nuclei as P grows; `beads` of `MolecularDynamics` |
| centroid | the mean place of the beads of an atom; `md.system` gives the centroids |
| BZP barostat | the Langevin barostat of Bussi, Zykova-Timan and Parrinello: the rate of the box, of a mass set by `barostat_damping`, pushed by the pressure and damped with noise; with beads it scales the centroids and the box by the centroid-virial pressure, as LAMMPS's `fix pimd/langevin` with `barostat BZP` |
| centroid-virial estimator | the kinetic energy of quantum nuclei from the forces on the beads and their distances from the centroids, 3Nk_BT/2 − Σ(q−q_c)·F/2P; `kinetic_energy` of path integrals |
| primary knock-on atom, PKA | the atom a neutron or an ion strikes first, which starts a cascade of collisions in the crystal; `set_pka` gives one atom its energy |
| object kinetic Monte Carlo | vacancies, interstitials and their clusters as objects with a place each, which diffuse, meet, emit and are absorbed at random times drawn from their rates, without atoms; `object_monte_carlo` |
| first-passage method | of a diffusing object: the time at which it leaves the empty space around it, and the place, are drawn from the exact solution of the diffusion equation, so that one step crosses this space; `object_monte_carlo` |
| cluster dynamics, rate theory | of `cluster_dynamics`: the equations for how many clusters of each number of vacancies or interstitials a crystal contains, in time, without the places of the clusters |
| dpa, displacements per atom | the dose of an irradiation: how often each atom was knocked off its site on average; `dose_rate` of a `Stage` is the dpa in a second |
| swelling | of `RateTheoryResult`: the volume of the voids over the volume of the crystal |
| bias (of dislocations) | dislocations absorb interstitials somewhat better than vacancies, so that vacancies are left for voids; the ratio of the two numbers in `dislocation_efficiency` |
| sink strength | k² in 1/Å², where a sink absorbs D k² c of the defects in a second, D their diffusion coefficient and c their mean concentration: for dislocations the efficiency times the density |
| indenter | of `Indenter`: a sphere, a cylinder or the region beyond a plane that pushes the atoms inside it out with a force K d², d how far inside, as LAMMPS's `fix indent`; the force of the atoms on it is the load of an indentation |
| Hugoniot | the states a steady shock wave can leave behind it from a reference state of energy E₀, volume V₀ and pressure P₀: those with E − E₀ = ½(P + P₀)(V₀ − V) |
| `shock_hugoniot` | the Hugoniot from finished runs at constant volume and temperature: at each volume the temperature between the runs where the internal energy is that of the Hugoniot, as `ShockHugoniot`. See [Hugoniot of a shock](../properties/shock-hugoniot.md) |
| Hugoniostat, `"nphug"` | molecular dynamics at a pressure, along one axis or alike along every axis, whose thermostat drives the energy to the Hugoniot, as LAMMPS's `fix nphug`: a point of the Hugoniot without a shock wave |
| MSST, `"msst"` | the multiscale shock technique: the box compressed along one axis by an equation of motion of its length that drives the stress to the Rayleigh line of a shock velocity, as LAMMPS's `fix msst`; the matter behind a steady shock, without the front |
| Rayleigh line | the states a steady shock of velocity U_s reaches from a reference: P − P₀ = ρ₀U_s²(1 − V/V₀) |
| Lagrangian position | of MSST: where the box is in the matter at rest, from where the shock reached it |
| shock velocity, particle velocity | of a steady shock to a state of strain ε = 1 − V/V₀: the speed of its front, √((P − P₀)/(ρ₀ε)), and that of the matter behind it, ε times the first |
| strain rate | of `Deform`: in 1/ps, how fast a length of the box grows, as a part of its length at the start every ps (`"engineering"`) or of its length now (`"true"`); of a tilt, as a part of the length it grows across |
| restart file | the whole state of molecular dynamics at a step, from which `MolecularDynamics.load` and `resume` go on after a crash; `restart`, `restart_every` |
| brick, ghost | of molecular dynamics on many processes: the part of the box whose atoms a process owns, and a copy on that process of an atom within the reach of its brick, of another process or a periodic image |
| communicator | of MPI: a group of processes that work together, as mpi4py's `MPI.COMM_WORLD`, every process started, and `MPI.COMM_SELF`, each process alone; `comm` |
| GPU-aware MPI | an MPI that sends and receives the memory of a GPU itself, between the GPUs of a machine over NVLink or PCIe, without a copy through the memory of the host; also called CUDA-aware; `MDAPY_GPU_AWARE_MPI` |
| NEB | the nudged elastic band: images between two states, pulled down across the band by the forces of the potential and kept apart along it by springs, which relax to the minimum energy path; `neb` |
| minimum energy path | the path between two minima of the energy along which the force has no part across it; its highest point is a saddle point |
| saddle point | a stationary point of the energy that is a maximum along one direction and a minimum along all others; the barrier is its energy above the initial state |
| parallel tempering | the same atoms at several temperatures at once, neighbors among which trade their temperatures now and then, by a rule that keeps each in equilibrium: states found while hot reach the low temperatures; also called replica exchange; `ParallelTempering` |
| replica | of parallel tempering: one of the copies of the atoms, which keeps its atoms while its temperature changes; `replica` counts them from 0, by the temperature each started at |
| round trip | of parallel tempering: a replica's way from the lowest temperature to the highest and back; `round_trips` |
| acceptance (of an exchange) | of parallel tempering: the share of the attempts in which two neighboring temperatures traded; `exchanges` |
| dimer | two images of a system a small distance apart, which turn toward the direction of lowest curvature of the energy and climb along it to a saddle point, from one state and the forces alone; `dimer` |
| kinetic Monte Carlo | a walk from state to state, one thermally activated event at a time, drawn with the probability of its rate, the time advancing by a random time of waiting in the state of mean 1 / Σ k; adaptive when the events of each state are found by searches, not listed beforehand; `kinetic_monte_carlo` |
| event catalog | the events out of a state found by `find_events`: the barrier, reverse barrier, rate and number of searches that found each, with its saddle point and product; `EventCatalog` |
| confidence (of searches for events) | of `find_events`: the expected share of the relevant events found, each weighted by how often a search finds it, from the number of events found and of searches that found them; not the probability that all were found |
| window (of events) | of `find_events`: the barriers within `window` kT of the lowest, those of the relevant events |
| events used again | in a walk of `kinetic_monte_carlo`: the events of an earlier state that count in a new one because all atoms within `reuse_radius` of the center of their search are arranged as before, also turned or mirrored; `EventCatalog.reused` counts their searches |
| basin (of a kinetic Monte Carlo) | a group of states joined by barriers much lower than those that lead out of it; with `basins`, `kinetic_monte_carlo` leaves one in a single step, by an event and after a time drawn from their exact distribution. `vacancy_monte_carlo` has them too: the way out is exact, the time exact in its mean |
| vacancy jump model | the barrier of each jump of an atom into a vacancy on a lattice, from energies of pairs of atoms and of atoms with the vacancy, and from a part that is the same for the jump back: `VacancyJumpModel`, fitted by `fit_vacancy_jumps`, for `vacancy_monte_carlo`. See [Kinetic Monte Carlo of a vacancy](../simulation/vacancy-monte-carlo.md) |
| vacancy concentration | of `vacancy_monte_carlo`: the vacancies per site, of the pure `matrix` or of the whole alloy, to which the time belongs; twice as many make everything happen in half the time |
| Monte Carlo of swaps | atoms of different elements trade places, each trade accepted with the probability min(1, exp(−ΔE / k<sub>B</sub>T)) of Metropolis: the arrangements of an alloy in equilibrium at constant composition; `swap_monte_carlo`, and `SwapAtoms` during molecular dynamics |
| semi-grand canonical ensemble | the number of atoms is constant and the chemical potentials of the elements are given, so that atoms change their element and the composition fluctuates; `semi_grand_monte_carlo`, and `ChangeElements` during molecular dynamics |
| variance-constrained ensemble | the semi-grand canonical ensemble with the energy N κ (x − x<sub>0</sub>)² added, which holds the fraction x of an element near the target x<sub>0</sub>, also inside a miscibility gap; `fractions` and `stiffness` of `semi_grand_monte_carlo` and `ChangeElements` |
| Monte Carlo of magnetic moments | the directions of the moments of atoms at rest change by heat bath, over-relaxation and Metropolis moves, which lead to equilibrium at a temperature; `spin_monte_carlo` |
| heat bath (move of a moment) | a new direction drawn from the equilibrium distribution of the moment in the field of its neighbors, whatever the old direction was; `spin_monte_carlo` |
| over-relaxation | half a turn of a moment about its field, which leaves the energy of the exchange as it is; `over_relaxation` of `spin_monte_carlo` |
| constrained Monte Carlo | Monte Carlo of moments with the direction of their total held, by moves of two at once; its mean torque is minus the slope of the free energy over the angle; `direction` of `spin_monte_carlo` |
| effective share | of `spin_monte_carlo` with a `direction`: how many equally weighted samples a run is worth, divided by their number, as each counts with the square of the total moment |
| color (Monte Carlo of moments) | a number for each moment, different for any two with a bond; the moments of one color move at once |
| sublattice | the magnetic atoms whose moments point alike in an antiferromagnet or a ferrimagnet; `sublattices` of `spin_monte_carlo` |
| Binder cumulant | 1 − ⟨M⁴⟩ / (3 ⟨M²⟩²) of the mean moment M: 2/3 in perfect order, about 4/9 without; the curves of two boxes of different size cross near the Curie temperature; `binder_crossing` |
| place (Monte Carlo of changes of element) | an atom that may change: one that `mask` allows, of an element in `chemical_potentials`; fractions are among these |
| force-bias Monte Carlo | every atom moves at once by a random distance drawn towards the force on it, and no move is rejected: equilibrium at a temperature, without time, at a temperature the higher the longer the moves; `force_bias_monte_carlo`, and `ForceBias` during molecular dynamics |
| sampled temperature | of force-bias Monte Carlo: the temperature at which atoms of a solid near equilibrium feel the forces that were found; the part above the temperature given is the error of the length of the moves; `sampled_temperature` |
| grand canonical ensemble | the chemical potential of an element is given and the number of its atoms fluctuates: atoms appear and disappear until they are in equilibrium with a reservoir, such as a gas; `grand_canonical_monte_carlo`, and `ExchangeAtoms` during molecular dynamics |
| trials (grand canonical Monte Carlo) | the random places at which an atom is tried in a round, their number drawn from the Poisson distribution with the mean `trials` |
| insertion (method of Widom) | one more atom tried at random places of a configuration: the change of the energy is computed and nothing is changed; its average gives the chemical potential; `insertion_chemical_potential` |
| virtual change (of element) | an atom of one element tried as another in a configuration: the change of the energy is computed and nothing is changed; `chemical_potential_difference` |
| phase boundary of an alloy | the fractions of two phases in equilibrium against the temperature: `AlloyPhaseBoundary`, from `follow_phase_boundary`. `PhaseBoundary` is that of one element, in pressure and temperature |
| unlike (of an `AlloyFreeEnergy`) | the fraction of atoms next to a perfect crystal that are of another element than in it, at most 1 %, from which its free energy is corrected |
| excess (of a chemical potential difference) | the chemical potential of one element minus that of another without the term of ideal mixing, k<sub>B</sub>T ln(x / (1 − x)), finite also in a pure crystal: `ChemicalPotentialDifference.excess` |
| deposition | atoms that arrive at a surface during a run of molecular dynamics, and those that leave it taken out: a film that grows from a vapour, sputtering, implantation; `Deposit` |
| `departed` | of `MolecularDynamics`: the atoms that `Deposit` controls took out, a table of `id`, `element`, `step`, `positions` and `velocities`; see [Deposition](../simulation/deposition.md#results) |
| sputter yield | the atoms that leave a surface for each atom that hits it |
| drawn, attempted, accepted (swaps, changes) | of the Monte Carlo of swaps or of changes of element: picked at random; of these, not overlapping an earlier one of the same batch, so that the energy change was computed; and of these, made |
| sweep (of swaps of neighbors) | of the Monte Carlo of swaps with `max_distance`: as many draws not dropped as there are pairs of neighbors, those with nothing to swap counted too |
| climbing image | the image of highest energy of a band, which feels no springs and the force along the band reversed, and so climbs to the saddle point; `climb` |
| solid-state band | a nudged elastic band whose images change their boxes as well as their atoms, the strain of each box a variable of the band beside the positions, at a pressure: the path of least enthalpy of a phase transition; `cell` of `neb` |
| path of Bain | the transformation of bcc into fcc by stretching a cube of two atoms along one axis, to c/a = √2, its other two axes shrinking |
| IDPP | the image dependent pair potential of Smidstrup et al. (2014): the distances of the pairs of atoms of each image kept near those interpolated between the states, for the start of a band; `interpolation="idpp"` |
| `keep_momentum` | of Langevin dynamics: random forces that sum to zero, which keep the total momentum: each atom gives up a share of their sum by its mass (in LAMMPS, `fix langevin ... zero yes`, an equal share) |
| adaptive time step | of `AdaptiveTimestep`: the time step of the fastest atom, in which no atom moves more than `max_distance`, within the bounds `min_timestep` and `max_timestep`, set every `every` steps |
| uniaxial strain, uniaxial stress | a crystal stretched along one axis with its lengths across held, and with them free under zero stress, a barostat on them |

## DFT

| Name | Meaning |
|---|---|
| electronic structure | the self-consistent field of a crystal by `DFT`, kept so that the energies of the electrons at any wave vectors follow in its potential: `ElectronicStructure`, from `electronic_structure` |
| ionic step | One configuration of a VASP relaxation or molecular dynamics, with its energy, forces and virial; one frame of an OUTCAR or vasprun.xml file. |
| Pulay stress | of plane waves at a fixed cutoff: the stress the incomplete basis adds to the derivative of energies at a fixed cutoff with respect to strain, beyond that at fixed Miller indices, (2/3V) ∂E/∂ln E_cut on the diagonal; `DFT(basis_correction=...)` |
| parameters of a computation | Every parameter a computation of DFT took, its defaults and `"auto"` resolved, with the SHA-256 of its pseudopotentials: `DFT.last["parameters"]`, kept with each label in `info["dft"]`. |
| Fermi level | the chemical potential of the electrons of the self-consistent field (eV), which its occupations fill up to; with fixed occupations, its highest occupied level: `fermi` |
| fixed spin moment, fixed total moment | a computation of DFT with the magnetic moment M of the cell held, the electrons of spin up and of spin down each filling their bands to their own Fermi level: `DFT(total_magnetization=M)`, whose `last["fermi_levels"]` are the two levels (eV); the free energy changes with the moment by half their difference, dF/dM = (μ↑ − μ↓) / 2, and `fermi` is their mean. See [Fixed total moment](../dft/fixed-moment.md) |
| electronic band structure | the energies of the electrons along a path through the Brillouin zone, in eV relative to the Fermi level, (S, P, B) with S the spins: `ElectronicBandStructure` |
| unfolded band structure | the bands of a supercell, of an alloy or a crystal with a defect, carried back onto a path through the Brillouin zone of a primitive cell, each state with its spectral weight there, the part of it with the translational symmetry of the primitive cell at that wave vector, from 0 to 1: `UnfoldedBandStructure`, from `ElectronicStructure.unfold` |
| Bader charges | the valence density shared among the atoms by the surfaces of zero flux of its gradient, the basin of each maximum, on the grid of the DFT by the weight method of Yu and Trinkle: the charge, the volume and with spin the moment of each atom (`BaderResult`, from `ElectronicStructure.bader`, and `DFT(bader=True)`) |
| projected density of states, Löwdin populations | the states projected on the pseudo-orbitals of the atoms made orthonormal as Löwdin did: the density of states of each atom and pseudo-orbital (`ProjectedDOS`), and the electrons and moments of each in the self-consistent field (`OrbitalPopulations`); the spilling is the part of the states outside them |
| COHP, COOP, ICOHP, ICOOP | the crystal orbital Hamilton and overlap populations of a pair of atoms: the energy (eV per eV) and the overlap (electrons per eV) of the states shared out to the pair, on the pseudo-orbitals of the atoms made orthonormal, negative COHP and positive COOP where the states bond; ICOHP and ICOOP their integrals up to the Fermi level, eV and electrons (`CrystalOrbitalPopulations`, from `ElectronicStructure.cohp`) |
| completeness of the bands | of `ElectronicStructure.cohp`: the least part, over the wave vectors, of a combination of the pseudo-orbitals that the bands taken hold; near 1 when they are enough |
| `VolumetricField` | a field on the grid of the DFT over the box, the density, the magnetization or the electrostatic potential of an `ElectronicStructure`: `values` at the points origin + (i/n1) **a** + (j/n2) **b** + (k/n3) **c**, with its `integral`, `isosurface` and `planar_average`, and `at` points |
| cube file | the text file of Gaussian, written by many programs, of atoms and a field on a grid, in bohr; `read_volumetric`, `write_cube` |
| planar average | of a `VolumetricField`, its mean over each plane of the grid that two box vectors span, along the third: the profile of the potential or the density across a slab |
| dipole correction | of `DFT(dipole_correction=...)`, for a slab or a molecule with vacuum along a cell vector: a sawtooth potential along it that cancels the field of the dipoles of the periodic images in the vacuum, its jump in the middle of the vacuum, as Quantum ESPRESSO's `dipfield`; its energy, forces and stress are added, and `last["dipole"]` holds the dipole across the vacuum |
| work function | of a surface, the energy from the Fermi level up to the vacuum level, the electrostatic potential energy of an electron in the vacuum: `ElectronicStructure.work_function()`, of the upper and lower surfaces of a slab |
| STM image | of a surface, what a scanning tunneling microscope shows in the approximation of Tersoff and Hamann: the density, at the place of the tip, of the states between the Fermi level and the voltage of the sample; at a constant height this density, at a constant current the height where it has one value. `ElectronicStructure.stm()`, whose `TunnelingScan` gives a `TunnelingImage`. See [STM images](../dft/stm.md) |
| bias | of an STM image, the voltage of the sample in V: positive shows its empty states, negative the filled ones |
| local density of states | the density of the states between two energies, e/Å³, whose integral is their number: `ElectronicStructure.local_dos()` |
| charged cell | of `DFT(charge=q)`: a periodic cell that holds the valence electrons of its atoms less q elementary charges, for a defect or an ion in a charge state; its energy is that of the ions, the electrons and the compensating background, without a correction for the size of the cell. See [Charged cells](../dft/charged-cells.md) |
| delta-SCF, excited state | of `DFT(excitation=...)`: a self-consistent field with an electron moved between two orbitals, named by their spin and their place in the ground state and followed by their overlap; its energy less that of the ground state at the same positions is the vertical excitation energy, and the difference of the two minima the zero-phonon line, without the zero-point energies. See [Excited states of defects](../dft/excited-states.md) |
| compensating background | the uniform charge, opposite to that of a charged cell, that fills the cell and makes it neutral, without which a periodic cell with a net charge has no finite energy; it enters through the terms of G = 0 that are left out of the Hartree and Ewald energies, and its density follows the volume as the cell is strained |
| hyperfine tensor, A | the coupling of the spin of the electrons to that of a nucleus, S · A · I, in MHz: `ElectronicStructure.hyperfine()`, for each atom. See [Hyperfine tensors](../dft/hyperfine.md) |
| Fermi contact | the isotropic part of a hyperfine tensor, a third of its trace, of the spin density at the nucleus: `HyperfineTensors.isotropic`, with that of the core, `core`; the rest is `dipolar` |
| electric field gradient | the second derivatives of the electrostatic potential of the electrons and the other nuclei at a nucleus, V/Å², a symmetric tensor with trace zero whose principal value of the largest size is V<sub>zz</sub>: `ElectronicStructure.field_gradients()`, for each atom. See [Electric field gradients](../dft/field-gradients.md) |
| asymmetry parameter, η | of an electric field gradient: (V<sub>xx</sub> − V<sub>yy</sub>)/V<sub>zz</sub>, with \|V<sub>xx</sub>\| ≤ \|V<sub>yy</sub>\| ≤ \|V<sub>zz</sub>\|, between 0 and 1; 0 on an axis of threefold or higher symmetry: `FieldGradients.asymmetry` |
| quadrupole coupling constant, C<sub>Q</sub> | eQV<sub>zz</sub>/h, in MHz, of a nucleus with the electric quadrupole moment Q and a spin of 1 or more, which sets how far the field gradient splits its levels: `FieldGradients.coupling` |
| zero-field splitting, D, E | the splitting of the 2S + 1 levels of a spin S ≥ 1 without a magnetic field, of the spin Hamiltonian S · D · S with D a tensor of trace zero: D is 3/2 of its principal value of the largest size, along z, and E half the difference of the other two, zero with an axis of threefold or higher symmetry. `ElectronicStructure.zero_field_splitting()` gives the part of the magnetic dipolar interaction of the electrons, in MHz (1 cm⁻¹ is 29 979 MHz). See [Zero-field splitting](../dft/zero-field-splitting.md) |
| spin contamination | the part of higher spins in a Slater determinant whose orbitals up and down differ: its S² is above S (S + 1), `ZeroFieldSplitting.spin_squared` |
| unpaired electrons, natural orbitals | of `ZeroFieldSplitting.unpaired`: the N↑ − N↓ orbitals up that no combination of the occupied orbitals down overlaps, those of eigenvalue 1 of the spin density matrix |
| electronic density of states | states per eV of the cell at each energy relative to the Fermi level, (S, F), from the energies on a mesh by the linear tetrahedron method or Gaussians: `ElectronicDOS` |
| electronic thermal properties | the free energy, energy, entropy and heat capacity per atom of the electrons excited across the Fermi level at a temperature, at a fixed density of states, with the chemical potential that keeps their number: `ElectronicThermalProperties`, from `ElectronicStructure.thermal`, and in `quasi_harmonic(electrons=True)` at each volume (`electronic_free_energies`) |
| electron temperature, hot electrons | electrons at a temperature of their own, far above that of the atoms, as after a femtosecond laser pulse: `DFT(electron_temperature=...)`, Fermi-Dirac occupations of the width k_B T with the bands they need, whose energy is the free energy of Mermin, E − TS; `hot_electrons` gives their heat capacity, pressure and coupling as `HotElectrons`. See [Hot electrons](../dft/hot-electrons.md) |
| electrons above the bands, `last["free_gas"]` | those that a field at an `electron_temperature` leaves out with the states above its highest band: from 3 eV on added to the energy, the entropy and the pressure as a free electron gas, less its lowest states, as many as the bands. See [Hot electrons](../dft/hot-electrons.md#electrons-above-the-bands) |
| `entropy_term`, `internal_energy` | −TS of electrons at a temperature in eV, which the `energy` of a `DFT` with an `electron_temperature` holds, as it is their free energy; the internal energy is `energy` less it, in `thermo` with the kinetic energy of the atoms as `internal_energy`. None for every other calculator. See [Shocks and warm dense matter](../dft/warm-dense-matter.md#free-energy-and-internal-energy) |
| warm dense matter | matter as dense as a solid or denser at thousands to hundreds of thousands of kelvin, its electrons excited with its atoms |
| `core_overlap` | how deep the core spheres of two pseudopotentials overlap, 1 less the distance over the sum of the radii where their projectors end |
| electron-phonon coupling, `coupling_moment` | G, the power per volume that hot electrons give to the atoms for each kelvin between their temperatures, W/(m³ K): `HotElectrons.coupling`, `TwoTemperature(coupling=...)`; of `hot_electrons` from the density of states and λ⟨ω²⟩, the second moment of the electron-phonon spectral function, given as `coupling_moment` in meV² or computed by `ElectronicStructure.electron_phonon`, which gives G with the matrix elements of each energy as `ElectronPhononCoupling.coupling`. See [Hot electrons](../dft/hot-electrons.md#the-coupling) and [Electron-phonon coupling](../dft/electron-phonon.md) |
| coupling constant λ, `mode_couplings`, `coupling_constant` | of the electrons of a metal and one of its phonons: the double sum of the squared matrix elements between the states at the Fermi level over the energy of the phonon and the density of states; `mode_couplings` holds it for each phonon, `coupling_constant` its sum over the branches averaged over the wave vectors. See [Electron-phonon coupling](../dft/electron-phonon.md#definition) |
| Eliashberg spectral function, α²F, `spectral_function` | the couplings λ of the phonons of each frequency, times half that frequency; its integral 2∫α²F/ω dω is λ: `ElectronPhononCoupling.spectral_function`. See [Electron-phonon coupling](../dft/electron-phonon.md#definition) |
| coupling strength, `strengths` | of `ElectronPhononCoupling`: H, the squared matrix elements between the states of one energy times ħ²/(2M), whose average over −∂f/∂ε is the coupling G. See [Electron-phonon coupling](../dft/electron-phonon.md#definition) |
| electronic stopping power | the energy a moving atom gives the electrons per length of its path, eV/Å: `StoppingPower.stopping`, from `electronic_stopping`, by time-dependent density functional theory in real time. See [Electronic stopping from TDDFT](../dft/electronic-stopping.md) |
| projectile | the atom that `electronic_stopping` takes through the others at a constant velocity |
| real time | of the electrons: their bands carried step by step by the time-dependent equations of Kohn and Sham, from the ground state on, while an atom moves or in a field |
| vector potential, `LaserPulse` | the field of light in a cell that repeats, as a uniform A(t) with E = −dA/dt, V ps/Å; it shifts the momentum of each electron. The field is that inside the crystal. See [Laser pulses from TDDFT](../dft/laser-pulses.md) |
| excited electrons | of `LaserExcitation`: those that have left the bands they started in, the sum over these bands of what each has lost |
| kick | a field that lasts no time and leaves a constant vector potential; the current after it holds the dielectric function at all frequencies, `kick_spectrum` |
| consistency | of `HotElectrons`: the relative difference of the heat capacity from the energies of the fields and that from their entropies, small for converged fields with enough bands |
| linear tetrahedron method | a sum over a mesh of wave vectors with each cell cut into six tetrahedra and the energies, or frequencies, linear inside each |
| held moments | of the DFT with spin: the magnetization of the input density kept at that of `magmoms` for the first steps of a computation from the free atoms, in which the total density alone is mixed, until the Hartree energy of the residual of the total density is below 0.27 eV per atom, 12 steps at most; `DFT.last["held_steps"]` counts them. See [The first moments and the magnetic state](../dft/magnetism.md#the-first-moments-and-the-magnetic-state) |
| Hessian label | the second derivatives of the energy of a frame of a training set with the positions of its atoms, 9N² numbers in eV/Å², without the part of a shift of all atoms together: `DFT(hessian=True)`. See [Hessian labels](../dft/hessian-labels.md) |
| phonons by perturbation theory, DFPT | the dynamical matrices of a crystal from the response of the electrons to displacements of the atoms of each wave vector, by density-functional perturbation theory, in the cell itself: `ElectronicStructure.phonons(supercell)` finds them at the wave vectors of a supercell and gives the `Phonons` of its force constants. See [Phonons by perturbation theory](../dft/dfpt.md#definition) |
| ELF | the electron localization function of Becke and Edgecombe, from the kinetic energy density of the bands, near 1 where electrons pair, ½ in the uniform gas: `ElectronicStructure.elf()`. See [Densities and potentials on the grid](../dft/fields.md#definition) |
| orbital-free DFT | density functional theory of the density of the electrons alone, whose kinetic energy is a functional of the density too, without orbitals: `OrbitalFreeDFT`. See [Orbital-free DFT](../dft/orbital-free.md) |
| reference density | of the kinetic functional of Wang and Teter, `OrbitalFreeDFT(reference_density=...)`: the density of the uniform electron gas whose linear response it has, by default the electrons of the cell over its volume. With `kinetic="ext-wt"` it follows from the density itself |
| free energy of exchange and correlation | of hot electrons, `DFT(functional="kdt16", electron_temperature=...)`: at each point that of the uniform electron gas at the density there and the temperature of the electrons (`"lda_gdsmfb"`, Groth et al. 2017) or with the gradient of the density too (`"kdt16"`, Karasiev et al. 2018), with an entropy of its own, `last["xc_entropy"]`. See [Free energies for hot electrons](../dft/functionals.md#free-energies-for-hot-electrons) |
| HSE06 | the hybrid of Heyd, Scuseria and Ernzerhof, `DFT(functional="hse")`: a quarter of the exchange of short range exact, screened by erfc(0.106 r)/r, the rest PBE. See [The HSE06 hybrid](../dft/functionals.md#the-hse06-hybrid) |
| r2SCAN | the meta-GGA of Furness et al. (2020), `DFT(functional="r2scan")`: exchange and correlation of the density, its gradient and the kinetic energy density of the bands, τ = ½ Σ f \|∇ψ\|² of each spin; with norm-conserving pseudopotentials and PAW datasets. See [The r2SCAN meta-GGA](../dft/functionals.md#the-r2scan-meta-gga) |
| relaxation of the moments | of the DFT with spin, `relax_moments`: proximal steps, fields that hold each moment near that of the field before by a penalty whose strength adapts, until minus the derivative of the energy by the moments vanishes, for fields that wander among magnetic arrangements of nearly one energy. See [DFT](../dft/dft.md) |
| rescue | of the DFT, `rescue=True`: a self-consistent field that did not converge started again with a smaller mixing, with the other preconditioner and with a relaxation of the moments, until one converges to the same tolerance. See [Rescuing a field](../dft/scf.md#rescuing-a-field) |
| spinor | a band of noncollinear spins or of spin-orbit coupling, of a spin-up and a spin-down part, holding one electron; `ElectronicStructure.spinors`. See [Electronic structure](../dft/electronic-structure.md) |
| magnetic group | of the DFT with noncollinear spin or spin-orbit coupling: the operations of the crystal that take the moment of each atom, an axial vector, to that of the atom it moves to, and those that reverse it joined with time reversal; `DFT(symmetry=True)` reduces the k-points by them and makes the magnetization symmetric as an axial vector. See [Noncollinear magnetism](../dft/noncollinear.md#noncollinear-magnetism) |
| magnetic anisotropy, force theorem | the energy of a magnet with its magnetization along one direction less that along another, by spin-orbit coupling; by the force theorem, `ElectronicStructure.magnetic_anisotropy`, the difference of the band free energies of spinors with spin-orbit coupling in the potential of one collinear field, its magnetization turned along each direction. See [Magnetic anisotropy](../dft/magnetic-anisotropy.md) |
| scalar-relativistic average | of a fully relativistic pseudopotential, the projectors of j = l + 1/2 and l − 1/2 of each l made one, weighted by 2j + 1, as Quantum ESPRESSO's `average_pp`: what `DFT` takes of such files without `spin_orbit` |
| spin spiral, generalized Bloch theorem | moments that turn by 2π **q** · **R** about z from the cell at the origin to the cell at **R**, flat or in a cone; without spin-orbit coupling its spinors take the spin up on the plane waves **k** − **q**/2 + **G** and the spin down on **k** + **q**/2 + **G**, so that the spiral of any **q** is computed in the cell of its atoms, the density and the fields in the frame that turns with it; `DFT(spin_spiral=q)`. `spiral_supercell` makes the supercell with the moments of the whole wave. See [Spin spirals](../dft/spin-spirals.md) |
| exchange interactions, Heisenberg model | the J of H = −Σ<sub>i≠j</sub> J<sub>ij</sub> **e**<sub>i</sub> · **e**<sub>j</sub> over the unit vectors of the moments, every pair counted twice, J > 0 ferromagnetic; of a ferromagnet from the energies of flat spin spirals on a mesh by their Fourier sum, with the spin-wave stiffness and the Curie temperature in the mean field and random phase approximations; `mdapy.properties.magnetism.exchange`. See [Exchange interactions](../dft/exchange.md) |
| star | the vectors that the symmetry operations of a crystal turn into each other. The wave vectors of a star, also with time reversal, have the same energies and frequencies, so that one of each star is computed; the neighbours of a star have the same distance and the same J, and a shell of one distance may hold several stars; `shells` of [`exchange`](../dft/exchange.md) |
| Dzyaloshinskii–Moriya interaction, spiralization | the energy of spin-orbit coupling that favours one sense of rotation of the moments in a crystal without inversion; for slowly varying moments the tensor D of the energy **n** · D **q** per cell of a flat spiral of small **q** whose moments turn about **n**, in meV Å, or per volume in mJ/m²; `mdapy.properties.magnetism.spiralization`. See [Dzyaloshinskii–Moriya interaction](../dft/dmi.md) |
| spin-wave stiffness | D of the energy of a spin wave of small **q**, ħω = **q** · D **q**, in meV Å²; `Exchange.stiffness`. See [Exchange interactions](../dft/exchange.md) |
| small components | of a fully relativistic PAW dataset, the small components of its all-electron partial waves (`PP_AEWFC_REL`): with `spin_orbit`, their density adds to the one-center charge and turns its magnetization, as in Quantum ESPRESSO. See [Noncollinear magnetism](../dft/noncollinear.md#spin-orbit-coupling) |
| multi-collinear gradient correction | of the DFT with noncollinear spins, PBE, PBEsol and HSE06: the gradient correction of exchange of each direction **e** of the sphere, that of the collinear spins of the magnetization along **e**, s = **m** · **e**, made into d/dx [x E(x s)] at x = 1 (s and its gradient scaled together) and averaged over the directions; the collinear correction wherever **m** is collinear, of either sign, and smooth where it vanishes and turns. MDAPY takes it where |**m**| is below 0.3 of the density and the collinear correction along **m** above 0.5, weighted smoothly between: there the average converges slowly and |**m**| has no kink. See [Noncollinear magnetism](../dft/noncollinear.md#noncollinear-magnetism) |
| smooth sign | of DFT with spin-orbit coupling, PBE and moments that start parallel: the magnetization along their direction that the gradient correction takes, \|**m**\| c (1 + s²/2 + 3s⁴/8 + 5s⁶/16) with c and s the cosine and sine of the angle between them, in place of Quantum ESPRESSO's sign of **m** along it (`lsign`), which jumps where **m** crosses it. See [Noncollinear magnetism](../dft/noncollinear.md#spin-orbit-coupling) |
| absolute magnetization | of the DFT with spin: the integral of the absolute value of the magnetization density over the cell, in Bohr magnetons, which also counts moments that cancel in `magnetization`; `DFT.last["absolute_magnetization"]`, the column `absolute` of the log. Below 0.05 for each atom started with a moment, the moments are lost: `DFT.last["moments_lost"]` |
| pools and band groups | of `DFT(comm=...)`: the processes, one GPU each, that compute a configuration together; the pools share its pairs of spin and k-point, as many as divide the processes without being more than the pairs, and the processes of each pool, a band group, share the plane waves of its bands: each holds a part of the basis of the eigensolver, the products over the plane waves summed over the group |
| NCCL | NVIDIA's library of collective communication between GPUs (`pip install nvidia-nccl-cu12`), loaded at run time when installed: the band groups of `DFT` pass their sums, transposes and shared blocks through it, each process on a GPU of its own; without it, MDAPY's own transport |
| memory pool | of the DFT on the GPU: the memory that the stream-ordered allocator of CUDA or HIP reserves from the device for the arrays of the runs, and reuses from one array to the next; a run gives back to the device at its end what the pool holds beyond the use of its steps. `DFT.last["gpu_memory"]` holds what was `in_use` by the arrays, `reserved` by the pool and in use on the `device` |

## Properties

| Name | Meaning |
|---|---|
| elastic constants | (6, 6) (GPa) in Voigt order xx, yy, zz, yz, xz, xy |
| stress–strain coefficients | the elastic constants of a crystal under pressure as the change of its stress per small strain, also called Birch coefficients; they fix the sound velocities, the moduli and the stability, and every function of MDAPY returns them. The second derivatives of the energy with respect to the Lagrangian strain differ from them by the pressure. See [Elastic constants under pressure](../properties/elastic-pressure.md#which-constants-these-are) |
| elastic constants of third order | (6, 6, 6) (GPa), the third derivatives of the energy per volume with respect to the Lagrangian strain: `ThirdOrderElasticResult.third`, from `third_order_elastic_constants` |
| mechanical stability | of a crystal, that every small homogeneous strain costs enthalpy: `ElasticResult.is_stable()`; against pressure, `PressureElasticResult.stability`, the smallest eigenvalue of the stress–strain coefficients (GPa), and `stability_limits()` |
| attempt frequency | of a thermally activated event in harmonic transition state theory, the product of the frequencies of the initial state over that of the stable modes of the saddle point (THz): `VineyardResult.prefactor`, from `vineyard_rate`, whose `rate(temperature)` multiplies it by exp(−barrier / k_B T); `prefactor="vineyard"` of `find_events` and `kinetic_monte_carlo` |
| elastic dipole | of a point defect, (3, 3) (eV): minus the volume times the stress it leaves in the box of the perfect crystal, positive for a defect that pushes the crystal apart: `ElasticDipoleResult.dipole`, from `elastic_dipole` |
| grain boundary energy | the energy a grain boundary adds to the crystal per area (J/m²), least over the translations of the grains and the atoms at the boundary: `GrainBoundaryResult.energy`, from `grain_boundary_energy`. See [Grain boundary energy](../properties/grain-boundary-energy.md) |
| excess volume | of a grain boundary: the volume it adds to the crystal per area (Å): `GrainBoundaryResult.excess_volume` |
| atoms at a grain boundary, [n] | the atoms at a grain boundary beyond whole lattice planes, as a fraction of a plane from 0 to 1: `GrainBoundaryStructure.excess_atoms`, from `grain_boundary_search`. See [Grain boundary structure search](../properties/grain-boundary-search.md) |
| annealing | molecular dynamics at a high temperature that ends with cooling, so that atoms find a structure of lower energy, as in `grain_boundary_search` |
| finite-size correction | of a charged defect: what is added to the energy of its cell to give that of one defect in an endless crystal, the energy of the point charge with its images and background in the dielectric medium, and the alignment of the potential: `FiniteSizeResult`, from `finite_size_correction`. See [Charged defects](../properties/charged-defects.md) |
| band filling | of a charged defect: the electrons of the cell above the conduction band minimum of the crystal and the holes below its valence band maximum, which are no charge of the defect; `band_filling` |
| site potential | the electrostatic potential energy of an electron averaged around an atom with a narrow Gaussian, `VolumetricField.at(positions)` (eV); its difference between a cell with a defect and the perfect crystal shows the potential of the defect |
| formation energy | of a point defect in a charge state, the energy to make it from the perfect crystal with atoms from their reservoirs and electrons at the Fermi level (eV): `DefectFormationResult`, from `defect_formation_energy` |
| charge transition level | the Fermi level at which two charge states of a defect have the same formation energy (eV above the valence band maximum): `TransitionLevelsResult.level`, from `charge_transition_levels` |
| Huang–Rhys factor | of an optical transition of a defect: the mean number of phonons it makes at 0 K, the sum over the modes of E q²/2ħ²: `HuangRhysResult.total`, from `huang_rhys`, that of each mode `partial`. See [Luminescence of defects](../properties/luminescence.md) |
| Debye–Waller factor | of an optical transition: the part of the zero-phonon line in the spectral function, exp(−S) at 0 K with the Huang–Rhys factor S: `HuangRhysResult.debye_waller()`; its part in the luminescence, where each photon counts with the cube of its energy, is larger, `LineshapeResult.zero_phonon_weight` |
| zero-phonon line | the line of an optical transition that makes no phonon (eV) |
| positron lifetime | the mean time until a positron in a solid annihilates with an electron (ps), longer where the electrons are fewer, as in a vacancy: `PositronLifetimeResult.lifetime`, from `positron_lifetime`. See [Positron lifetimes](../properties/positron-lifetimes.md) |
| superposition of atoms | the electron density and the potential of a solid as the sum of those of its free atoms; `positron_lifetime` finds the state of the positron in them |
| enhancement factor | the electron density at a positron over that without it, which its attraction raises: a function of the density and its gradient, given by the `functional` of `positron_lifetime` |
| trapping rate | of positrons in the traps of a kind: the concentration of the traps times their specific trapping rate (1/ns): `rates` of `positron_trapping` |
| ΔQ, ΔR | between the structures of two electronic states: the root of the sum of the squares of the displacements, with (amu<sup>1/2</sup> Å) and without (Å) the mass of each atom as weight: `DisplacementResult.delta_q` and `delta_r`, from `configuration_displacement` |
| configuration coordinate diagram | the energies of two electronic states along the straight path between their structures, against the mass-weighted distance Q (amu<sup>1/2</sup> Å): `ConfigurationCoordinateResult`, from `configuration_coordinate` |
| activation volume | of a thermally activated event, such as the jump of a vacancy: the tensor S ΔP of the compliance and the change of the elastic dipole from the initial state to the saddle point, (3, 3) (Å³), by whose product with a stress the barrier falls: `ActivationVolumeResult.volume`, from `activation_volume` |
| relaxation volume | of a point defect, the change of volume of a crystal free of stress around it; the tensor S P of the compliance and the elastic dipole, (3, 3) (Å³): `ElasticDipoleResult.relaxation_volume` |
| `force_constants` | second derivatives of the energy with respect to the positions of two atoms, (n, nS, 3, 3) (eV/Å²), between the atoms of a cell and of its supercell |
| `ForceConstants` | the force constants of a cell in a supercell, `second` and, if fitted, `third` and `fourth`, from forces, arrays or a file; `phonons()` returns the `Phonons` of the second order |
| `second` | of `ForceConstants`: the second order force constants, (n, nS, 3, 3) (eV/Å²), as the `force_constants` of `Phonons` |
| `third` | of `ForceConstants`: the third order force constants, (n, nS, nS, 3, 3, 3) (eV/Å³), third derivatives of the energy with respect to the positions of an atom of the cell and two atoms of the supercell |
| `cutoff_third` | of `force_constants`: the longest distance in Å between any two of three atoms whose third order force constants are fitted |
| `fourth` | of `ForceConstants`: the fourth order force constants, a `FourthOrder` with a (Q, 3, 3, 3, 3) array (eV/Å⁴) for Q groups of four atoms, fourth derivatives of the energy with respect to their positions |
| `cutoff_fourth` | of `force_constants`: the longest distance in Å between any two of four atoms whose fourth order force constants are fitted |
| `supercell_second` | of `ForceConstants`: the supercell of the second order force constants, if it is not that of third order; see `with_second` |
| free force constants | the components of the force constants that the symmetry of the crystal, the exchange of the two atoms and the sum rule leave; `parameters` of a fit by `force_constants` |
| displaced supercells | supercells of a crystal with atoms moved from their sites, whose forces give the force constants: one atom along an axis (`"finite"`) or every atom along a random direction, by plus and minus (`"random"`) |
| bond stiffness | springs along (`longitudinal`) and across (`transverse`) the bonds of crystals, of stiffness a polynomial of the length of the bond for each pair of elements in each shell of neighbors, from `bond_stiffness`; its `force_constants` give the phonons of any arrangement of the elements |
| shell | of `bond_stiffness`: the bonds no longer than its outer radius and longer than the radius before it, each with springs of their own |
| `FORCE_CONSTANTS` | phonopy's text file of force constants (eV/Å²), compact (the atoms of the cell) or full (every atom of the supercell); `ForceConstants.write`, `read_force_constants` |
| `FORCE_CONSTANTS_3RD` | the text file of third order force constants (eV/Å³) of ShengBTE; `ForceConstants.write_third`, `read_third_order` |
| `FORCE_CONSTANTS_4TH` | the text file of fourth order force constants (eV/Å⁴) of FourPhonon and ShengBTE; `FourthOrder.write`, `read_fourth_order` |
| frequencies | of vibrations, in THz; imaginary ones as negative numbers |
| wave vector `q` | in units of the reciprocal lattice vectors of the cell: `(h, k, l)` is h **b**1 + k **b**2 + l **b**3, with **a**i · **b**j = 2π δij |
| `mesh` | number of wave vectors along each reciprocal lattice vector, of a mesh through Γ |
| `equivalent` | for each atom, the first atom that symmetry makes it equivalent to |
| `symmetry` | whether phonons and elastic constants use the symmetry of the crystal, found by spglib: `True` or `False`; `None`, the default, means `True` |
| `gibbs_energy` | Gibbs energy per atom (eV), with the static energy, the free energy of the vibrations and the pressure times the volume |
| `free_energy` | Helmholtz free energy (eV); of the vibrations in `ThermalProperties`, with the zero-point energy |
| mode Grüneisen parameter | −(V/ω) dω/dV of a mode, from `Phonons.gruneisen` |
| unfolded phonons | the modes of a supercell, of an alloy or a crystal with a defect, on a path through the Brillouin zone of a small cell, each with its spectral weight there: `UnfoldedPhonons`, from `Phonons.unfold`. See [Unfolded phonons](../properties/phonon-unfolding.md) |
| longitudinal part | of a phonon mode: the part of its kinetic energy in the motion along the wave vector, 1 for a longitudinal and 0 for a transverse mode: `ModeParts.longitudinal`, from `Phonons.mode_parts`. See [Phonons](../properties/phonons.md#mode-parts) |
| participation ratio | of a phonon mode: 1/(n Σ P²) with P the part of each of the n atoms in its kinetic energy, 1 when all have the same part and 1/n when one atom moves, so that it is small for a localized mode: `ModeParts.participation_ratio`. See [Phonons](../properties/phonons.md#mode-parts) |
| irreducible representation | of the modes at a wave vector: how the modes of one frequency turn into each other under the symmetry operations of the crystal that keep the wave vector; at Γ with a Mulliken label such as T1u: `PhononIrreps`, from `Phonons.irreps`. See [Phonons](../properties/phonons.md#irreducible-representations) |
| self-consistent phonons | the phonons of the harmonic crystal whose density of the atoms gives the lowest free energy with the potential at a temperature, with quantum or classical statistics: `SelfConsistentPhonons`, from `self_consistent_phonons`. See [Self-consistent phonons](../properties/self-consistent-phonons.md) |
| free energy curvature | the second derivatives of the free energy of self-consistent phonons with respect to the mean places of the atoms: the static phonons of the crystal at the temperature, imaginary where it is not stable: `FreeEnergyCurvature`, from `SelfConsistentPhonons.curvature`. See [Free energy curvature](../properties/free-energy-curvature.md) |
| bubble | of the free energy curvature: the term of the third derivatives of the energy alone, which lowers the squared frequencies: `FreeEnergyCurvature.bubble` |
| thermal displacements | ⟨u<sub>α</sub>u<sub>β</sub>⟩ (Å²) of each atom of a crystal by its vibrations, with the zero point motion, (T, n, 3, 3), from `Phonons.thermal_displacements` |
| heat flux | the energy carried through a unit area per unit time by the atoms, (eV Å/ps) times the volume as LAMMPS's `compute heat/flux` gives it; the Green–Kubo conductivity integrates its correlation |
| Green–Kubo relation | a transport coefficient as the integral over time of a correlation in equilibrium: of the heat flux for the thermal conductivity (`green_kubo`), of the stress for the viscosity (`viscosity`) |
| shear viscosity | the shear stress in a flowing liquid over the rate of shear (mPa s): `Viscosity.shear`, from `viscosity`. See [Viscosity of liquids](../properties/viscosity.md) |
| bulk viscosity | the part of the pressure of a liquid proportional to the rate at which its volume changes (mPa s): `Viscosity.bulk`, from `viscosity` |
| `kappa` | thermal conductivity (W/(m K)), (T, 3, 3), of the phonons in the relaxation-time approximation or by the direct solution, from `thermal_conductivity` |
| `thickness` | of a sheet: the thickness (Å) over which its thermal conductivity is taken, an argument of `thermal_conductivity`, such as the 3.35 Å between the layers of graphite. See [Two-dimensional materials](../properties/sheets.md#thermal-conductivity) |
| `gamma` | of `ThermalConductivity` and `PhononLineShapes`: the imaginary part of the self energy of each mode by three-phonon scattering (THz), half its linewidth |
| `gamma_four` | of `ThermalConductivity`: the same as `gamma`, by four-phonon scattering (THz). It is zero without `four_phonons` |
| four-phonon scattering, `four_phonons` | collisions in which one phonon splits into three, three merge into one, or two turn into two others, from the force constants of fourth order; an argument of `thermal_conductivity`. See [Masses, boundaries and the full solution](../properties/heat-transport.md#four-phonons) |
| self energy, `self_energy` | of a phonon: Δ − iΓ (THz) as a function of the frequency, by which its scattering shifts (Δ) and broadens (Γ) its line; the bubble diagram of the third order force constants in `PhononLineShapes`, from `line_shapes`. See [Line shapes of phonons](../properties/phonon-line-shapes.md) |
| `shift_bubble` | of `PhononLineShapes`: the shift of a phonon at its harmonic frequency by the bubble alone (THz), without the fourth order and the thermal expansion. See [Line shapes of phonons](../properties/phonon-line-shapes.md#what-the-shift-contains) |
| spectral function of a phonon | the shape of the line of a mode, with an integral of one: `PhononLineShapes.spectral`. See [Line shapes of phonons](../properties/phonon-line-shapes.md#definition) |
| `gamma_masses`, `gamma_boundary` | of `ThermalConductivity`: the same as `gamma`, by the different masses of the atoms at one site and by the boundaries of the sample (THz) |
| `mass_variances` | the variance of the mass at a site of a crystal over the square of its mean, of isotopes or of an alloy; an argument of `thermal_conductivity` and a function of `mdapy.elements` |
| `lifetimes` | of phonons (ps), 1/(4π γ) with the sum γ of `gamma`, `gamma_four`, `gamma_masses` and `gamma_boundary` |
| direct solution | the linearized Boltzmann equation of the phonons solved with the whole collision matrix, where collisions also pass heat on: `thermal_conductivity(method="direct")`. See [Masses, boundaries and the full solution](../properties/heat-transport.md#direct-solution) |
| `mean_free_paths` | of phonons (Å): the group velocity times the lifetime, or what replaces it in the direct solution, a vector for each mode |
| coherences, `kappa_coherences` | the heat that waves carry between two modes of one wave vector, in the Wigner formulation (W/(m K)). See [Masses, boundaries and the full solution](../properties/heat-transport.md#coherences) |
| `sigma` | the width of a Gaussian in the units of what it spreads, THz for frequencies |
| `thermal_expansion` | volumetric thermal expansion coefficient (1/K) |
| `bulk_modulus` | isothermal bulk modulus (GPa) |
| `young_modulus` | stress over strain of a stretch along a direction with no stress across it (GPa); without a direction, that of a polycrystal |
| `poisson_ratio` | contraction along a `transverse` direction over the stretch along another; without them, that of a polycrystal |
| `linear_compressibility` | relative shortening along a direction per unit of hydrostatic pressure (1/GPa) |
| `universal_anisotropy` | the universal anisotropy index of elastic constants: zero for an isotropic crystal, positive otherwise |
| stress fluctuations | elastic constants from one run at constant volume: the mean Born term, minus V/kT times the covariance of the virial stress, plus the kinetic term; `md_elastic_constants(..., method="fluctuation")` |
| `direction`, `normal`, `transverse` | of elastic constants: a vector (3,) or vectors (N, 3) in the axes of the box, of any length; the direction of a stretch or shear, the normal of the plane sheared, the direction of a contraction across a stretch |
| `extreme` | `"min"` or `"max"`: the smallest or largest value of a quantity of two directions over the second |
| isothermal, adiabatic | elastic constants at constant temperature, and at constant entropy (those of sound waves) |
| `errors` | standard errors of the means of a molecular dynamics result, from block averages, in its units |
| about the center of mass | of the moving reductions of `SpatialBinning`: the velocities of the atoms of a bin less the velocity of its center of mass, so that the motion of the bin as a whole counts as no heat and no stress |
| non-analytic correction, LO-TO splitting | the long-range dipole-dipole forces of a polar crystal added to its phonons from the Born effective charges and the dielectric tensor, which part the longitudinal from the transverse optical modes at Γ (`Phonons.with_dielectric`). See [Phonons](../properties/phonons.md#results) |
| infrared intensity | of a mode at Γ: the square of the change of the dipole of the cell along its normal coordinate, from the Born effective charges, e²/amu (`Phonons.infrared_intensities`). See [Phonons](../properties/phonons.md#results) |
| dielectric tensor, Born effective charges | the response of the electrons of an insulator to a homogeneous electric field by density-functional perturbation theory: ε∞ with the ions held fixed, and the force on each atom per unit of the field, in e (`DielectricResponse`, from `ElectronicStructure.dielectric`). See [Dielectric response](../dft/dielectric.md#definition) |
| dielectric function | the dielectric tensor at the frequency of light; its imaginary part absorbs, and the refractive index, the reflectivity and the absorption coefficient follow from it (`DielectricFunction`, from `ElectronicStructure.dielectric_function`). See [Optical spectra](../dft/dielectric-function.md) |
| energy loss, plasmon | the energy that a fast electron or an X-ray photon leaves with the valence electrons of a crystal at a momentum transfer **q**: the loss function −Im 1/ε(**q**, E), whose sharp peak is the plasmon, the oscillation of all electrons together (`EnergyLoss`, from `ElectronicStructure.energy_loss`). See [Energy loss at finite momentum](../dft/energy-loss.md) |
| dynamic structure factor of the electrons | S(**q**, E) in 1/eV per cell, the probability that the electrons of a cell take up the momentum **q** and the energy E; X-rays and fast electrons measure it (`EnergyLoss.structure_factor`). That of the atoms is `DynamicStructureFactor` |
| RPA energy, exact exchange | the energy of a cell in which the exchange and the correlation of the functional are replaced by the exact exchange of the occupied bands and the correlation in the random-phase approximation, which follows from the response of independent electrons at imaginary frequencies and contains the van der Waals attraction; written (EXX+RPA)@PBE for the bands of PBE (`RPAEnergy`, from `ElectronicStructure.rpa`). See [Exact exchange and RPA energies](../dft/rpa.md) |
| quasiparticle energy, GW | the energy at which a crystal gives up an electron of a band or takes one, and so what photoemission measures; the difference of the two at the edges is the band gap. In the GW approximation it follows from the exact exchange and the screened response of the other electrons, starting from the bands of a functional (G<sub>0</sub>W<sub>0</sub>@PBE) (`QuasiparticleEnergies`, from `ElectronicStructure.gw`). See [Quasiparticle energies with GW](../dft/gw.md) |
| renormalization Z | the share of an added or removed electron that stays in the quasiparticle; the rest goes into excitations of the other electrons (`QuasiparticleEnergies.renormalization`). See [Doubtful energies](../dft/gw.md#doubtful-energies) |
| free carriers, plasma frequency, damping | the electrons at the Fermi surface of a metal, which a field accelerates; ω<sub>p</sub>² measures how many there are and how light, and the damping ħ/τ how fast they lose their momentum. See [Optical spectra](../dft/dielectric-function.md#the-damping-of-a-metal) |
| dynamical matrix | the second derivatives of the energy of a cell by the displacements of two of its atoms that turn from cell to cell with a wave vector **q**, the Fourier sum of the force constants; divided by the masses, its eigenvalues are the squares of the frequencies of the phonons at **q** |
| small group of a wave vector | the operations of a crystal that take a wave vector **q** to itself to within a reciprocal lattice vector; with those that take it to −**q**, which time reversal brings back, they relate the wave vectors of the electrons and the displaced atoms of the response at **q**, so that `ElectronicStructure.phonons` solves only those they do not relate. See [Electronic structure](../dft/electronic-structure.md#results). |
| NEMD | nonequilibrium molecular dynamics: a hot and a cold bath drive heat through a crystal, and the heat flux over the gradient of temperature between them is the thermal conductivity, `nemd` |
| HNEMD | homogeneous nonequilibrium molecular dynamics: each atom pushed by a small field through its virial, so that heat flows along the field; the mean flux over the field is the thermal conductivity, `hnemd` |
| convective | of HNEMD: the energy each atom carries, $\sum_i E_i \mathbf v_i$, part of the field and of the heat flux, `hnemd(..., convective=True)` |
| switching, λ | of `Switch`: the potential of a run turned into another, the forces of (1 − λ) times the one and λ times the other, λ going from `start` to `stop` along the run; the integral over λ of the difference of their energies is the difference of their free energies |
| Einstein crystal | atoms tied each to its own site by a harmonic spring, `Springs`, whose free energy is known: the reference of the free energy of a solid |
| Uhlenbeck–Ford model | `UhlenbeckFord`, the soft repulsion −ε ln(1 − exp(−r²/σ²)) of finite reach, whose free energy is known: the reference of the free energy of a liquid |
| `heat_capacity` | heat capacity per atom (eV/K): at constant volume of the vibrations, at constant pressure in the quasi-harmonic approximation |
| pressure-temperature diagram | The stable phase of one element at each pressure and temperature, from the free energies of its phases: `pressure_temperature_diagram`, its boundaries with their slopes by the Clausius-Clapeyron relation. |
| convex hull, energy above the hull | at 0 K, the lowest formation energy that a mixture of phases reaches at each composition, and how far a phase lies above it (eV/atom); a phase on the hull is stable: `PhaseStability.above_hull`, from `phase_stability`. See [Stability of phases at 0 K](../properties/phase-stability.md) |
| stability region | the chemical potentials of the elements at which a phase is stable, a polytope: `StabilityRegion`, from `PhaseStability.stability_region` |

## Analysis

| Name | Meaning |
|---|---|
| `Result` | Base class of the objects returned by analyses. |
| reference | A reference configuration, for example in atomic strain analysis. |
| unwrapped positions | Positions moved by whole periodic images so that no cluster or molecule is cut by the periodic boundaries, or, along a trajectory, so that atoms move continuously through them; with an `image` column, the positions plus the image flags times the lattice vectors. |
| spline | A curve through values, cubic between neighboring points, whose first and second derivatives are continuous; `Spline` along a line and `GridSpline` on a grid. |
| least squares | A fit that makes the sum of the squared residuals, the values less the curve, as small as it can, each weighed by 1/σ² when the values have standard deviations σ; `fit_polynomial`, `fit_surface`, `fit_curve`. |
| equation of state | The energy of a crystal as a function of its volume, of four parameters: the energy and the volume at the minimum, the bulk modulus there and its derivative with respect to the pressure; `fit_eos`. |
| lag | The number of frames between two frames of a trajectory. |
| time average | The mean of a quantity over the frames of a trajectory, of each atom for a column of the atoms. |
| time series | A quantity in each frame of a trajectory, such as a column reduced to one number. |
| reduction | One number from the values of a column of the atoms, such as their mean or sum; `reduce` and its `OPERATIONS`. |
| histogram | The counts of the values of a column in bins of equal width. |
| frame difference | The change of a column of each atom from a reference frame, the atoms matched by id; the column `<name>_change`. |
| frozen value | The value a column has in a reference frame, given to the atoms of another by `freeze`; the column `<name>_frozen`. |
| smoothed trajectory | The frames of a trajectory with their positions and other real numbers averaged over a window of frames about each. |
| trajectory line | The path of an atom over the frames of a trajectory, followed through the periodic boundaries. |
| drift | The motion of the center of mass of all the atoms, or of some, over a trajectory; `remove_drift` moves each frame to keep the center of mass where it is in a reference frame. |
| space group | the operations that map a crystal onto itself, from `SpaceGroup`: `number` (1 to 230), `symbol` (Hermann–Mauguin), `rotations` and `translations` (Cartesian, Å) |
| spanning cluster | A cluster that joins a periodic image of itself through its bonds, so that it has no unbroken position. |
| shell, center | Of a Voronoi analysis: a center is an atom chosen by its Voronoi index, such as that of an icosahedron, and its shell the atoms across the faces of its cell that count; `VoronoiConnections`. |
| interpenetrating | Two centers, each in the shell of the other. Centers that are not neighbors are connected by a vertex, an edge or a face, by 1, 2 or 3 atoms that both shells hold. |
| ring | A closed path of bonds through distinct atoms; a shortest-path ring has no two atoms closer through the network than along it. |
| covalent bond | A pair of atoms closer than the sum of their covalent radii and 0.45 Å, as pictures draw them. |
| bond length distribution | The counts of the lengths of the bonds of a topology, each measured to the nearest periodic image, in total and for each pair of elements. |
| magnetic structure factor | the structure factor with each atom weighed by its magnetic moment, (1/N) \|Σ m_j exp(i q · r_j)\|² (μB²), which peaks where a magnetic order scatters: `StructureFactor(weight=...)` |
| isosurface | The surface where a field over the box, such as a binned property of the atoms, equals a level; it bounds the regions where the field is above it. |
| voxel | A cell of a grid that divides the box along its vectors, with the value of a field. |
| crystal cluster | Neighboring atoms of one structure whose neighbors map onto each other by rotations of the lattice: one region with one lattice frame, as the dislocation analysis joins them. |
| ideal vector | The vector between two atoms in the perfect, unstrained crystal, in the lattice frame of a crystal cluster. |
| spatial correlation function | The mean of one property of the atoms at a place times another at a distance r from it, ⟨P₁(0) P₂(r)⟩; of two properties equal to 1, the radial distribution function. |
| elastic strain | The strain of the lattice about an atom of a crystal against the ideal crystal of given lattice constants, from the deformation gradient that maps the ideal vectors onto its neighbors; it leaves out the slip of dislocations. |
| good tetrahedron | A tetrahedron of the Delaunay tessellation whose six edges have ideal vectors that add up to zero around each face: crystal there maps onto the perfect lattice. |
| interface mesh | The triangles between the good tetrahedra and the rest, on which Burgers circuits run. |
| Burgers circuit | A closed path along the edges of the interface mesh; the sum of the ideal vectors of its edges is the Burgers vector of the dislocations it encloses. |
| defect mesh | The surface around the defects that are not dislocations: the interface mesh without the triangles the lines took, closed over their free ends. |
| dislocation core, core atoms | The bad crystal the Burgers circuits of a dislocation line enclose: the tetrahedra that are not good and not empty space behind the triangles of the interface mesh the circuits took. Its core atoms are the atoms at their corners, of any structure. |
| differential displacement | How far a column of atoms along a dislocation line moved relative to a neighboring one, against the perfect crystal, less whole Burgers vectors; `DifferentialDisplacement`. Its screw part is along the line, its edge part along the edge part of the Burgers vector. |
| Nye tensor | The density of dislocations at an atom in 1/Å: component [i, j] is the Burgers vector along i, per area, of the lines along j; `NyeTensor`. |
| correspondence | Of an atom, the matrix that takes the vectors to its neighbors to those of the perfect crystal: the inverse of the elastic deformation gradient. |
| prismatic loop, glide loop, faulted loop | A dislocation loop whose Burgers vector leads out of its plane, so that it encloses a plane of interstitials or vacancies; one whose Burgers vector lies in its plane; and one that encloses a stacking fault, such as the Frank loop 1/3⟨111⟩ of fcc. `insert_dislocation_loop` builds all three. |
| stacking-fault tetrahedron | A cluster of vacancies in an fcc crystal: four faces of stacking fault with a stair-rod dislocation along each of the six edges; `insert_stacking_fault_tetrahedron`. |
| disregistry | How far the plane of atoms above the glide plane of a dislocation moved relative to that below, along the glide plane: from 0 to the Burgers vector across the core; `disregistry`. |
| gamma surface | The energy per area of a crystal slipped along a plane by every vector in it, the atoms relaxed along the normal: the generalized stacking fault energy as a map; `gamma_surface`. |
| Peierls stress | The shear stress that moves a straight dislocation through the crystal at 0 K; the Peierls energy is the barrier to the next row of atoms without stress. `peierls_nabarro` gives their order of magnitude. |
| width of a dislocation core | The distance between the places where the disregistry reaches a quarter and three quarters of the Burgers vector. |
| flexible boundary | The outer atoms of a cell with a dislocation are not fixed but follow the inner ones as those of an infinite harmonic crystal would; `relax_dislocation`. |
| lattice Green function | The displacement of each atom of a harmonic crystal under a force on another atom, the inverse of the force constants. |
| family of Burgers vectors | The Burgers vectors of one kind, the same in any order and sign of their components, such as `1/2<110>` or `1/6<112>`. |
| CA file | OVITO's crystal analysis file: the box, the structures and their families of Burgers vectors, the crystal clusters, the dislocation lines with their junctions and the defect mesh, as `DislocationResult.write` writes it and `read_dislocations` reads it. |
| form factor | how strongly an atom scatters X-rays at a wave number, about its number of electrons at q = 0 and falling with q; `xray_form_factors` |
| velocity autocorrelation | the mean of **v**(t) · **v**(0) over atoms and time origins (Å²/ps²), whose integral over 3 is the diffusion coefficient; `VelocityAutocorrelation` |
| vibrational density of states | the vibrations per THz and atom of moving atoms, from their velocities, 3 in all, that of the phonons in a harmonic crystal; `VelocityAutocorrelationResult.dos` |
| intermediate scattering function | F(**q**, t), the correlation in time of the density at a wave vector, over the number of atoms; incoherent or self, that of each atom with itself; `DynamicStructureFactorResult.f`, `incoherent_f` |
| dynamic structure factor | S(**q**, ν) (1/THz), the spectrum of F(**q**, t), measured by inelastic scattering of neutrons and X-rays; `DynamicStructureFactor` |
| spin structure factor | S(**q**, ν) (μ<sub>B</sub>²/THz) of the magnetic moments, whose lines across the axis of the moments are the spin waves; `SpinStructureFactor` |
| magnon, spin wave | a wave of moments that turn about their axis one after the other, of energy hν; [`spin_waves`](../properties/spin-waves.md) and `Exchange.magnons` in linear theory, `SpinStructureFactor` from a run |
| linear spin-wave theory | the energy of a magnetic structure to second order in small turns of its moments, whose quanta are magnons that do not act on each other; exact at 0 K for a ferromagnet with exchange alone and the leading order in 1/S for others; `mdapy.properties.magnetism.spin_waves`. See [Spin waves](../properties/spin-waves.md) |
| magnetic form factor | the factor by which the neutron scattering of a magnetic ion falls with the length of **q**, because its magnetization has an extent; here that of its spin. See [Form factors](../properties/spin-waves.md#form-factors) |
| atomic jump | a change of the site of an atom of a crystal, as `AtomicJumps` finds it: an atom keeps its site until it is inside the core of another one. See [Atomic jumps](../analysis/jumps.md) |
| core (of a site) | a sphere around a site, by default of 0.4 times the distance to the nearest other site, into which an atom must move to change its site |
| recrossing, returns | the fraction of the changes of the nearest site that are no jumps, and of jumps that the next jump at one of their sites undoes; `AtomicJumpsResult` |
| self Van Hove function | G<sub>s</sub>(r, t), the density of the places atoms reach a time t after their start, given as the distribution of the distances, 4πr² G<sub>s</sub> (1/Å); `SelfVanHove` |
| non-Gaussian parameter | α₂ = 3⟨r⁴⟩ / (5⟨r²⟩²) − 1 of the displacements in a time, 0 when they are Gaussian and larger the more unevenly the atoms move; `SelfVanHoveResult.non_gaussian` |
| bond-orientational correlation | G<sub>l</sub>(r), how far the bonds of two atoms at a distance r are turned alike, by the harmonics q<sub>lm</sub> of the Steinhardt parameters: 1 in one crystal, 0 between environments that know nothing of each other; `BondOrientationalCorrelation`. |
| vibrality | The sum over the vibrations of a solid of the squared part of an atom in each, over the squared frequency: the mean square displacement of the atom at low temperature over k<sub>B</sub>T. Large where a glass is soft; `AtomicVibrations` measures it in a run. |
| athermal quasistatic shear | Shear in small steps with the energy minimized after each: deformation at 0 K, slower than any motion of the atoms. |
| current | Σ **v**<sub>j</sub> exp(−i**q** · **r**<sub>j</sub>), longitudinal along **q** and transverse across it, whose spectra show the phonons of a crystal; `DynamicStructureFactor(currents=True)` |
| `WaveVectors` | wave vectors that fit a periodic box, on a path, in shells of their length or given, in groups that are averaged |
| `resolution` | of a spectrum of a trajectory: the full width at half maximum (THz) of the Gaussian that broadens it, which sets the longest lag, 1.5 / `resolution` |
| scattering length | how strongly a nucleus scatters neutrons, in fm, the same at every q, different for each isotope and negative for some, as H and Ti; `neutron_scattering_lengths` |
| total scattering | the structure factor S(q) and the pair distribution function G(r) that X-rays or neutrons measure, each pair of elements weighted by their form factors or scattering lengths; `TotalScattering` |
| diffuse scattering | the intensity a crystal scatters between and around its Bragg peaks, from its chemical short-range order, antiphase domains and the displacements of its atoms, in a cube of reciprocal space; `DiffuseScattering` |
| reciprocal lattice units | r.l.u., the coordinates (h, k, l) of a wave vector q = 2π (h/a, k/a, l/a) of a cubic crystal of lattice constant a; Bragg peaks of a bcc crystal at h + k + l even, its B2 superstructure peaks at h + k + l odd, as H = (1 0 0) |
| Laue units | the diffuse intensity over the variance of the weights of the atoms, 1 on average for atoms of random kinds on the sites |
| reduced pair distribution function | G(r) = 4πρr[g(r) − 1], the Fourier transform of q[S(q) − 1], as total scattering experiments report it |
| powder diffraction | the intensity scattered by a powder of crystals at each angle 2θ, λ = 2d sin θ, with its Lorentz and polarization factors; `PowderDiffraction` |
| Lorentz factor | 1 / (sin²θ cos θ), how a powder spreads the intensity of each wave vector over its cone of 2θ; `lorentz` |
| polarization factor | 1 + cos² 2θ, how an unpolarized beam of X-rays scatters at 2θ; `polarization="unpolarized"`, none for a beam polarized normal to the plane of scattering or for neutrons |
| anomalous terms | f′ and f″, the change of the X-ray form factor of an element near its absorption edges, f(q) + f′ + i f″ in electrons at one energy, from tables such as those of Henke et al.; `anomalous` |
| Friedel pair | a wave vector q and its opposite −q, which real weights scatter alike; anomalous terms make a crystal without a center of symmetry scatter them differently, the Bijvoet difference |
| partial intensity | Re(A<sub>s</sub> A<sub>t</sub>\*) of the amplitudes of the atoms of elements s and t; any weights add them up, the intensity of q and −q; `DiffuseScatteringResult.partial` |
| powder profile | the intensity of a cube of reciprocal space around the origin averaged over the directions: its mean on spherical shells between the Bragg peaks and its sum over each family of Bragg peaks of the same h² + k² + l²; `PowderProfile`, from `DiffuseScatteringResult.powder` |
| non-uniform fast Fourier transform, NUFFT | the sums over atoms anywhere at the integer modes of a box, by spreading them onto a fine grid with a kernel and a fast Fourier transform of the grid, within a tolerance; `method="nufft"` |
| Laue picture | the spots that a single crystal makes in a beam with a wide band of energies, each reflection taking the energy it needs; `XrayBeam` with a `spectrum`. See [X-ray detector images](../analysis/xray-detector.md) |
| EXAFS | extended X-ray absorption fine structure: the oscillations of the absorption above an edge, by the waves of the electron that the neighbors scatter back to its atom; `EXAFS`. See [EXAFS](../analysis/exafs.md) |
| multiple scattering (EXAFS) | paths of the electron over two or more atoms before it returns; `multiple_scattering` of `EXAFS` |
| S0² | the constant factor, usually 0.7 to 1, by which the reaction of the other electrons to the hole weakens EXAFS; `amplitude` of `EXAFS` |
| taper | the smooth weight of the atoms, zero at the periodic faces of the box, that removes the streaks of these faces from a picture; `taper` of `DetectorDiffraction` |
| electron diffraction, SAED | selected area electron diffraction: the spots or rings that the electrons of a transmission electron microscope make on its screen, the reciprocal lattice vectors on the Ewald sphere; `ElectronDiffraction` |
| Ewald sphere | the sphere of radius 1/λ through the origin of reciprocal space, centered 1/λ along the zone axis, on which the vectors lie that scatter a beam of wavelength λ |
| zone axis | the direction of a beam through a crystal, along which the planes whose spots it shows lie; [uvw] of the cell |
| scattering factor of electrons | how strongly an atom scatters electrons at a wave number, in Å, falling with q faster than its form factor for X-rays; `electron_form_factors` |
| multislice method | the path of fast electrons through a sample: planes that change the phase of the wave by their projected potential, and free propagation from each to the next; `TransmissionMicroscopy` |
| bonding potential | what the bonds of a crystal change in its electrostatic potential: the density of a DFT calculation less that of free atoms, shared among the atoms; `BondingPotential` |
| exit wave | the wave of the electrons at the surface where they leave the sample, before the lens; `ExitWave` |
| HRTEM | high-resolution transmission electron microscopy: the interference image of the exit wave through the objective lens, which shows columns of atoms; `ExitWave.image` |
| convergent beam diffraction, CBED | the pattern of a beam focused on a point of the sample: a disk for each spot; `ConvergentBeamDiffraction` |
| defocus | how far the focus of a lens lies before the exit surface of the sample, positive for underfocus; `Lens` |
| spherical aberration, C<sub>S</sub> | the coefficient by which a lens bends rays at large angles too strongly, C30 of its wave front; `Lens` |
| contrast transfer function | how strongly, and with which sign, a weak phase of the sample at each wave appears in the image; `Lens.contrast_transfer` |
| STEM | scanning transmission electron microscopy: a focused probe goes from point to point over the sample, and detectors behind it count the electrons; `ScanningMicroscopy` |
| HAADF, ABF | the images of a high-angle annular dark-field detector, on which heavy atoms are bright, and of an annular bright-field detector inside the disk of the probe, on which light atoms show too; `Scan.image` |
| iCOM, iDPC | the phase of the sample integrated from the center of mass of the electrons behind it, or from the differences between the segments of a detector; `Scan.phase` |
| 4D-STEM | the diffraction pattern at every point of a scan; `Scan.patterns` |
| diffraction contrast | the contrast of defects in images from one beam of a crystal: the bent planes around a defect diffract more or fewer electrons; `DiffractionContrast` |
| two-beam condition | a tilt of the crystal at which only the transmitted beam and one reflection are strong; `DiffractionContrast.reflections` |
| excitation error | the distance s of a reflection from the Ewald sphere along the zone axis in 1/Å, positive inside the sphere, 0 at the Bragg condition; `excitation_error` |
| extinction distance | the thickness over which the electrons go from the transmitted beam to a reflection and back at the Bragg condition; `DiffractionContrast.extinction_distance` |
| atom probe tomography, APT | the analysis of a needle whose atoms leave one by one in a high field: the hits of the ions on a detector give the elements and, by a reconstruction, the positions; `mdapy.analysis.atom_probe`. See [Atom probe tomography](../analysis/atom-probe.md) |
| evaporation field | the field at which an atom leaves a surface as an ion (V/Å; 1 V/Å = 10 V/nm); `evaporation_fields` of `evaporate` |
| shank | the conical part of a tip below its cap; `shank_angle` of `cut_tip`, and `shank` of `evaporate` for its length |
| image compression factor, ξ | how far behind the center of the cap the point lies from which the hits on a detector are projected: 1 at the center, 2 at the opposite side of the sphere; `compression` of `reconstruct` |
| field factor | the voltage of a tip divided by its radius and its field; `field_factor` of `reconstruct` |
| weak-beam method | a dark-field image of a reflection with a large excitation error, in which only the strongly bent planes close to a dislocation are bright |
| frozen phonons | the average of the intensities over arrangements of vibrating atoms, each standing still while an electron passes; `vibrations`, or frames of a simulation |

## Pictures

| Name | Meaning |
|---|---|
| coordination polyhedron | The convex hull of the neighbors of an atom, such as the octahedron of oxygen about the titanium of a perovskite. |
| vector arrow | An arrow drawn from an atom along a vector of it, such as its displacement, velocity or force: a shaft and a head 2.5 times as wide and 4.5 times as long as the radius of the shaft. |
| color column | The `color` column of a system, (N, 3) sRGB from 0 to 1, that `color_coding`, `color_by_type` and `assign_color` set and `render` draws by default; a `radius` column likewise sets the radii. |
| colormap | A map of values to colors, one of `COLORMAPS`: rainbow, viridis, magma, jet, hot, blue_white_red and gray as OVITO computes them, plasma and coolwarm, and `labels` for discrete values. |
| label colors | `LABEL_COLORS`, twelve distinct colors given in turn to the values of a column colored by type or through the discrete colormap `labels`. |
| type colors | `TYPE_COLORS`, nine colors given in turn to atom types without elements, named `Type 1`, `Type 2` and so on by `atom_names` when drawn. |
| global illumination | Light that reaches a surface after bouncing off others, as the shiny style of pictures traces it. |
| showing a picture | `show_image` puts a picture from `render`, or a file, on the page of a notebook. |
| style of a picture | Its lights, shadows, occlusion and outlines together: fast (as the viewports of OVITO), matte (as its Tachyon renderer), shiny (after its OSPRay renderer) or flat (outlined, as ASE draws atoms). |
| highlight | The light of a lamp mirrored by a surface toward the viewer: a bright spot on a sphere. |
| metalness | From 0 to 1, how much a surface behaves as a metal: it reflects less light diffusely and its highlights take its color. |
| soft shadow | A shadow cast by a light of some size: dark where all of the light is hidden, fading where part of it is. |

## MLIP

| Name | Meaning |
|---|---|
| training set | Frames with reference energies, forces and virials, usually from DFT, in extended XYZ, to fit a machine-learned potential. |
| SOAP | The smooth overlap of atomic positions: the power spectrum of the Gaussian density of the neighbors of an atom, a descriptor of its neighborhood that does not change when it is turned, moved or reordered. |
| MIRAP | the Moment-Invariant Radial–Angular Potential of mirap: invariants of the moments of the neighbors of each atom by distance and direction, fed to a network, with optional message layers that pass features of the neighbors and composition experts mixed by the fractions of the elements; `MIRAP` reads its model files |
| composition experts | several sets of weights of some layers of a MIRAP network, mixed into one by weights that a small gate network computes from the fractions of the elements of the system |
| message layer | of MIRAP: a layer that adds to the features of each atom those of its neighbors within its cutoff, so that an energy reaches farther than the cutoff |
| descriptors | (N, dim) per-atom inputs of the network of a machine-learned potential, such as those of `NEP.descriptors` and `MIRAP.descriptors` |
| structure descriptor | The mean of the descriptors of the atoms of a frame, one point per frame. |
| farthest point sampling | Choosing points one by one, each the farthest from those chosen before. |
| principal components | The directions along which a set of points, such as structure descriptors, spreads most; `principal_components` projects the points onto them. |
| label (of a training set) | A reference energy, force or virial of a frame, usually from DFT, that a model is trained to predict. |
| parity plot | The predictions of a model against the labels, one point each; on the diagonal where they agree. |
| committee | Several models of one system, such as models trained with other seeds; the spread of their predictions marks where they were not trained enough. |
| model deviation | The largest over the atoms of a frame of the spread of the forces of a committee, as DP-GEN chooses frames by it. |
| novelty | The distance of a frame from the nearest frame of a training set in the space of descriptors. |
| active learning | Rounds of labels, training and molecular dynamics with the model, in which frames of these runs are labelled next: `ActiveLearning`. |
| extrapolation grade | Of an environment, the largest coefficient when it is written in the basis of the training environments that span the largest volume (MaxVol): up to 1 among them, above 1 outside. Of a frame, that of its worst atom. |
| `max_grade` | The extrapolation grade above which a run of active learning gives no more frames; None, the default without the program mirap, for a loop without grades. |
| `closest`, `hottest` | Of active learning: the least distance of two atoms, as a fraction of the sum of their covalent radii, and the highest temperature at which a run goes on. |
| `explore`, `starts` | Of active learning: the function that runs molecular dynamics with a model, and the structures it starts from. |
| validation | Of a potential, the comparison of properties it gives with those of a reference, each with a tolerance: `Validation`. |
| check | Of a validation, a function that gives numbers of a crystal with a calculator, with their unit and tolerance: `Check`. |
| state | Of a validation, a temperature, a pressure and the crystal or its liquid, at which checks run molecular dynamics. |
| reference | Of a validation, the calculator or the known numbers that a potential is compared with, normally the DFT of its labels. |
| QUESTS | A descriptor of the neighborhood of an atom from the distances to its nearest neighbors and between them, whatever their elements, and the measures of a set of descriptors made for it: entropy and information gain. |
| entropy of a set | How much of descriptor space a set of points covers, such as the descriptors of the atoms of a training set: zero when all are the same, the logarithm of their number when no two are close. |
| information gain | What a point adds to a set of reference points in descriptor space, the differential entropy of QUESTS: negative among them, positive away from them, where a model trained on them extrapolates. |
| generated structure | A small periodic cell of a training set made without a model, or a slab or cluster in vacuum: a random cell whose atoms, box and elements were moved while they raised the entropy of the descriptors of the set. |
| entropy of a generated set | Half the logarithm of the determinant of the covariance of the scaled descriptors of its atoms, the entropy in nats of a Gaussian of them, which `generate_structures` raises with each structure it keeps and gives in `GeneratedStructures.entropy`. |

## Per-atom properties

Column names are lowercase snake_case. Vector quantities are stored in one
column of fixed-size arrays of length 3 and use the plural name.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `positions` | (3,) float64 | Å | positions |
| `velocities` | (3,) float64 | Å/ps | velocities |
| `forces` | (3,) float64 | eV/Å | forces |
| `element` | element | | chemical symbol |
| `type` | int32 | | LAMMPS atom type, starting at 1 |
| `id` | int64 | | atom ID, starting at 1 |
| `molecule` | int64 | | molecule ID (LAMMPS molecule-ID); from `ChemicalSpecies`, numbered from 1 by decreasing size |
| formula | str | | chemical formula of a molecule in Hill order, such as `H2O`, `CO2`, `H3N` |
| `type_label` | str | | name of the atom type, for example a force-field type |
| `mass` | float64 | amu | mass |
| `charge` | float64 | e | charge |
| `hirshfeld_charge`, `hirshfeld_moment` | float64, float64 | e, Bohr magneton | Hirshfeld's charge of an atom, its valence less the electrons of its share of the density, and with spin its share of the magnetization; each point shared in proportion to the densities of the free atoms (`DFT(hirshfeld=True)`) |
| `bader_charge`, `bader_volume`, `bader_moment` | float64, float64, float64 | e, Å³, Bohr magneton | Bader's charge, volume and moment of an atom: of the basin of the density around it (`DFT(bader=True)`, `ElectronicStructure.bader`) |
| `lowdin_electrons`, `lowdin_moment` | float64, float64 | 1, Bohr magneton | the electrons in the pseudo-orbitals of an atom and their moment, as Löwdin counted them (`ElectronicStructure.populations`) |
| `born_charges` | (3, 3) float64 | e | Born effective charge, the derivative of the force on an atom by a homogeneous electric field: the field along the rows, the force along the columns |
| `magmoms` | float64 or (3,) float64 | Bohr magneton | magnetic moment, a number along z or a vector; of a DFT with spin that of a sphere around the atom ([labels of the moments](../dft/constraints.md#labels-of-the-moments)) |
| `mforces` | float64 or (3,) float64 | eV/Bohr magneton | force on the magnetic moment, minus the derivative of the energy by it |
| `image` | (3,) int32 | | periodic image flags |
| `atom_name` | str | | name of the atom in its residue, as in PDB files, such as `CA` |
| `residue`, `residue_number` | str, int64 | | name and number of the residue of an atom, as in PDB files |
| `movable` | (3,) bool | | whether the atom may move along x, y, z (VASP selective dynamics) |
| `cna_structure`, `ptm_structure`, `ackland_jones_structure`, `diamond_structure`, `chill_plus_structure` | int8 | | structure type from an identification, named after the method; the result names the types |
| `grain` | int64 | | grain of an atom from `GrainSegmentation`, numbered from 0 by decreasing size; -1 for none |
| `planar_fault` | int8 | | planar fault type of fcc crystals from `PlanarFaults`: non-hcp, other hcp, intrinsic stacking fault, coherent twin boundary, multilayer stacking fault, extrinsic stacking fault |
| `csp` | float64 | Å² | centro-symmetry parameter |
| `cnp` | float64 | Å² | common neighbor parameter |
| `coordination` | int64 | | number of neighbors; `coordination_<element>` counts those of one element |
| `q4`, `q6`, … | float64 | | Steinhardt order parameters, with the options in the name: `q4_average`, `q4_voronoi`, `q4_average_voronoi`, `q4_voronoi_weighted` |
| `solid`, `solid_bonds` | bool, int32 | | whether an atom is solid-like, and its number of solid-like bonds (Steinhardt `solid=True`) |
| `cluster` | int64 | | cluster of bonded atoms (`ClusterAnalysis`) or network of connected centers, −1 for the other atoms (`VoronoiConnections`), numbered by decreasing size |
| `surface` | bool | | whether an atom lies on the surface of the solid (`SurfaceMesh`, `surface=True`) |
| `dxa_structure`, `dxa_crystal_cluster` | int8, int64 | | structure of an atom and its crystal cluster, −1 for none, in the dislocation analysis (`DislocationAnalysis`) |
| `dxa_core_atoms` | int64 | | the dislocation line whose core holds an atom, an index into the lines, −1 for none, with `core_atoms=True` (`DislocationAnalysis`) |
| `voronoi_volume`, `voronoi_coordination`, `cavity_radius` | float64, int64, float64 | Å³, , Å | volume and number of faces shared with atoms of the Voronoi cell, and the distance to its farthest vertex |
| `entropy` | float64 | k<sub>B</sub> | pair entropy fingerprint, with the options in the name: `entropy_average`, `entropy_local_density`, `entropy_average_local_density` |
| `temperature` | float64 | K | temperature of an atom and its neighbors |
| `lindemann` | float64 | | Lindemann index of an atom over a trajectory |
| `vibration` | float64 | Å² | mean square displacement of an atom from its mean position over a run (`AtomicVibrations`) |
| `displacement`, `displacement_magnitude` | (3,) float64, float64 | Å, Å | displacement of an atom from a reference, and its length (`AtomicDisplacement`) |
| `site`, `occupancy` | `index_dtype`, int64 | | the nearest reference site of an atom, and the number of atoms on it |
| `ptm_rmsd`, `ptm_interatomic_distance` | float64 | , Å | deviation from the best template of polyhedral template matching, and the distance between nearest neighbors of its lattice |
| `ptm_orientation` | 4 float64 | | rotation of the local lattice from its standard orientation, a quaternion (x, y, z, w) |
| `ptm_deformation_gradient` | 9 float64 | | elastic deformation gradient of the local lattice, by rows |
| `ptm_ordering` | int8 | | chemical ordering of the local lattice from polyhedral template matching |
| `sublattice`, `sublattice_spin` | int8, int8 | | sublattice of an atom of a bcc crystal, +1 on the corners of the cubic cells and −1 on their centers, and that times +1 or −1 for the group of its element, 0 for other elements (`SublatticeOrder`) |
| `sublattice_order`, `sublattice_domain` | float64, int8 | | the mean sublattice spin in a cube around the site of an atom, and its antiphase domain: +1 or −1 beyond the threshold, 0 between (`SublatticeOrder` with `radius`) |
| `shear_strain`, `volumetric_strain`, `d2min` | float64 | , , Å² | von Mises and volumetric atomic strain against a reference, and the non-affine squared displacement |
| `elastic_strain`, `elastic_volumetric_strain` | float64, (3, 3) and scalar | | elastic strain of an atom of a crystal against the ideal crystal, in the spatial frame, and a third of its trace |

## Parameters

| Concept | Name | Not used |
|---|---|---|
| cutoff radius (Å) | `cutoff` | `rc`, `r_cut` |
| cutoff per pair of elements | `cutoffs`, dict of (str, str) to float64 | `rc_dict` |
| kinetic energy cutoff of the plane waves of DFT (eV), as VASP's ENCUT | `encut` | `cutoff`, `ecutwfc` |
| largest spacing of a mesh of k-points (1/Å, 2π included), as VASP's KSPACING | `kspacing` | `kpoint_density`, `kdens` |
| first magnetic moments of the atoms of DFT (Bohr magnetons), numbers for collinear spins, (N, 3) vectors for noncollinear ones | `magmoms` | `magmom`, `starting_magnetization`, `noncolin`, `angle1`, `angle2`, `LNONCOLLINEAR` |
| moments of the atoms of DFT held at `magmoms` (vectors of noncollinear spins), and the strength of the hold (eV per Bohr magneton²) | `constrain_moments`, `constraint_strength` | `constrained_magnetization`, `lambda`, `I_CONSTRAINED_M` |
| magnetic moment of the cell of DFT held at a value (Bohr magnetons), a Fermi level for each spin | `total_magnetization` | `tot_magnetization`, `NUPDOWN`, `fixmagmom` |
| smearing of the occupations of DFT and its width (eV) | `smearing`, `sigma` | `ismear`, `degauss` |
| temperature of the electrons of DFT (K) | `electron_temperature` | `electronic_temperature`, `t_e`, `tel` |
| DFT+U of Dudarev: the pseudo-orbital and U (eV) of each element | `hubbard`, dict of str to (str, float64) | `ldau`, `hubbard_u`, `U` |
| spin-orbit coupling of DFT, on spinors with fully relativistic pseudopotentials | `spin_orbit`, bool | `lspinorb`, `LSORBIT`, `soc` |
| wave vector of a spin spiral of DFT, fractions of the reciprocal lattice vectors | `spin_spiral`, (3,) float64 | `LSPIRAL`, `QSPIRAL`, `qss` |
| preconditioner of the mixing of the density of DFT: Kerker's, or of the local density of states at the Fermi level | `preconditioner`, `"kerker"` or `"ldos"` | `mixing_mode`, `imix` |
| arithmetic of the self-consistent field of DFT: double, single then double, or by the GPU | `precision`, `"double"`, `"mixed"` or `"auto"` | `fp32`, `single_precision` |
| whose kernels DFT runs on the GPU: MDAPY's own, or the GPU libraries of the vendor throughout | `kernels`, `"mdapy"` or `"vendor"` | `backend`, `fft`, `library`, `use_cufft` |
| number of nearest neighbors | `num_neighbors` | `k`, `N`, `nnn` |
| number of atoms of a box that is built | `num_atoms` | `atoms`, `natoms` |
| number of atoms of each cluster, grain or ring | `sizes` | `size`, `cluster_size` |
| number of frames averaged | `num_frames` | `frames`, `nframes` |
| reach of the neighbors of a descriptor, its cutoff and the tail of its Gaussians (Å) | `reach` | `cutoff`, `r_cut` |
| folder of files read together | `directory` | `folder` |
| number of histogram bins | `bins` | `nbin`, `nbins` |
| upper limit of a distribution of distances (Å), of wave numbers (1/Å) | `cutoff`, `q_max` | `rc`, `r_max`, `k_max` |
| way of computing a quantity | `method` | `mode` |
| result for each pair or triplet of elements, ordered by atomic number | `partial[a, b]` with `pair(a, b)`; `partial[a, b, c]` (vertex `a`) with `triplet(a, b, c)` | `rdf_partial`, `adf` |
| random seed | `seed` (int64 or `numpy.random.Generator`) | `random_seed` |
| list of elements | `elements` | `element_list` |
| fractions of elements | `fractions` | `element_ratio` |
| crystal structure | `structure` | `lattice_type` |
| lattice constants (Å) | `a`, `c` | `lattice_constant` |
| crystal directions along the box vectors | `orientation` | `miller1`, `miller2`, `miller3` |
| number of periods along the box vectors | `repeat` | `nx`, `ny`, `nz` |
| atoms chosen by index or mask, or a number of them at random | `atoms=`, `count` | `index`, `num` |
| keep atoms by a condition, take them by index, order them | `System.filter`, `System.gather`, `System.sort` | `take`, `slice` |
| keep some columns, remove some, rename them | `System.select`, `System.drop`, `System.rename` | `keep`, `remove` |
| Burgers vector (Å), dislocation line and normal of the cut | `burgers`, `line`, `normal` | `b`, `xi`, `n` |
| elastic constants of a cubic crystal, (C11, C12, C44) or (6, 6) | `elastic` | `C11`, `C12`, `C44` |
| distance between the Shockley partials of a dislocation (Å) | `dissociation` | `partial_distance` |
| thickness of the fixed outer shell of a dislocation cylinder (Å) | `fixed` | `fix_width` |
| shells of neighbors of a lattice | `shells` | `nshell` |
| shells of neighbors, by distance or by number | `cutoff=(r1, r2, …)`, `num_neighbors=(n1, n2, …)` | `rc_list`, `shell_number` |
| seeds of grains, or their number | `grains` | `seed_number`, `seed_position` |
| prebuilt neighbor list | `neighbors=` (keyword-only) | |
| systems of a trajectory | `frames` | `pos_list`, `traj` |
| average over every time origin | `window` (bool) | `mode` |
| smallest Voronoi face (Å²), fraction of the cell's surface, shortest edge (Å) | `face_threshold`, `relative_face_threshold`, `edge_threshold` | `area_threshold` |
| neighbors that share a Voronoi face | `voronoi=True` | `use_voronoi` |
| neighbors weighted by the area of their face | `weighted=True` | `use_weight` |
| faces of the Voronoi cells | `faces=True` | |
| shapes of the Voronoi cells | `polyhedra=True` | `cell_info` |
| reduction over the atoms of a bin | `reduction` (`mean`, `sum`, `density`, `min`, `max`) | `operation` |
| keep the other atoms, the slab about a plane (Å) | `invert`, `width` | `reverse`, `slab_width` |
| a plane by Miller indices in the vectors of the box, or through a point | `miller=True`, `through` | `miller_indices`, `center` |
| nearest periodic image of a displacement | `minimum_image=True` | `minimum_image_convention` |
| radius of the probe sphere of a surface mesh (Å), smoothing steps | `radius`, `smoothing` | `probe_radius`, `smoothing_level` |
| regions of solid and empty space, voids among them | `regions=True` | `identify_regions` |
| atoms on the surface | `surface=True` | `select_surface_particles` |
| crystal of a dislocation analysis, longest Burgers circuit, edges more to follow a line, perfect dislocations only | `crystal`, `circuit_length`, `stretch`, `perfect_only` | `input_crystal_structure`, `trial_circuit_length`, `circuit_stretchability`, `only_perfect_dislocations` |
| sparseness of the points of dislocation lines, smoothing steps of the lines and of the defect mesh | `point_separation`, `smoothing`, `mesh_smoothing` | `line_point_separation`, `line_smoothing_level`, `defect_mesh_smoothing_level` |
| hcp of low c/a in a dislocation analysis | `low_ca_ratio` | `low_ca_ratio` |
| also the interface mesh of a dislocation analysis | `interface_mesh=True` | `output_interface_mesh` |
| also the atoms of the dislocation cores, and the line of each | `core_atoms=True`, `core_atoms` | `mark_dislocation_core_atoms`, the particle property `Dislocation` |
| arrows of vectors: the vectors, their scale, the radius of the shafts, color, point at the atom | `vectors`, `vector_scale`, `vector_radius`, `vector_color`, `vector_alignment` | `scaling`, `width`, `arrow_width`, `reverse` |
| polylines in pictures: the points, radius, color, cut at the periodic faces | `lines`, `line_radius`, `line_color`, `wrap_lines` | `width`, `wrapped_lines` |
| follow atoms through the periodic boundaries | `unwrap` (bool) | `wrapped`, `unwrapped` |
| reference configuration | `reference=` | `ref` |
| system whose atoms the frames of a trajectory move | `topology=` | `topology_file`, `data` |
| progress callback, cancellation | `progress=`, `cancel=` (keyword-only) | |
| interval between kept frames | `save_every` | `dump_freq`, `interval` |
| a log of a run, a minimization or the self-consistent field of DFT, and the interval of its rows | `log` (a path or a stream), `log_every`; the rows of molecular dynamics follow `thermo`, those of DFT are its steps | `logfile`, `log_file`, `verbose` |
| convergence of a minimization or a band | `max_force` (eV/Å), `max_stress` (GPa) | `fmax`, `ftol`, `etol` |
| the images of a band between its two states, and the constant of its springs (eV/Å²) | `images`, `spring` | `nimages`, `n_images`, `k`, `kspring` |
| how the box may relax | `cell` (`None`, `"isotropic"`, `"axes"`, `"full"`, `"c"`) | `relax_box`, `box_relax` |
| external hydrostatic pressure (GPa) | `pressure` | `press`, `p` |
| magnitude of an applied strain | `strain` | `delta`, `eps` |
| size of random displacements of atoms (Å) | `displacement` | `atom_pert_distance`, `sigma` |
| frames already chosen | `selected=` | `train_des`, `existing` |
| number of principal components | `count` | `n`, `n_components` |
| structures to look for, deviation above which an atom is other | `structures`, `rmsd_cutoff` | `check_fcc`, `rmsd_threshold` |
| also compute results that cost more: deformation gradients, chemical ordering, neighbors in template order, strain tensors, $D^2_\text{min}$, centers of mass and gyration of clusters | `deformation_gradient`, `ordering`, `template_neighbors`, `strain_tensor`, `d2min`, `center_of_mass`, `gyration` (bool), named after the result | `output_*`, `compute_*` |
| how atoms and bonds are drawn in a picture | `representation` (`"spheres"`, `"ball_and_stick"`, `"space_filling"`, `"licorice"`) | `model`, `drawing_method` |
| radii of the elements | `kind="display"`, `"covalent"`, `"vdw"` | `radius`, `radii_type` |
| bounces of light in a picture | `bounces`, `samples` | `depth`, `spp` |
| direction of the highlights, metals, light everywhere, lighting the colors as given | `highlight`, `metalness`, `base_light`, `srgb` | `spec_dir`, `metallic`, `emission`, `gamma` |
| where the rays of a picture are traced | `device` (`"cpu"`, `"gpu"`, `"auto"`) | `backend`, `use_gpu` |
| thickness of each grain of a bicrystal (Å), shift of its second grain along the boundary (Å) and atoms removed there | `thickness`, `translation`, `removed` | `size`, `shift`, `rbt`, `delete` |
| lattice planes of each crystal at an interface, distance between the crystals (Å), empty space (Å), and part of the strain that the film carries | `layers`, `gap`, `vacuum`, `film_share` | `film_thickness`, `separation`, `distance`, `strain_ratio` |
| whether the positions relax | `relax` (bool) | `relax_atoms`, `minimize` |
| INCAR tags, mesh of k-points, folder of POTCARs and the POTCAR of each element | `incar`, `kpoints`, `potcars`, `setups` | `params`, `kpts`, `pp_path`, `potcar_map` |
| command that runs a program, the folder it runs in | `command`, `directory` | `exe`, `workdir`, `label` |
| keep the wave functions between calls | `restart` (bool) | `istart`, `keep_files` |
| average of a polycrystal | `average` (`"voigt"`, `"reuss"`, `"hill"`) | `method` |

Boolean options are named positively, for example `include_self=True`.

## Names of functions and methods

- **Analyses** are classes named after what they compute, such as
  `CommonNeighborAnalysis`. Parameters are given to the constructor and
  validated there; `compute(system, ...)` returns a result object.
- **Changing a `System`** uses its methods, such as `with_columns`, `select`, `filter`
  and `sort`, which return a new `System`. Geometric
  transformations such as `replicate` and `wrap` are functions in
  `mdapy.transform`.
- **Building structures** uses `build_*` functions.
- **Reading and writing** uses `read`, `write` and `read_trajectory`.
- **Conversion** to other packages lives in `mdapy.interop`, as `to_*` and
  `from_*` functions.
- **Running a simulation** lives in `mdapy.simulation`: `MolecularDynamics`,
  `minimize`, `neb`, `dimer`, `ParallelTempering`, `temperature_ladder`,
  `thermal_velocities`, `set_pka`, the controls of a run in
  `mdapy.simulation.controls`, and Monte Carlo in `mdapy.simulation.monte_carlo`:
  `swap_monte_carlo`, `semi_grand_monte_carlo`,
  `grand_canonical_monte_carlo`, `spin_monte_carlo`, `find_events`,
  `kinetic_monte_carlo`, `vacancy_monte_carlo`. The rate theory of radiation damage,
  `cluster_dynamics`, is in `mdapy.simulation.rate_theory`.
- **Properties of materials** are functions in `mdapy.properties`, grouped by what
  they give, whatever the method: `defects`, `elastic`, `phonons`, `transport`,
  `thermodynamics`, `electronic` and `magnetism`, such as
  `mdapy.properties.elastic.elastic_constants`.
- `get_*` only reads a value; it never starts a computation.

Units and sign conventions are listed in
[Units and conventions](units.md).
