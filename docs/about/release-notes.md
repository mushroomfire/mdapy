# Release notes

## Unreleased

- New: more file formats. MDAPY writes [CIF](../reference/formats/cif.md) (in P1 or, with
  `symmetry=True`, with the space group) and [PDB](../reference/formats/pdb.md) files, and reads
  [vasprun.xml](../reference/formats/vasprun.md), [XDATCAR](../reference/formats/xdatcar.md) and
  [binary LAMMPS dumps](../reference/formats/lammps-dump.md#binary). Reading a CIF now also returns
  the site labels, charges, occupancies, displacement parameters, disorder groups and magnetic
  moments, reads magnetic CIF, and takes the operations of a space group named by its symbol.
  Reading a PDB returns chains, occupancies, temperature factors, charges and `ANISOU` records.
- New: [all ordered structures and magnetic orders](../structures/build/enumerate.md).
  `ordered_structures` lists every arrangement of elements and vacancies on the sites of a crystal up
  to a cell size, each one once, and `magnetic_orders` every collinear order of magnetic moments. The
  number of structures is known before any is made. Both return an `Enumeration`.
- New: [stability of phases at 0 K](../properties/phase-stability.md). `phase_stability` in
  `mdapy.properties.thermodynamics` builds the convex hull of compounds of any number of elements from
  their energies. Its `PhaseStability` has the energy above the hull, the decompositions and a table,
  and `stability_region` returns the chemical potentials of a stable phase as a `StabilityRegion`, for
  example for the formation energies of defects. `plot.convex_hull` and `plot.stability_region` draw
  them.
- New: [atomic jumps](../analysis/jumps.md). `AtomicJumps` in `mdapy.analysis` follows the atoms of
  a trajectory from site to site and returns the jumps, their mechanisms, the jump rates and the
  correlation factors, as an `AtomicJumpsResult`.
- New: [more crystal structures](../structures/build/crystals.md). `build_crystal` also builds
  L1<sub>0</sub>, D0<sub>3</sub>, L2<sub>1</sub>, D0<sub>19</sub>, D0<sub>22</sub>, A15, the Laves
  phases C14, C15 and C36, spinel, body-centered tetragonal, omega and NiAs. The new function
  `build_from_space_group` builds any crystal from its space group, lattice parameters and
  inequivalent atoms.
- New: [nanoparticles and nanowires](../structures/build/nanoparticles.md). `WulffShape` in
  `mdapy.build` computes the equilibrium shape of a crystal from its surface energies and cuts particles
  of a diameter or a number of atoms out of it. `build_nanowire` builds periodic wires with round,
  polygonal or faceted cross-sections, and `build_icosahedron` Mackay icosahedra.
- New: [nanotubes](../structures/build/nanotubes.md). `build_nanotube` in `mdapy.build` rolls
  graphene, boron nitride or another honeycomb layer into a single-walled tube of chiral indices
  (n, m), periodic along its axis.
- New: [bending and twisting](../structures/build/bending.md). `bend` in `mdapy.transform` wraps a
  sheet or wire onto an arc of a cylinder, up to a full circle, and `twist` turns its cross-sections
  about an axis.
- New: [interfaces of two crystals and twisted layers](../structures/build/matched-interfaces.md).
  `match_lattices` in `mdapy.build` lists the cells in which the surfaces of two crystals fit together
  within a strain and an area, each as a `LatticeMatch`. `commensurate_twists` lists the angles at which
  two layers of graphene, MoS₂ or another hexagonal or square lattice have a common cell, and the closest
  ones to a wanted angle. `build_interface` builds the two crystals or any number of layers in such a cell.
- New: [packing molecules](../structures/build/molecules.md). `pack_molecules` in `mdapy.build` fills a
  box, or a `Sphere`, `Cylinder` or `Block` in it, with water, mixtures or your own molecules without
  overlaps, by number or by density, also around a surface or a solute. `build_molecule` makes eleven
  small molecules (`MOLECULES`), among them SPC/E and TIP3P water with charges.
- New: [dislocation loops, voids and precipitates](../structures/build/loops-and-precipitates.md).
  `insert_dislocation_loop` in `mdapy.build` puts a flat loop of any Burgers vector and shape into a
  crystal, with interstitials or vacancies and the elastic displacements of the loop.
  `insert_stacking_fault_tetrahedron` makes a tetrahedron in an fcc crystal, and `insert_particle`
  puts a particle of another crystal in place of the atoms that were there.
- New: [nanoporous structures](../structures/build/porous.md). `build_porous` cuts a bicontinuous
  structure, such as dealloyed gold, out of any periodic solid with a random field or a gyroid,
  Schwarz P or Schwarz D surface, with an exact fraction of the atoms kept.
- New: [quasiparticle energies with GW](../dft/gw.md). `ElectronicStructure.gw` computes the band
  gap and the bands of semiconductors and insulators in the one-shot GW approximation, from all bands
  of the plane waves and at the exact frequencies, without a plasmon pole. It takes the limit of the
  cutoff itself and returns a `QuasiparticleEnergies` with the error of this limit. Any wave vector can be
  asked for. `gw_band_structure` computes the bands along a path as a `QuasiparticleBandStructure`, and
  `plot.quasiparticle_bands` draws them. Cells with Γ alone are computed in real arithmetic.
- New: [electric field gradients](../dft/field-gradients.md). The method `field_gradients` of
  `ElectronicStructure` computes the gradient at every nucleus with PAW datasets, as a
  `FieldGradients` with the principal values and axes, the asymmetry, the quadrupole coupling
  constants of NMR and, for iron and tin, the splitting of the Mössbauer line.
- New: [kinetic Monte Carlo of a vacancy](../simulation/vacancy-monte-carlo.md). `vacancy_monte_carlo`
  in `mdapy.simulation.monte_carlo` follows in seconds how an fcc, bcc or hcp alloy orders or precipitates,
  over billions of jumps, as a `VacancyMonteCarloResult`. `fit_vacancy_jumps` fits the barriers to a
  potential as a `VacancyJumpModel`, with its error in a `VacancyJumpFit`. Energies from a paper can be
  given instead. With `basins=True` a vacancy that goes back and forth between a few sites leaves them in
  one step.
- The random numbers of Monte Carlo and of the thermostats on the processor are drawn faster, with the
  same values.
- [`Hold`](../simulation/controls.md) works with a [`Deform`](../simulation/deformation.md), in MDAPY
  and in LAMMPS: the held atoms go with the box as it is stretched or sheared, without moving on
  their own.
- New: [EXAFS](../analysis/exafs.md). `EXAFS` in `mdapy.analysis.xray` computes the fine structure
  above an X-ray absorption edge from a structure or the frames of a simulation, with single scattering
  by all atoms and multiple scattering over two and three atoms. Its `EXAFSResult` has the parts of each
  element, `transform` returns the Fourier transform as an `EXAFSTransform`, and
  `plot.fine_structure` draws both.
- New: [spin waves](../properties/spin-waves.md). `spin_waves` in `mdapy.properties.magnetism`
  computes the magnons of a `SpinHamiltonian` in linear spin-wave theory, for ferromagnets,
  antiferromagnets, canted structures and spirals, with the Dzyaloshinskii–Moriya interaction,
  anisotropy and a field. Its `SpinWaves` return the bands (`MagnonBandStructure`), the density of
  states (`MagnonDOS`), the mean moments at low temperature (`MagnonMoments`) and the intensity of
  neutrons from a crystal or a powder (`MagnonScattering`, `MagnonSpectrum`), with the form factors of
  95 ions. `plot.magnon_spectrum` draws the intensity, and `plot.band_structure` and
  `plot.phonon_dos` also take magnons.
- New: [`OrbitalFreeDFT`](../dft/orbital-free.md#vacuum-and-the-reference-density) takes
  `kinetic="ext-wt"`, the functional of Wang and Teter as Sun and Chen extended it. Its reference
  density follows from the density of the electrons, so surfaces, expanded crystals and atoms need
  no `reference_density`. For aluminum the page compares it with Kohn-Sham DFT: the energies of
  expanded crystals are much better than with `"wt"`, the vacancy and the surface are not.
- New: [cluster dynamics of radiation defects](../simulation/cluster-dynamics.md) in
  `mdapy.simulation.rate_theory`. `cluster_dynamics` computes how vacancies and interstitials gather in
  voids and dislocation loops during irradiation and annealing, over hours and years, as a
  `RateTheoryResult` with densities, sizes and the swelling. `DefectClusters` describes the clusters by
  their energies, continued to large sizes by `capillary_law` or `loop_law`, and `Stage` the
  temperature and the dose rate. It runs on the processor.
- New: [object kinetic Monte Carlo of radiation defects](../simulation/object-monte-carlo.md) in
  `mdapy.simulation.monte_carlo`. `object_monte_carlo` follows the vacancies and interstitials of
  cascades, their voids and loops at their places, in a periodic box or a thin film, during
  irradiation and annealing, over seconds and hours. It takes the clusters of `cluster_dynamics` and
  the cascades as `DamageEvents`. The `ObjectMonteCarloResult` has the places, the numbers with their
  errors, and the `production` that a cascade leaves for `cluster_dynamics`. It runs on the
  processor.
- New: [phase boundaries of alloys](../properties/alloy-phase-boundaries.md) in
  `mdapy.properties.thermodynamics`. `alloy_free_energy` computes the free energy of a phase of two
  elements against its composition, as an `AlloyFreeEnergy`, and its `crossing` with another phase
  gives the `AlloyCoexistence`. `follow_phase_boundary` follows this equilibrium along the temperature, as
  an `AlloyPhaseBoundary`. Both run molecular dynamics at constant pressure in which atoms change their
  element, on the processor and on the GPU, with an EAM, a NEP or a MIRAP potential.
- New: [Monte Carlo of magnetic moments](../simulation/spin-monte-carlo.md). `spin_monte_carlo` in
  `mdapy.simulation.monte_carlo` computes the mean moment, the susceptibility, the heat capacity and
  the Binder cumulant of a magnet at given temperatures from a `SpinHamiltonian`, on the processor and
  on the GPU, as a `SpinMonteCarloResult`. With `direction` it holds the direction of the total moment
  and returns the torque, which gives the anisotropy at a temperature.
- [`SpinHamiltonian`](../simulation/spin-lattice.md#parameters) takes the exchange also as an
  `Exchange`, or bond by bond as numbers or 3 × 3 tensors, for each pair of types if you like. `dmi` adds
  the Dzyaloshinskii–Moriya interaction of bonds, and `anisotropy` and `axis` take a value for each
  type. [Molecular dynamics](../simulation/spin-lattice.md#bond-by-bond) moves the moments with all of
  these terms, on the processor and on the GPU.
- Fixed: in a box so thin that an atom is its own neighbor, the exchange of the atom with its image
  turned its moment in molecular dynamics, although this energy does not change, and the spin
  temperature counted it.
- New in `mdapy.properties.magnetism`: `binder_crossing` finds the Curie temperature where the Binder
  cumulants of two box sizes cross, as a `BinderCrossing`, and `sample_magnetization` runs the
  simulations for it.
- New: [Monte Carlo changes of element](../simulation/semi-grand-monte-carlo.md).
  `semi_grand_monte_carlo` in `mdapy.simulation.monte_carlo` lets atoms change their element at given
  chemical potentials, so that the composition adjusts to equilibrium, with an EAM, a NEP or a MIRAP
  potential. With `fractions` and `stiffness` it holds a fraction, also inside a miscibility gap, and
  returns the chemical potential there as a `SemiGrandMonteCarloResult`. The control
  `ChangeElements` makes the same changes during molecular dynamics. Both run on the processor and
  on the GPU.
- New: [exact exchange and RPA energies](../dft/rpa.md). `ElectronicStructure.rpa` replaces the
  exchange and correlation of a functional by the exact exchange and the correlation of the
  random-phase approximation, from all bands of the plane waves, for insulators and metals. The
  result is an `RPAEnergy`.
- New: [energy loss at finite momentum](../dft/energy-loss.md). `ElectronicStructure.energy_loss`
  computes what electron energy-loss spectroscopy and inelastic X-ray scattering measure of the
  valence electrons: the loss function with its plasmon and the dynamic structure factor, in the
  random-phase approximation or with an adiabatic LDA or GGA kernel, for cold and hot electrons, with norm-conserving and
  ultrasoft pseudopotentials and PAW datasets. The result is an `EnergyLoss`, which `plot.energy_loss` draws.
- New: [STM images](../dft/stm.md). `ElectronicStructure.stm` computes what a scanning tunneling
  microscope sees of a surface at a voltage, in the approximation of Tersoff and Hamann. Its
  `TunnelingScan` gives images at constant height and at constant current as a `TunnelingImage`,
  also for a magnetic tip, and `plot.stm` draws them. Each state is continued into the vacuum from
  2.5 Å above the surface, so the cutoff that is right for the energy is enough.
- New: `ElectronicStructure.local_dos` gives the [local density of
  states](../dft/stm.md#the-local-density-of-states) between two energies, a `VolumetricField`.
- New: [grand canonical Monte Carlo](../simulation/grand-canonical-monte-carlo.md).
  `grand_canonical_monte_carlo` in `mdapy.simulation.monte_carlo` lets the atoms of one element
  appear and disappear at a given chemical potential, such as argon on a surface, with any potential
  without magnetic moments, and returns a `GrandCanonicalMonteCarloResult`. The control
  `ExchangeAtoms` does the same during molecular dynamics with an EAM, a NEP or a MIRAP, such as
  hydrogen in a metal. A round tries many atoms at once and follows the distribution exactly, on the
  processor and on the GPU.
- New: [chemical potentials by insertion](../properties/insertion.md).
  `insertion_chemical_potential` in `mdapy.properties.thermodynamics` computes that of an element
  dissolved in a solid or a liquid by Widom's method, as an `InsertionChemicalPotential`, and
  `gas_chemical_potential` that of an atom in a gas of H<sub>2</sub>, N<sub>2</sub>, O<sub>2</sub>,
  He, Ne or Ar.
- New: [force-bias Monte Carlo](../simulation/force-bias.md). `force_bias_monte_carlo` in
  `mdapy.simulation.monte_carlo` brings atoms to equilibrium at a temperature by random moves that
  are drawn towards the forces, with any potential without magnetic moments, and returns a
  `ForceBiasResult`. The control `ForceBias` makes the moves between the steps of molecular dynamics,
  for example between the atoms that arrive on a film, on the processor, on many processes and on
  GPUs. Both record the temperature that the moves sample, which tells whether they are too long.
- New: [`kinetic_monte_carlo`](../simulation/kinetic-monte-carlo.md#basins) leaves groups of states
  joined by low barriers in one step with `basins`, where it jumped back and forth before. The time
  and the event that leads out are drawn from their exact distribution. The result has `left`, the
  state that the event of each step left, `jumps`, the events a step stands for, and `occupation`, the
  time spent in each state.
- Fixed: `find_events` and `kinetic_monte_carlo` could list an event twice, and so double its rate, when
  its saddle point is flat: two searches ended more than `distance` apart on the way to it. Two saddle points
  that lead to the same state are still two events.
- New: the images of electron microscopes can include the [bonds of the
  crystal](../analysis/electron-microscopy.md#bonds). `bonding_potential` of an `ElectronicStructure`
  returns what the bonds change in the electrostatic potential, from the density of a DFT calculation,
  as a `BondingPotential`. `TransmissionMicroscopy`, `ConvergentBeamDiffraction` and
  `ScanningMicroscopy` take it as `bonding`, on the processor and on the GPU, also with moving atoms.
- New: [laser pulses](../dft/laser-pulses.md). `laser_excitation` in `mdapy.properties.electronic`
  computes the energy that a crystal absorbs from a femtosecond laser pulse, by time-dependent
  density-functional theory in real time on NVIDIA and AMD GPUs, with LDA, PBE or PBEsol, without
  spin or with collinear moments, and with electrons that are hot at the start. A `LaserPulse` is
  linear, circular or elliptic, or comes from any vector potential. The `LaserExcitation` holds the
  energy, the work of the field, the electric current and the number of excited electrons at each
  step. The atoms stay at rest or move.
- New: `kick_spectrum` computes the dielectric function from the current after a sudden kick, with
  the response of the electrons to each other, as a `KickSpectrum`.
- The [skill for AI assistants](../getting-started/assistants.md) covers the features added since it
  was written, such as experiment images, Monte Carlo, orbital-free DFT, real-time TDDFT and positron
  lifetimes.
- The Monte Carlo functions `swap_monte_carlo`, `find_events` and `kinetic_monte_carlo`, and their
  results `SwapMonteCarloResult`, `EventCatalog` and `KineticMonteCarloResult`, are now in
  [`mdapy.simulation.monte_carlo`](../simulation/monte-carlo.md) and no longer in
  `mdapy.simulation`.
- New: [atom probe tomography](../analysis/atom-probe.md) in `mdapy.analysis.atom_probe`. `cut_tip`
  cuts a tip out of a crystal or an alloy, and `evaporate` lets its atoms leave in the order of their
  fields and computes where the ions hit the detector, with `Lateral` or `RollUp` energies if you like.
  `reconstruct` builds the volume back from these or from measured `DetectorHits`, and `degrade` applies
  the loss and the noise of an instrument to any structure. `evaporate` also runs on NVIDIA and AMD
  GPUs, 9 times faster on a V100 than on 4 cores for a tip with a radius of 60 Å.
- New: `mdapy.io.read` and `mdapy.io.write` take the [POS and ePOS](../reference/formats/pos.md) files of
  atom probes. `read_ranges` and `write_ranges` in `mdapy.analysis.atom_probe` do the same for the files
  of ranges in the formats RRNG and RNG, and `Ranges.atoms` tells the
  [elements of the measured ions](../analysis/atom-probe.md#measured-files).
- [Swap Monte Carlo](../simulation/swap-monte-carlo.md#on-the-gpu) with a
  [`MIRAP`](../simulation/potentials/mirap.md) on the GPU takes the precision of the potential,
  mixed by default; before it was always double. In 442,368 atoms of CrCoNi an NVIDIA V100 attempts
  1.3 times as many swaps a second with S as in double precision, 1.4 times with M and 1.7 times
  with L. In 8,192 atoms an RTX A2000, slow in double precision, attempts 3 times as many with S and
  8.5 times with L. Swaps in double precision are faster too, by up to a fifth. Pass
  `precision="double"` to the potential to keep double precision.
- New: [`DFT`](../dft/dft.md) reads [local pseudopotentials](../dft/functionals.md#local-pseudopotentials)
  in ABINIT's format psp8, such as those of the BLPS library.
- New: [orbital-free DFT](../dft/orbital-free.md). `OrbitalFreeDFT` computes energies, forces and
  virials from the density of the electrons alone, on the processor and on GPUs. Its kinetic
  functionals are those of Wang and Teter, of Wang, Govind and Carter, of Luo, Karasiev and Trickey,
  and of Thomas and Fermi with von Weizsäcker's term. The last two take electrons at a temperature.
  It needs local pseudopotentials and is accurate for a few simple metals only. The page compares it
  with Kohn-Sham DFT for aluminum.
- Faster: `laser_excitation` and `electronic_stopping` propagate the k-points of small cells
  together, and with the `comm` of the calculator several GPUs share the k-points and the
  spins.
- New: `mdapy.properties.defects.relax_dislocation` relaxes the [core of a dislocation with few
  atoms](../properties/flexible-boundary.md), for example with DFT. The outer atoms of the
  cylinder follow the core by the Green function of the lattice, as in an infinite crystal. A
  few hundred atoms and 10 to 20 calculations of the forces give a core that otherwise needs
  thousands of atoms. The result is a `RelaxedDislocationResult`. `dislocation_cylinder` takes
  `force_constants`, which shift the sublattices of crystals such as diamond. Its box is wider by
  one Burgers vector, so that [DFT](../dft/dft.md) finds the 10 Å of vacuum that it needs.
- [`MIRAP`](../simulation/potentials/mirap.md) on AMD GPUs is 1.5 to 11 times faster in molecular dynamics, the more
  the fewer the atoms: on one GCD of an MI250X in mixed precision, a step of 8,192 atoms takes
  1.0 ms with the S tier (2.8 before), 2.3 with M (11.2), 4.4 with L (22.1) and 9.9 with XL (38.8).
  Swap Monte Carlo is 2 to 5 times faster. Training gives the same bits at each run, and a step
  takes 0.36 to 0.71 of the time.
- The matrix products of [`MIRAP`](../simulation/potentials/mirap.md) on AMD GPUs run by rocBLAS of
  the ROCm of the machine where it is found. On one GCD of an MI250X a step of molecular dynamics
  takes 0.51 to 0.96 of the time, the least in double precision: 6.8 instead of 13.0 ms for 8,192
  atoms with the L tier. MIRAP-X is 1.4 times faster. `MDAPY_MIRAP_BLAS=0` keeps MDAPY's own products.
- [`DFT`](../dft/dft.md) takes boxes that are not periodic along a vector where the atoms leave at least
  10 Å empty, with one k-point along it. `phonons`, `elastic_constants` and `quasi_harmonic` of a
  [sheet](../properties/sheets.md#with-dft) can therefore use it, also with `electrons=True`.
- New: [transmission electron microscopy](../analysis/electron-microscopy.md) from atomic structures,
  in `mdapy.analysis.microscopy`. `TransmissionMicroscopy` computes the wave of the electrons behind a
  sample by the multislice method, on the processor and on NVIDIA and AMD GPUs. The `ExitWave` returns
  high-resolution images as a `Micrograph` through a `Lens` with aberrations, aperture, partial
  coherence and noise, and the `DiffractionPattern` for every thickness. `ConvergentBeamDiffraction`
  computes patterns of a focused beam, and `specimen` cuts and turns a block of any crystal for the beam.
- New: [positron lifetimes](../properties/positron-lifetimes.md). `positron_lifetime` computes how long
  a positron lives in a crystal, a vacancy or a void, for the atoms of any system up to large cells of
  molecular dynamics, from the electrons of free atoms, on the processor and on NVIDIA and AMD GPUs. It
  offers six functionals. The `PositronLifetimeResult` holds the share of each atom, of each element
  and of the cores in the annihilation, and the density of the positron. `positron_trapping` gives the
  spectrum of a sample with several kinds of traps by the standard trapping model, as a
  `PositronTrappingResult`.
- New: [scanning transmission electron microscopy](../analysis/scanning-microscopy.md).
  `ScanningMicroscopy` moves a focused probe over a sample and returns a `Scan` with the images of ring
  detectors (BF, ABF, HAADF), the phase from the center of mass (iCOM) or from a segmented `Detector`
  (iDPC), and on request the diffraction pattern at every point (4D-STEM), on the processor and on
  NVIDIA and AMD GPUs.
- New: [diffraction contrast](../analysis/diffraction-contrast.md) of dislocations, loops, faults and
  grains. `DiffractionContrast` follows a few beams through a sample of millions of atoms, on the
  processor and on NVIDIA and AMD GPUs, and its `ContrastWave` returns bright-field, dark-field and
  weak-beam images, with the absorption by the vibrations of the atoms.
- New: `mdapy.elements.electron_form_factors` takes `parametrization="lobato"`, the scattering factors
  of [Lobato et al. (2026)](../reference/references.md#lobato2026) for H to Og at any angle.
- [`DFT`](../dft/dft.md) on AMD GPUs takes about a fifth less memory: 19.7 instead of 23.6 GiB for 128
  atoms of tungsten on an MI250X. The memory pool of ROCm gave a small array the whole of a large
  block that had been freed before. The time is the same.
- [`DFT`](../dft/dft.md) with `precision="mixed"` no longer iterates on bands that single precision
  cannot improve further. A step of 54 atoms of tungsten took up to 278 iterations for this reason.
- New: `thermal_conductivity` and `line_shapes` accept
  [sheets](../properties/sheets.md#thermal-conductivity) such as graphene, on the processor and, for
  the conductivity, on NVIDIA and AMD GPUs. The mesh lies in the plane, and linear triangles or
  Gaussians conserve the energy. The conductivity of a sheet needs its `thickness` in Å.
- New: `viscosity` computes the shear and the bulk viscosity of a liquid from the fluctuations of its
  stress in molecular dynamics, by the Green–Kubo relations. It works with every calculator that
  computes the virial, chooses the time at which the integral is read, returns the error and the whole
  integral in a `Viscosity`, and warns when the stress does not relax, as in a glass.
  `viscosity_from_stress` does the same with a stress that you have recorded, and
  `Viscosity.diffusion_correction` corrects a diffusion coefficient for the size of the box. See
  [Viscosity of liquids](../properties/viscosity.md).
- [`kinetic_monte_carlo`](../simulation/kinetic-monte-carlo.md) uses the events of earlier states
  again where all atoms within `reuse_radius` are arranged as before, also turned or mirrored. The
  events are converged again in the new state, and only the other centers are searched, up to the
  same confidence. A walk of a single vacancy in a crystal of one element searches its first state
  alone. `EventCatalog.reused` counts the searches taken over, and `reuse_radius=None` searches
  every new state from the start, as before. With the default, the same `seed` gives another walk
  than in earlier versions.
- New: `prefactor="vineyard"` of `find_events` and `kinetic_monte_carlo` computes the attempt
  frequency of each relevant event from its vibrations, as `vineyard_rate` does, with
  `prefactor_radius` for large cells. The table of events has a column `prefactor`.
- New: `parallel` of `find_events` and `kinetic_monte_carlo` runs several searches side by side on
  the processor, with the same result for any number of them.
- New: [line shapes of phonons](../properties/phonon-line-shapes.md). `line_shapes` computes how
  the scattering of three phonons broadens and shifts the line of each mode, at any wave vector or
  along a path, from the third order force constants. `PhononLineShapes.spectral` is the spectral
  function, which `plot.phonon_spectral_function` and `plot.phonon_line_shape` draw. The shift does
  not contain the fourth order or the thermal expansion.
- New: `Phonons.modes` takes a `direction`, as `Phonons.frequencies` does, for the modes at Γ of a
  polar crystal.
- [Thermal conductivity from phonons](../properties/heat-transport.md) now covers more than three
  phonons scattering in a perfect crystal. `thermal_conductivity` includes isotopes and random alloys
  with `mass_variances`, grain boundaries with `boundary`, and polar crystals with `phonons`.
  `method="direct"` solves the full linearized Boltzmann equation instead of the relaxation-time
  approximation. The result also contains the coherences between modes (`kappa_coherences`), the
  widths by masses and boundaries (`gamma_masses`, `gamma_boundary`), the `mean_free_paths`, and with
  `by_mean_free_path` and `by_frequency` the parts of the conductivity by path and by frequency.
  `mdapy.elements.mass_variances` returns the variances of natural isotopes and of mixtures.
- New: `thermal_conductivity` includes the scattering of [four
  phonons](../properties/heat-transport.md#four-phonons) with `four_phonons=True`, on the processor
  and on NVIDIA and AMD GPUs. It uses the fourth order of `force_constants`, and the result contains
  the widths as `gamma_four`. In silicon with a Stillinger–Weber potential, four phonons lower the
  conductivity by 8 % at 300 K and by 28 % at 1300 K.
- New: [`thermal_conductivity`](../properties/thermal-conductivity.md#on-a-gpu) runs on NVIDIA and AMD
  GPUs with `device="cuda"`, with everything it computes on the processor and the same results to
  rounding. On an NVIDIA V100, Cu<sub>3</sub>Ni with a mesh of 19 takes 1.0 s and an alloy with 72
  atoms in the cell and a mesh of 3 takes 2.7 s. `precision="mixed"` is for consumer GPUs, which are
  slow in double precision.
- New: `Phonons.unfold` puts the phonons of an alloy, or of a crystal with a defect, on a path
  through the Brillouin zone of the small ideal cell. Each mode has its spectral weight there,
  and you also get the part of each element. The result is an `UnfoldedPhonons`, whose
  `spectral` is the spectral function, and `plot.unfolded_phonons` draws it. See [unfolded
  phonons](../properties/phonon-unfolding.md).
- New: `Phonons.irreps` finds the irreducible representations of the modes at a wave vector,
  with their characters. At Γ it also gives their labels, such as T1u, and tells which modes
  are infrared or Raman active, in a `PhononIrreps`. See
  [Phonons](../properties/phonons.md#irreducible-representations).
- New: `Phonons.displace` returns a supercell with its atoms displaced along one or several
  modes, to follow an unstable mode to a more stable structure or to show how the atoms
  vibrate. See [Phonons](../properties/phonons.md#displaced-supercells).
- New: a page on [vibrations and magnetic
  structures](../analysis/visualization/vibrations-and-moments.md) shows how to draw them as pictures
  and movies. `Phonons.mode_parts` tells what moves in each mode, in a `ModeParts`: the part of each
  atom, how far the mode is longitudinal, and the participation ratio, which finds the localized
  modes of a defect or a glass. `Phonons.band_structure` returns the same with `parts=True`, and
  `plot.band_structure` colors the bands by it with `color_by` and `cmap`. `spiral_supercell` of
  `mdapy.properties.magnetism` returns the atoms and moments of a spin spiral or of a spin wave.
  `render` draws moments given as numbers as arrows along z, and `write_movie` takes the colors of a
  GIF from its pictures.
- New: `self_consistent_phonons` computes the phonons, the free energy and the pressure of a crystal
  at a temperature with quantum statistics, also of a crystal that is unstable at rest. It works
  with every calculator, returns statistical errors in a `SelfConsistentPhonons`, and starts from
  the harmonic phonons. `Phonons.thermal_supercells` returns supercells with random displacements as
  in the harmonic crystal at a temperature, for forces from another program. See [Self-consistent
  phonons](../properties/self-consistent-phonons.md).
- New: `SelfConsistentPhonons.curvature` computes the curvature of the free energy when the mean
  places of the atoms shift. Its phonons, in a `FreeEnergyCurvature`, become imaginary where the
  crystal is not stable, which shows phase transitions of second order. It includes the third
  and, with `cutoff_fourth`, the fourth derivatives of the energy, and needs no new forces. See [Free
  energy curvature](../properties/free-energy-curvature.md).
- New: `force_constants` fits force constants of fourth order too, with `cutoff_fourth`, in the same
  fit as second and third order. The result, `fourth` with its number `parameters_fourth`, is a
  `FourthOrder`. It is the input for the scattering of four phonons, and `FourthOrder.write` and
  `read_fourth_order` write and read it as a `FORCE_CONSTANTS_4TH` of FourPhonon. See [Force
  constants](../properties/force-constants.md#fourth-order).
- New: `ForceConstants.write_third` and `read_third_order` write and read third order force constants
  as a `FORCE_CONSTANTS_3RD` of ShengBTE. See [Force
  constants](../properties/force-constants.md#force_constants_3rd).
- New: `ForceConstants.with_second` takes the second order from another, usually larger supercell than
  that of third and fourth order. The phonons and the thermal conductivity then use this
  `supercell_second`. See [Force
  constants](../properties/force-constants.md#second-order-from-a-larger-supercell).
- New: `pressure_elastic_constants` computes the elastic constants of a crystal under a list of
  pressures or tensions and the pressure at which it becomes mechanically unstable, in a
  `PressureElasticResult`. `third_order_elastic_constants` computes the elastic constants of third
  order of a crystal of any symmetry, in a `ThirdOrderElasticResult`, which also returns the
  derivatives of the elastic constants with respect to pressure. `ElasticResult` has the new methods
  `sound_velocities`, `strain_modes` and `is_stable`. See [Elastic constants under
  pressure](../properties/elastic-pressure.md).
- New: `grain_boundary_search` finds structures of a grain boundary that the relaxations of
  `grain_boundary_energy` do not reach. Each random start has its own cell, shift of the grains,
  number of atoms at the boundary and temperature, and is annealed with molecular dynamics. The
  result is a `GrainBoundarySearchResult`, which contains each different structure as a
  `GrainBoundaryStructure`. For Σ5 (310) and (210) of copper it finds the published split kites and
  filled kites with their energies. See [Grain boundary structure
  search](../properties/grain-boundary-search.md).
- Improved: `force_constants` with third order needs less memory, about half for a crystal of low
  symmetry.
- Fixed: `elastic_constants`, `thermal_elastic_constants` and `quasi_harmonic` with a potential on
  the GPU in mixed precision, the default there, often stopped with an error that a relaxation did
  not converge. They now compute in [double precision](../simulation/gpu.md#precision) on the same
  GPU. With a `Torch` model in float32, `elastic_constants` relaxes the atoms as far as the rounding
  of its forces allows.
- Fixed: `thermal_phonons` and `phonons_from_frames` returned wrong frequencies when the crystal
  as a whole had moved by about half the supercell during the dynamics, as in long simulations of
  few atoms. For 27 atoms of copper after 40 ps, the error was more than 1 THz.
- Fixed: `Phonons.band_structure` with `connected=True` could jump from one branch to another
  after a line of the path along which branches have the same frequency, for example from Γ to R in
  the L1₂ structure. The frequencies themselves were right.
- Fixed: `chemical_potential_difference` with an `EAM` file that lists a name that is no element
  before others took the tables of a wrong element, and its results were wrong. Files that list only
  elements, as nearly all do, were not affected.
- Faster: [`thermal_conductivity`](../properties/thermal-conductivity.md) takes 20 to 400 times less
  time on the processor. MDAPY now computes only the scatterings that the symmetry of the crystal
  does not relate to each other, and skips those that cannot conserve the energy. On an Apple M5,
  copper with a mesh of 19 takes 0.9 s, before 78 s, and an alloy of 16 atoms with a mesh of 3 takes
  0.2 s, before 81 s. The results are the same to rounding.
- Faster: `train_mirap` and [MIRAP-X](../simulation/potentials/mirap.md#mirap-x) without cuBLAS on
  NVIDIA GPUs. On a V100 they now take only 1 to 3 % longer than with it, so there is no need to
  install it. Before, molecular dynamics with MIRAP-X took 14 to 22 % longer.
- Faster: molecular dynamics of small systems with [MIRAP](../simulation/potentials/mirap.md) on
  NVIDIA GPUs. The kernels now share the pairs of an atom, and the depth of a matrix product, among
  more threads, so that a few hundred atoms keep the whole GPU at work. For 512 atoms of diamond at
  3000 K in mixed precision, a step on an A100 takes 1.36 ms with the size XL, before 3.28 ms, and
  0.51 ms with the size M, before 1.92 ms. From about 8000 atoms on a V100, the speed is as before.
  The results are the same to rounding.
- Faster: molecular dynamics of large systems with [MIRAP](../simulation/potentials/mirap.md) on
  NVIDIA GPUs. The forces need no table of the reverse pairs, and the neighbor list is built with
  half the work on pairs. On GPUs for data centers from the A100 on, the fitting nets now run on the
  tensor cores, with the accuracy of single precision. For 125,000 atoms of diamond at 3000 K in mixed precision, a step on an A100
  takes 5.2 ms with the size S, before 7.0 ms, 10.3 ms with M, before 14.4 ms, 19.6 ms with L, before
  29.3 ms, and 53.5 ms with XL, before 80.9 ms. On a V100, whose tensor cores cannot do this, a
  step takes 14 to 44 % less time. The results are the same to rounding. In mixed precision, two atoms at
  the same place, or nearly so, now raise an error.
- Faster: molecular dynamics with [Stillinger–Weber](../simulation/potentials/stillinger-weber.md) and
  [Tersoff](../simulation/potentials/tersoff.md) on a GPU. For 4 096 to 2 million atoms of silicon on an
  NVIDIA V100 or A100, Stillinger–Weber is 2.0 to 2.6 times as fast as before and Tersoff 1.3 to 1.6
  times, in mixed and in double precision. The results are the same to rounding. On one GPU, both are now faster than the
  KOKKOS package of LAMMPS at [every size measured](../performance/gpu.md).

- Fixed: **results that change: LAMMPS dumps with `xu yu zu` or `xsu ysu zsu`.** The mean squared
  displacement and the other analyses that follow the atoms took each step to the nearest periodic
  image, which was wrong for an atom that moved more than half the box between two frames. The
  unwrapped coordinates are now used as they are: the frames have an `image` column of zeros.
  Results with `unwrap=False`, or with shorter steps in a box that does not change, stay the same.
- Fixed: **results that change: molecular dynamics in LAMMPS.** The `image` column was wrong for an
  atom that had crossed the box more than 511 times along one direction, where the image flags of
  LAMMPS start again from the other end. MDAPY now goes on counting.
- `AtomicDisplacement`, `AtomicStrain` and the other functions with a reference raise the same error
  for an atom that is not in the reference. It is a `MissingProperty` and an `InvalidParameter`.
- `EAM`, `NEP`, `MIRAP` and `Torch` raise an error for a missing file that is both a
  `FileNotFoundError` and an `InvalidParameter`, as `Tersoff`, `StillingerWeber`, `ADP` and `MEAM` do.
- Fixed: **results that change: molecular dynamics with `Springs` in a box that is not along the
  axes.** With [`Springs`](../simulation/switching.md) as the potential, alone or in an `Overlay`, the
  sites stayed where they were while the dynamics turned the atoms and the box, so the energies and
  the forces were wrong. An `Overlay` with `Springs` as the target of a `Switch` was wrong in the
  same way. `Springs` alone as the target, which the free energies use, were right.
- New: [X-ray detector images](../analysis/xray-detector.md), on the processor and on NVIDIA and AMD
  GPUs. `DetectorDiffraction` in `mdapy.analysis.xray` computes the picture that a flat detector
  records of a sample in an X-ray beam: the spots of a crystal, the rings of a powder, the streaks of
  stacking faults. `XrayBeam` has a spectrum, a divergence and a polarization, and `FlatDetector` stands
  anywhere around the sample. The `DetectorImage` contains the intensity in electrons² per atom and
  computes the photons in each pixel and the profile against the angle. `DetectorAngles` tells where
  each pixel looks. A picture of 1024 × 1024 pixels of ten million atoms takes 10 s with a V100 and
  0.5 GB of its memory.
- Building from source needs a compiler with C++20 instead of C++17: GCC 11 or newer, Clang, or the
  MSVC of Visual Studio 2022.

## 2.4.0rc2

The second release candidate of MDAPY 2.4. It corrects two things that did not work in 2.4.0rc1,
and MIRAP-X is much faster on several GPUs. No result of 2.4.0rc1 changes.

- Faster: molecular dynamics with [MIRAP-X](../simulation/potentials/mirap.md#mirap-x) on several
  GPUs. Each GPU now computes the message layers only for its own atoms, and the GPUs exchange the
  features of the ghosts. The ghosts of the released models reach 6 Å and the skin, and no longer
  52 Å. With 16,384 atoms, a step takes 1052 ms on one V100 (PCIe), 543 ms on two and 288 ms on
  four. Before, it took 3066 ms on two and 7945 ms on four. The results are the same to rounding.
- Fixed: molecular dynamics on the GPU refused a box thinner than the cutoff plus the skin along a
  periodic direction, also when a barostat made it so thin during a simulation. It now runs in [a
  box of any size](../simulation/gpu.md#molecular-dynamics), down to one atom, with the results of
  the processor.
- Fixed: `train_mirap` needed NVIDIA's cuBLAS, which `pip install "mdapy[cuda12]"` does not
  install, and stopped without it. It now needs nothing more: without cuBLAS it multiplies its
  matrices with MDAPY's own kernels. With
  [`mdapy[cuda12-vendor]`](../getting-started/installation.md#nvidias-libraries-for-the-dft) it
  is faster, and 2.4.0rc1 needs that extra to train.

## 2.4.0rc1

The first release candidate of MDAPY 2.4. Its features are complete; what follows before 2.4.0 are
corrections. New since 2.4.0a2:

- **Machine-learning potentials.** `train_mirap` trains MIRAP potentials of every size on the GPU,
  MIRAP-X included, from scratch or from a ready-made model. `Validation` checks a potential against
  reference values, `ActiveLearning` improves it, and `ActiveSet` tells how far a structure lies
  from the training data.
- **Simulation.** Monte Carlo that swaps atoms, parallel tempering and deposition. EAM, NEP and
  MIRAP are faster on the GPU and on the processor, small systems above all.
- **DFT.** Bands of HSE06, dielectric response, optical spectra, electron-phonon coupling,
  electronic stopping, very hot electrons, and Hessian labels for training.
- **Properties and analysis.** Chemical potential differences in alloys, and analyses of glasses,
  dislocation cores and time correlations.
- **Documentation.** All pages have been rewritten, in English and in
  [Chinese](https://mushroomfire.github.io/mdapy/dev/zh/), and a [skill for AI
  assistants](../getting-started/assistants.md) comes with the package.

**Results that change.** Please compute again what depends on one of these.

In the DFT and the dynamics:

- `elastic_constants` and the other elastic properties of a `DFT` with `kspacing`, where the mesh of
  k-points changed between the strained cells.
- Energies, forces and virials of a `DFT` of ferromagnets with a smearing and the default `bands`,
  in cells of three atoms or more: for some there were too few bands, mostly at large moments and in
  close-packed iron. `last["electrons_above"]` now tells.
- Virials and pressures of a `DFT` at the default `tolerance`, by up to 0.1 GPa in most metals.
- Energies of a `DFT` with a gradient functional where one spin is all but empty around some atoms,
  such as hydrogen above a metal, by some times the `tolerance`.
- Forces of a `DFT` with spin on atoms around which one spin holds no electron, such as hydrogen far
  from other atoms.
- Energies of a `DFT` in cells with vacuum, by the gradient corrections at low densities.
- Pressures and virials of `DFT(basis_correction=True)`.
- `kinetic_energy_density` and `elf` with ultrasoft pseudopotentials and PAW datasets.
- A `DFT` made again from the `parameters` of a computation with `spin_orbit=True`, which did not
  record it.
- Bands of HSE06 from `electronic_structure` of 2.4.0a2, which were those of PBE.
- Phonons of a `DFT` by perturbation theory away from Γ, for elements with a hard core charge at a
  density cutoff of only four times `encut`.
- Phonons and dielectric response of a `DFT` with `hubbard`, which left U out.
- `"nphug"` and `"msst"` with a `DFT` at an `electron_temperature`.
- Molecular dynamics on several GPUs in a slanted or hexagonal box, above all with atoms held in
  place on a face of the box.
- `Langevin` with `keep_momentum=True` for atoms of unequal masses, in small cells.
- `build_crystal("graphite")` with two elements, such as boron nitride.
- Bonds, angles and the like after `replicate` of a system without an `image` column in a tilted
  box.
- Analyses within a cutoff, such as `CoordinationNumber`, of a list that `NeighborList.within` made
  from a list of nearest neighbors.

In structures, files and other programs:

- Elastic constants, phonons and force constants of crystals whose atoms of one element have
  different magnetic moments, such as antiferromagnets, or moments that are vectors: the symmetry
  was taken too high.
- Group velocities and thermal conductivities of crystals with isotopes in order, given in a `mass`
  column.
- `free_energy` with a `mass` column, which took the masses of the elements.
- Unwrapped positions, mean squared displacements and diffusion coefficients over several runs
  joined, each from the `system` of the last, or from LAMMPS dumps with both `xu yu zu` and `ix iy
  iz`.
- `TimeAverage` of a component of the positions, such as `"positions.z"`; `AtomicTemperature` in
  thin boxes; `SpatialCorrelation` of atoms outside the box.
- `binary_phase_diagram` with two free energies at one composition.
- `insert_dislocation` with (`line`, `normal`) = (x, y), (y, z) or (z, x), which gave the
  dislocation of the opposite sign.
- `replicate` and `orthogonal_cell` of a system whose image flags do not follow its bonds, and
  `combine` of two systems with types.
- Training data from OUTCAR files with `ISIF = 1`, whose virials VASP does not compute, and from
  `from_ase` with atoms changed after their calculation.
- `VASP` with a `MAGMOM` for each atom where the elements are not grouped, and ASE calculators of
  magnetic models, which did not get the `magmoms`.
- Frames of `read_trajectory` with a `topology`, which took velocities, energies and the like from
  it where they had none.
- CIF files with special positions of two or three digits, PDB files with hydrogen names of four
  characters or alternate locations, and POSCAR files with selective dynamics along some directions.
- Selections by a comparison with NaN, which is now false.

### Machine-learning potentials

- New: `mdapy.mlip.ActiveLearning`, [active learning](../mlip/active-learning.md) of MIRAP
  potentials: rounds of labels, training by `train_mirap`, molecular dynamics, and the next
  frames from its runs, at random. No other program is needed; with `mirap=` the program mirap
  trains. In one process, or as jobs of a cluster with `mdapy.mlip.Slurm`; the same script goes
  on where it was stopped.
- New: `mdapy.mlip.train_mirap` [trains MIRAP models](../mlip/training.md) of the sizes S, M, L
  and XL on the GPU without PyTorch, with the recipe of mirap, and returns a `MIRAPTraining`; the same call
  goes on where it was stopped, and equal trainings of these sizes on the same type of GPU give the
  same model to the last bit. Checked against mirap: gradients, optimizer steps and a
  whole training from the same first parameters.
  With `start` it [fine-tunes](../mlip/training.md#starting-from-another-model) a model: that of
  another training, or a released one from [MIRAP_models](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1).
- New: `mdapy.mlip.Validation`, the [validation](../mlip/validation.md) of potentials: phases,
  equation of state, pressures under compression, elastic constants, vacancy, interstitials, surfaces,
  stacking faults and phonons of crystals, and at given temperatures and pressures the volume, the forces
  on frames of the potential's own dynamics and the shift of its melting point, against a DFT or any other reference, whose numbers
  are computed once and kept, or against known numbers. The table, a `ValidationResult`, tells what
  passed, what failed and what cannot be told, and `report` writes it as an HTML file. The checks are in `mdapy.mlip.checks`:
  `METALS`, `SEMICONDUCTORS`, `ALLOYS`, `phase_order`, `equation_of_state`, `compression`, `elastic`, `vacancy`, `interstitial`, `surface`,
  `stacking_fault`, `phonons`, `dynamics`, `frames`, `swap`, `formation`,
  `vacancy_migration`, `quasi_harmonic`, `grain_boundary`, `approach`, `hugoniot`, `melting_point`, and a `Check` of one's own, a plain function that gives numbers
  or a `Quantity` with its error. With `slurm` the numbers are computed as jobs of a cluster.
- New: `mdapy.mlip.train_mirap` also trains [MIRAP-X](../simulation/potentials/mirap.md#mirap-x),
  `preset="X"`. Two equal trainings of this size differ a little.
- New: `mdapy.mlip.ActiveSet`, the [extrapolation grade](../mlip/uncertainty.md#the-extrapolation-grade)
  of frames, as `Grades`, for a MIRAP model of the sizes S, M, L and XL on the GPU, and the choice
  of new frames by it.
- `mdapy.mlip.predict` and `committee` compute [many frames at once](../mlip/errors.md) with a
  MIRAP model on the GPU, no longer frame by frame.
- `train_mirap` trains models with the [ZBL takeover](../mlip/training.md#short-distances) of mirap,
  `zbl_takeover` in `settings`, and starts from such models. It is off by default.
- `max_grade` and `random` below 1 of `mdapy.mlip.ActiveLearning`, which end runs and choose frames
  [by these grades](../mlip/active-learning.md#the-choice-of-frames), no longer need the program mirap. The
  defaults are the same: without `mirap=` a loop computes no grades unless one of the two is given.
- Changed: `Validation` gives the error of the virial over its six independent components, as
  `Predictions.rmse` and the log of `train_mirap`, no longer over nine; and it raises
  `InvalidParameter` where `atom_energies` lack an element of the test frames, which counted
  as zero.
- Fixed: **a potential that gives no finite number passed the errors of `Validation`.** Its
  frames were left out, as those without labels are, there and in `Predictions.rmse` and
  `worst`. The error is now infinite, the check fails, and `worst` puts these frames first.
- Fixed: the check `swap` of `Validation` left the magnetic moments, and the types and masses, on
  the places of the two atoms, which gave a magnetic MIRAP the moments of the other element. They
  now go with the atoms. Delete the stored numbers of `swap` of magnetic alloys.
- Fixed: `ActiveLearning` took `valid_ratio` 0 in `train` for its default, 0.1, and never reached a
  `target` with a single structure in `starts`. Both now raise `InvalidParameter`.
- Fixed: `farthest_point_sampling` returned points twice where fewer differ than were asked
  for, and now raises `InvalidParameter`.

### Density functional theory

- New: `DFT(hessian=True)`, [Hessian labels](../dft/hessian-labels.md) for training potentials:
  the second derivatives of the energy of a frame, and with collinear spins the change of the
  moment of each atom as the atoms move, by perturbation theory, in the `info` of a result and
  its files.
- New: the [bands of HSE06](../dft/functionals.md#hse06-bands) at any wave vector, with
  the densities of states and projections: `electronic_structure` takes
  `DFT(functional="hse")`, with norm-conserving, ultrasoft and PAW pseudopotentials, spin,
  and spinors with norm-conserving ones.
- New: the [dielectric response](../dft/dielectric.md) of a `DFT`, ε∞ and the Born effective
  charges, with ultrasoft pseudopotentials and PAW datasets. It also takes cells in which one
  spin holds no electron, such as hydrogen atoms apart from one another, which it refused.
- New: `ElectronicStructure.dielectric_function`, [optical spectra](../dft/dielectric-function.md)
  of insulators and metals by DFT: the dielectric tensor at the frequencies of light, of
  independent electrons, with the refractive index, reflectivity, absorption, conductivity and
  energy loss, in a `DielectricFunction`; the free carriers of metals, also of hot electrons;
  norm-conserving and ultrasoft pseudopotentials and PAW datasets, collinear spins, and DFT+U
  with norm-conserving ones.
- New: `DFT(rescue=True)`, for labels of magnetic cells: a field that does not converge is
  [started again with other settings](../dft/scf.md#rescuing-a-field), a smaller mixing, the
  other preconditioner and a relaxation of the moments, until one converges to the same
  tolerance. What is held stays held, and each label tells whether and how it was rescued.
- New: the [Dzyaloshinskii–Moriya interaction](../dft/dmi.md) of ferromagnets without
  inversion symmetry. `spiralization` in `mdapy.properties.magnetism` takes the spin-orbit
  coupling in first order on flat spin spirals of small wave vector and gives the tensor per
  cell and per volume, the error of its fit and the exchange stiffness (`Spiralization`);
  `spiral_energies(..., spin_orbit=True)` gives the first order of any spiral and the part of
  each atom. Fully relativistic norm-conserving pseudopotentials.
- New: `functional="lda_gdsmfb"` and `"kdt16"` of `DFT`, the
  [free energy of exchange and correlation](../dft/functionals.md#free-energies-for-hot-electrons)
  of hot electrons at their `electron_temperature`: the LDA of Groth et al. (2017), with
  spin and noncollinear spins, and the GGA of Karasiev et al. (2018), without spin, on norm-conserving and ultrasoft
  pseudopotentials. Its entropy is part of `entropy_term` and of the internal energy, and
  `last["xc_entropy"]` gives it alone. Other functionals are as before.
- New: `ElectronicStructure.hessian(supercell)`, the [Hessian label](../dft/hessian-labels.md#a-crystal-repeated)
  of a crystal repeated, from the responses of its own cell.
- `DFT(functional="r2scan")` takes [PAW datasets](../dft/functionals.md#the-r2scan-meta-gga),
  without spin or with collinear spins: energies, forces and stresses, DFT+U, the electronic
  structure. MDAPY makes the kinetic energy density of the core that the datasets do not hold.
  Ultrasoft pseudopotentials that are no PAW datasets stay refused.
- r2SCAN with a norm-conserving pseudopotential takes the kinetic energy density of the core
  from a UPF file that holds it (`PP_TAUMOD`), as Quantum ESPRESSO: the lattice constant of silicon with
  a pseudopotential made with r2SCAN becomes 0.006 Å smaller. The calculator warns once for a file with
  a core charge without it.
- `DFT(relax_moments=True)` gives up a cell that it cannot converge much earlier: once a held
  field failed at the strongest hold, the same field ran again up to 40 times. No result
  changes.
- [Phonons by perturbation theory](../dft/dfpt.md), the [dielectric response](../dft/dielectric.md)
  and the [electron-phonon coupling](../dft/electron-phonon.md) converge the density of the
  self-consistent field to 1e-12 eV first, whatever the `tolerance` of the `DFT`: at its
  default ε∞ of 3C-SiC was 3e-4 off, the frequencies of iron up to 3e-4 THz. The response of
  magnetic cells of several atoms converges where it did not: its mixing keeps 30 steps in
  place of 8, on the host.
- HSE06 of `DFT` also ends where its exact exchange swings between two states far below the
  tolerance, where it ran out of steps or began again from PBE.
- Results that change: energies of `DFT` in cells with vacuum. MDAPY left the gradient
  corrections of PBE, PBEsol and HSE06 out below thresholds that differed with spin and
  without, as Quantum ESPRESSO does, so that a cell of two equal spins had another energy than
  the same without spin: 40 meV for a water molecule at 544 eV, now 0.1 µeV. There is one
  functional now, whose potential is its exact derivative, and which stays bounded where
  the densities of the spins have opposite signs. With PBE at 544 eV the energy of that
  molecule with two spins rises by 40 meV, that of O₂ by 64 meV with `ecutrho` of four times
  `encut` and by 0.01 meV with eight; iron and aluminium slabs of five atoms change by
  0.02 meV, one of iron with PAW by 0.4 meV; LDA by at most 0.01 meV. The energies of bulk
  cells and of molecules without spin do not change, the electrostatic potential around a
  molecule by up to 0.03 meV. Its stress with PBE now agrees with differences of the energy
  as that with LDA does: to 2e-8 hartree per unit strain for water, before to 3e-6.
- `mesh_error` of `electronic_structure` computes the bands of the two meshes exactly, where it
  took a model of them: it is more than twenty times faster in five cells of aluminium and iron, and
  the model was wrong by 11 to 42 meV per atom for iron with ultrasoft pseudopotentials at
  544 eV. It now takes spinors, r2SCAN, the functionals of hot electrons, DFT+U and the dipole
  correction too, and pseudopotentials of different kinds together. With hot electrons from
  3 eV on it includes the free electron gas above the bands. `uncertainty`, `corrections` and
  `ranks` of its result, which described the model, are deprecated and go in 2.6.
- `phonons` of `electronic_structure` warns where the density cutoff is too low for the
  [response in a vacuum](../dft/dfpt.md#molecules-and-surfaces).
- The virial of `DFT` at the default `tolerance` is now within about 0.01 GPa of that of the
  converged field: as the forces before, it is corrected for the change of the potential in
  the last step. It was off by up to 0.2 GPa in iron without moments with the ultrasoft
  pseudopotential of GBRV, and by some 0.02 to 0.1 GPa in magnetic iron, copper and its
  alloy with aluminium. Energies and forces stay the same, and so does the virial of a
  tightly converged field.
- The response of `DFT` (phonons, dielectric constants, electron-phonon coupling) takes the
  exact second derivatives of the functional, where it took differences of the potential.
- HSE06 makes the exact exchange fewer times and faster, with the same results to the
  tolerance of the field: the density now converges in the field of one exchange before the
  next is made from its bands, in the place of a new one at each step; at Γ with
  norm-conserving pseudopotentials each pair of bands is made once instead of twice, and in
  single precision for all exchanges but the last of the field and that of the energy and
  the stress (in double precision throughout with a `tolerance` below 3e-8 eV). A field
  that does not converge raises `CalculationFailed` with its last energies, in the place
  of a second scheme that could end above the ground state, and `last["hybrid_steps"]` now
  counts the exact exchanges made, no longer the fields of the outer loop. With
  `DFT(restart=True)` a computation whose atoms moved little (0.03 Å, root mean square)
  goes on from the bands and the exchange of the last, without a field of PBE.
- Computations on several processes, a `DFT` with `comm`, `MolecularDynamics`, `minimize`
  and `neb`, end the job with the error of the process that failed, such as one out of GPU
  memory, in the place of the others waiting for ever.
- An excited state with HSE06 whose field swings between two states now converges, as the
  exact exchange is renewed in parts: a whole electron in one e orbital of the negative
  nitrogen-vacancy centre in diamond.
- `ElectronicStructure.hyperfine()`: the hyperfine tensors of the nuclei of a defect or a
  radical in MHz (`HyperfineTensors`), from a collinear field with PAW datasets, LDA, PBE,
  PBEsol, HSE06 or DFT+U: the scalar-relativistic Fermi contact with the spin polarization
  of the core, the dipolar part, the principal values and axes, for the usual isotopes or
  those given. Checked against all-electron calculations of radicals, GPAW and the
  published tensors of the nitrogen-vacancy centre of diamond. See
  [Hyperfine tensors](../dft/hyperfine.md).
- [Electronic stopping from TDDFT](../dft/electronic-stopping.md) (experimental):
  `electronic_stopping` in `mdapy.properties.electronic` takes an atom through a crystal
  at constant velocity while the electrons follow in real time by time-dependent density
  functional theory, on the GPU, and gives the energy they gain per length of the path as
  the table that `ElectronicStopping` takes, in a `StoppingPower`. LDA, PBE and PBEsol with
  norm-conserving pseudopotentials, k-points, collinear spins, a log of every step and restarts.
  The pseudopotential of the moving atom carries the phase of its motion.
- `DFT` tells how deep the cores of its pseudopotentials overlap in compressed matter,
  `last["core_overlap"]`, and warns once where they do too much.
- Flat spin spirals of the DFT, and with them `exchange` and `spiral_energies`, take
  **k** and −**k** as one, half of the k-points they took.
- `DFT` reads the functional of the LDA pseudopotentials of PseudoDojo
  (`SLA PW NOGX NOGC`) without `functional="lda_pw"`.
- [Electron-phonon coupling](../dft/electron-phonon.md) from first principles:
  `ElectronicStructure.electron_phonon` finds the matrix elements between the electrons
  of a metal and its phonons from the potentials that its phonons by perturbation theory
  already make. The new `ElectronPhononCoupling` gives the coupling G of the
  two-temperature model with the temperature of the electrons, whose `table` goes into
  `TwoTemperature`, λ of each phonon and in sum, λ⟨ω²⟩ and the Eliashberg spectral
  function. Norm-conserving pseudopotentials, LDA or GGA, without spin. Checked against
  the levels of displaced crystals and, mode by mode, against Quantum ESPRESSO's `ph.x`.
  It and `ElectronicStructure.phonons` warn for a metal whose k-points are not a multiple
  of the supercell of the phonons, which can turn frequencies imaginary.
- `DFT(electron_temperature=...)` reaches 30 eV, 348 136 K, in place of 10 eV. The electrons
  [above the bands](../dft/hot-electrons.md#electrons-above-the-bands) are now part of the energy,
  the entropy and the pressure as a free electron gas, which `last["free_gas"]` gives alone, so that
  at 20 eV and above bands to an occupation of 1e-4 are enough. This changes results from 3 eV on: at 10 eV
  by up to 8 meV per atom and 0.03 % of the pressure; below 3 eV nothing changes.
- Changed: `DFT(restart=True)` warns, once, where a computation with spin leaves the state of the
  last one for another, and the documentation shows how to
  [find the lowest spin state](../dft/charged-cells.md#relaxing-a-defect-with-spin) of a defect.
- Faster: phonons and Hessian labels by perturbation theory with ultrasoft pseudopotentials and
  PAW datasets take the symmetry of the crystal, as those with norm-conserving ones do, and on
  large meshes more displacements are solved together.
- Fixed: a self-consistent field of `DFT` could stop with an energy off by up to some ten times
  its `tolerance` where one spin is all but empty around some atoms, as around a hydrogen atom
  above a metal, with a gradient functional. It now stops only when the energies of its input
  and its output density agree too (`last["energy_difference"]`). Such fields take some more
  steps, and their results change by about the tolerance; other fields take the same steps with
  the same results. A field whose two energies stay apart ends with a warning that names the
  difference; one that met the tolerance by chance and does not meet it again is now reported
  as not converged.
- Fixed: `DFT` with a smearing could take too few bands for a ferromagnet, without a warning.
  The default, 1.2 N/2 for N electrons, does not know the moment: for iron with 16 electrons it
  is 9.6 bands an atom in cells of three atoms or more, while a k-point where the d bands of one
  spin and an s band all lie below the Fermi level fills 10. Close-packed stacks of four and six
  atoms at 2.7 μB an atom came out 4 and 10 meV an atom too high and their stress 0.7 and 1.4 GPa
  off, four atoms of bcc iron at 3.6 μB in another state. The first count now follows the first
  `magmoms` too, and more bands are added where electrons belong above them
  (`last["electrons_above"]`), as with a wide smearing; with `bands` given, and with HSE06, a
  warning says when they may be too few.
- Fixed: `kinetic_energy_density` and `elf` of `electronic_structure` were wrong with
  ultrasoft pseudopotentials and PAW datasets, and wherever `ecutrho` is above four times
  `encut`: the values of the coarser grid of the bands stood in the array of the grid of the
  density. Since 2.3.0. Energies, forces and stresses were not affected.
- Fixed: PAW datasets that atompaw writes in the UPF format were read only up to the
  `mesh_size` of their header, which is smaller than the radial grid of the file; the
  functions are now read whole.
- Fixed: `DFT` stopped with a division by zero for a pseudopotential whose file holds zeros
  as the density and the orbitals of the free atom, as some of Goedecker, Teter and Hutter's.
  It now starts from its valence electrons in a Gaussian; `hirshfeld` refuses such a file.
- Fixed: HSE06 of `DFT` on a mesh of k-points stopped with "an operation of the symmetry off
  the grid of the bands" where an operation of the crystal does not keep the points of the FFT
  grid: for atoms off their sites, as many displaced atoms of phonons, whose crystal has an
  operation with a translation between the points, and in cells whose operations mix two vectors
  with different numbers of points. Such operations are now left out of the exchange.
- Fixed: phonons by perturbation theory and the dielectric response of a `DFT` with `hubbard`
  left out U in silence, as did the phonons and the electron-phonon coupling with
  `functional="hse"` the exact exchange, and the dielectric response with
  `constrain_moments` the field of the constraint: the results were wrong. The optical mode
  of silicon with U = 4 eV on 3p came out at 17.49 THz in place of 17.71. All responses now
  refuse every setting that they do not take, by name. Compute such phonons from
  [displaced atoms](../properties/phonons.md). In 2.3.0 `hubbard` and
  `constrain_moments` are concerned, refused from 2.3.1.
- Fixed: the bands of `electronic_structure`, and what is made of them (`energies`,
  `band_structure`, `dos`, `projected_dos`, `populations`, `unfold`, `thermal`,
  `zero_field_splitting`), were with `functional="hse"` those of PBE at the density of HSE06,
  in silence: silicon had a gap of 0.61 eV on a 2 × 2 × 2 mesh, that of its HSE06 field is
  1.81 eV. In 2.4.0a2; 2.4.0a1 stopped with an `IndexError`, 2.3.0 with a segmentation
  fault. They are now those of HSE06 (above); 2.3.1 refuses them, as `mesh_error` and
  `magnetic_anisotropy` still do. With `constrain_moments` the bands left out the field that
  holds the moments, up to 0.8 eV off in silicon held at 0.3 Bohr magneton an atom, in 2.3.0
  and the previews of 2.4; `mesh_error` and `magnetic_anisotropy` left it out too. With
  `constrain_moments` all now raise `InvalidParameter`, as from 2.3.1.
- Fixed: HSE06 of `DFT` with `smearing="methfessel-paxton"` left the bands of negative
  occupation out of the exact exchange but not out of the rest of the energy: aluminium came
  out too low by some 6 meV per atom at a `sigma` of 0.54 eV and 1.3 meV at 0.27 eV (estimated
  to first order). Since 2.3.0. The two now raise `InvalidParameter`; the other smearings,
  whose occupations are never negative, were not affected.
- Fixed: HSE06 of `DFT` stopped with "the exchange of the bands is not negative definite" when
  one spin held no electron, as in a hydrogen atom. That spin now has no exact exchange.
- Fixed: wrong forces of `DFT` on atoms around which one spin holds no electron: hydrogen atoms
  apart from one another, or one far from a surface or a molecule, in a cell with spin. With PBE
  they were wrong by 1 eV/Å and more, with the local density by 0.01 eV/Å, without a warning,
  and a tighter `tolerance` did not help; energies were right. The correction for a field that is not
  fully converged took the potential of the empty spin, which nothing converges; each atom's
  density now takes the polarization of the field around it. Since 2.3.0.
- Fixed: phonons by perturbation theory of hot electrons, with `electron_temperature` or a wide
  `smearing="fermi-dirac"`, left out the bands whose occupations are under 7e-5, though the tail
  of these occupations is long: force constants of aluminium were off by 0.15 % at 40 000 K, by
  0.02 % at 20 000 K and by 0.01 % or less at a `sigma` of 0.3 eV and below. Bands count down to 1e-8 now, as
  far as they are there; more `bands` reach further. Other smearings were not affected.
- Fixed: phonons by perturbation theory stopped with "the derivative of the projectors failed:
  invalid configuration argument" when one spin held no electron. Since 2.4.0a1, the first
  version that takes two spins.
- Fixed: phonons by perturbation theory away from Γ. The changes of the density and the potential
  at a wave vector q kept the plane waves with G within the cutoff of the density, not those
  with q + G, which the supercell of q has. This matters for a hard core charge at a low
  cutoff: for iron at 544 eV with `ecutrho` of 4 times that, a matrix at the zone boundary was off by
  1.5 %, with 6 times by less than 0.01 %; silicon was right. At such low cutoffs the frequencies now
  differ from those of ph.x, which cuts at G.
- Fixed: `DFT.last["parameters"]`, the logs and the labels did not record `spin_orbit`. A `DFT`
  made again from the `arguments` of a computation with spin–orbit coupling was one without it:
  add `spin_orbit=True` to those of earlier versions.
- Fixed: the field of an atom one of whose spins holds no electron, such as hydrogen, often did
  not converge with a tight `tolerance`. Since 2.3.0.
- Fixed: HSE06 of `DFT` with noncollinear spins could give values that are not numbers at
  points of a vacuum with spin densities near 7.4e-9 e/bohr³, where the second derivatives
  of its short-range exchange overflowed.
- Fixed: `DFT` with noncollinear spins and PAW left the one-center exchange-correlation
  energy of the local density out at points without a magnetization (below 1e-12 e/bohr³),
  though not their potential.
- Fixed: the virial of `DFT(basis_correction=True)`, whose
  [Pulay stress](../dft/convergence.md#the-pulay-stress) was off where the energy curves with
  the cutoff, as it was taken from two lower cutoffs; now from one higher and one lower. The
  pressure changes by −0.12 GPa in silicon at 250 eV, +0.4 GPa in iron at 816 eV, and up to
  +0.8 GPa in copper at 1200 eV. Energies, forces, and virials without it or with a number
  for it stay the same.
- Fixed: `ElectronicStructure.thermal`, and `hot_electrons` with `method="fixed-dos"`, took one
  Fermi level for both spins of a `DFT` with `total_magnetization`, which has one for each, and
  gave wrong results. They now raise `InvalidParameter`. `hot_electrons` with
  `"self-consistent"` refused it already, and now does so before the first field.

### Molecular dynamics and Monte Carlo

- New: `mdapy.simulation.ParallelTempering`, [parallel tempering](../simulation/parallel-tempering.md)
  (replica exchange): the same atoms at several temperatures that trade places, for clusters,
  small alloys and defects whose states barriers separate, at constant volume or pressure, with
  `SwapAtoms` too. `temperature_ladder` finds the temperatures from a few short runs. In
  MDAPY's dynamics, on the processor, on the GPU and over many processes. Checked
  against exact averages and `temper` of LAMMPS.
- New: `mdapy.simulation.controls.Deposit`, [atoms that arrive at a surface](../simulation/deposition.md)
  during molecular dynamics, for films, sputtering and implantation: their elements, energies
  and angles drawn from what is given, thermal or of tens of eV, together with `AdaptiveTimestep`,
  `ElectronicStopping` and `SwapAtoms`. Atoms that leave are taken out and listed in
  `MolecularDynamics.departed`. In MDAPY's dynamics, on the processor, on many processes and on
  one GPU.
  Checked by the energy and momentum that the atoms bring, the distributions they are
  drawn from, and LAMMPS with the same atoms.
- New example: [a metallic glass film](../examples/glass-film.md), Zr-Cu-Al deposited on copper
  from its vapour and compared with the quenched glass.
- New: `mdapy.simulation.controls.SwapAtoms`, the same swaps
  [during molecular dynamics](../simulation/swap-monte-carlo.md#swaps-in-molecular-dynamics),
  every so many steps, at the temperature of the thermostat or one of their own. The two
  atoms take their velocities along, so that the kinetic energy and the momentum stay.
  In MDAPY's dynamics, on the processor and on the GPU.
- New: `mdapy.simulation.monte_carlo.swap_monte_carlo`, the [Monte Carlo of swaps](../simulation/swap-monte-carlo.md)
  of atoms of different elements, which brings the order of an alloy to equilibrium at a
  temperature and at constant composition, with an EAM potential on the processor
  or on the GPU. Swaps far enough apart are decided at once, with the same result on any number
  of threads. It gives a `SwapMonteCarloResult`. Checked against the exact probabilities of small systems, the energy
  of the square Ising lattice and `fix atom/swap` of LAMMPS.
- New: `Hold` works with a barostat in MDAPY's own dynamics, as a `movable` column already did:
  the atoms held keep their places relative to the box. In LAMMPS it is refused as before.
- Faster [molecular dynamics](../simulation/index.md) on the processor with `EAM`, `ADP`,
  `LennardJones`, `Morse` and the other pair potentials: a step takes 20 to 30 % less time on
  one thread and on many processes of one thread each; on several threads, 20 to 30 % less
  for `EAM` and 5 to 10 % less for `LennardJones`. The pairs within the cutoff are picked out
  of the list before their terms are computed, the energy is left out at the steps that do
  not record it, one thread searches each pair once, and less is copied between processes.
  The results are the same to the bit on one process; on several they differ from before by
  rounding.
- The times of molecular dynamics [on the GPU](../performance/gpu.md) and [on many
  processes](../performance/mpi.md) are measured again. Before, MDAPY kept the neighbor
  list of the perfect crystal through the timed steps, with fewer pairs than that of
  moving atoms, and on the processor LAMMPS had its default skin of 2 Å against the 1 Å of
  MDAPY: the first favored MDAPY with EAM, Morse, ADP and MEAM, the second with
  Lennard-Jones, EAM and Morse. Now both codes start from the same moving atoms, and on
  the processor LAMMPS is timed with both skins, and both codes without the setup of a run.
  With the faster potentials above, on 4 to 40 processes, MDAPY runs at 1.19 to 1.35 times the
  speed of LAMMPS with EAM, 1.20 to 1.33 with Morse, 1.16 to 1.25 with ADP, 1.05 to 1.17 with
  Tersoff and 1.03 to 1.14 with Stillinger–Weber. With Lennard-Jones it runs at 0.91 to 1.07:
  LAMMPS is the faster where a process has few atoms, and its OPT package in every row.
- Faster [molecular dynamics](../simulation/index.md) with `Hold`, `Move`, `Langevin` and
  `TwoTemperature` on the processor, with the same results to the bit: the held directions are
  taken out in one pass, and the noise is drawn for the atoms of the bath alone.
- Several molecular dynamics that share one `NEP` potential on the GPU give the same results to the
  last bit as each with a potential of its own; before, they differed by rounding. The kernel
  now sums over the pairs in the order of the places at the last build of the neighbor list,
  so a run differs from one of 2.4.0a2 by rounding; a step takes as long as before.
- Molecular dynamics and `minimize` on several GPUs warn when processes of a node
  [share a GPU](../simulation/processes.md#a-gpu-for-each-process) while another is idle, as
  Slurm's `--gpu-bind=none` can cause; the commands of the documentation no longer use it.
- Molecular dynamics with a barostat, `Deform`, `nphug` or `msst`, and `minimize` with its
  cell, keep a neighbor list on the processor while the box changes a little, where they
  built one at every step: a step at constant pressure with EAM, 4000 or 32 000 atoms, takes
  2.8 to 3 times less on one thread of an Intel Xeon and 2.3 times less on four. On many
  processes the ghosts are kept too. The pairs are those of a new search at every step,
  checked in runs that heat, shear and compress the box.
- `swap_monte_carlo` and `SwapAtoms` take [MIRAP](../simulation/swap-monte-carlo.md#with-a-mirap-potential)
  models without message layers too, on the processor and on the GPU. Only the atoms around
  a swap are computed again. Checked against whole energies, for cutoffs that depend on the elements,
  the ZBL repulsion and composition experts too, and the exact probabilities of a small
  system.
- `AdaptiveTimestep` finds its time step on the GPU, without copying the atoms back: with
  1 000 000 atoms and an EAM potential on an A100, 5.7 ms a step in place of 63 ms.
- `swap_monte_carlo` and `SwapAtoms` take a [NEP](../simulation/swap-monte-carlo.md#with-a-nep-potential)
  too, on the processor and on the GPU. Only the atoms around a swap are computed again.
  Checked against whole energies and the exact probabilities of small systems.
- `swap_monte_carlo` and `SwapAtoms` swap only [neighbors](../simulation/swap-monte-carlo.md#swaps-of-neighbors)
  with `max_distance`, on the processor and on the GPU: the same equilibrium, reached by
  local exchanges, with the `sweeps` over the pairs of neighbors recorded. Checked against
  the exact probabilities of small systems, swaps over any distance and a random walk.
- `minimize(cell="c")` relaxes the third box vector alone, in length and direction, as an
  interface between two crystals needs. See
  [Energy minimization](../simulation/minimize.md). The minimizations and bands with
  `cell="full"` change in the last bit, from the order of a sum.
- Messages: `minimize` warns when it reaches `max_steps` before it converges; a run whose
  atoms began at rest and that its Nosé–Hoover thermostat has not heated warns and names
  `md.velocities`; `with_columns` warns of a result without values per atom; `System` of a
  file name says that `mdapy.io.read` reads it; and the messages about the GPU part name
  `mdapy[rocm6]` for AMD beside `mdapy[cuda12]` for NVIDIA. No result changes.
- Molecular dynamics on several GPUs keeps the neighbor list and the ghosts while the box
  changes shape, as on one GPU, until a pair could be missed. Before, both were found again at
  every step with a barostat or a `Deform`. At constant pressure on two and four V100 (PCIe) a
  step of `MIRAP` of mirap's size XL takes 100 and 54 ms in place of 124 and 66 ms for 256,000
  atoms, and one of `EAM` 9.4 and 5.8 ms in place of 29.6 and 18.2 ms for 2,048,000 atoms.
- Changed: a run with a `temperature` and the ensembles `"nve"` or `"nph"`, or with a `pressure` and
  `"nve"` or `"nvt"`, raises `InvalidParameter`: nothing held it, and `md.run(n, temperature=300)`
  without an ensemble ran at constant energy without a word. Other options that a run does not
  read, such as a `seed` without the Langevin thermostat, warn.
- Fixed: `mdapy.simulation.minimize` on several GPUs stopped with "the GPU needs atoms" where a
  process had no atoms within the reach of its brick, as in a box with much empty space. A
  calculator on the GPU gives zeros for a system without atoms, as on the processor.
- Fixed, since 2.3.0: wrong forces in molecular dynamics on several GPUs with atoms exactly
  on a face of a slanted box, such as a hexagonal cell. Atoms held there, as by `Hold`, gave wrong
  forces at every second step, by up to some eV/Å on the atoms around the face: **such runs
  should be done again.** Runs that start from a perfect crystal had wrong forces at their
  first step alone. An atom and its copy on another GPU were wrapped to opposite sides of the
  box by rounding. Not affected: runs on one GPU or on the processor, also with many
  processes, straight boxes, runs whose barostat changes the box at every step, and `minimize`.
- Fixed: the Hugoniostat (`"nphug"`) and the distance from the Hugoniot of `"msst"` took the
  free energy of a `DFT` with an `electron_temperature` for its internal energy. The result of
  such a `DFT` now holds −TS as `CalculatorResult.entropy_term`, which goes into the `info`
  of a label, sums in an `Overlay`, and gives `thermo` the column `internal_energy`. Results
  without it are as before.
- Fixed: Langevin dynamics with `keep_momentum=True` in MDAPY's dynamics were too hot for
  atoms of unequal masses, by about 1/N of the temperature for N atoms (1.8 % for 32 atoms,
  half of them four times as heavy as the others; 0.06 % for 1000): each atom gave up an equal
  share of the momentum of the noise, as in LAMMPS, and now a share by its mass, which leaves
  the [equilibrium](../simulation/ensembles.md#thermostats). This concerns also `free_energy`
  of solids of several elements. Runs of equal masses are unchanged but for the rounding.
- Fixed: an `AdaptiveTimestep` whose `min_timestep` is not below the time step of the dynamics,
  without a `max_timestep`, ran at that time step without a word. The run now raises
  `InvalidParameter`.
- Fixed: **results that change: the masses of isotopes.** `free_energy` took the masses of the
  elements where the dynamics took those of a `mass` column, an error of 3/2 kT times the
  logarithm of their ratio; the temperature by which `ActiveLearning` judges a frame did too.
  LAMMPS moves the atoms with the masses of the elements or of the potential's file:
  `MolecularDynamics` with a `LAMMPS` calculator, and all that runs on it, now raises
  `InvalidParameter` where the `mass` column differs from these by more than 0.5 %.
- Fixed: **results that change: the image flags of a run began at 0**, not at those of the starting
  system, in MDAPY and in LAMMPS. The unwrapped positions of runs joined, each from the `system` of
  the last, jumped, and with them mean squared displacements and diffusion coefficients; look at
  those again. The flags now go on from run to run and over restarts. In LAMMPS, atoms that began
  outside the box, or by rounding beside a face, jumped by a box vector in the first step.

### Potentials and their speed

- New: `MIRAP` runs [MIRAP-X](../simulation/potentials/mirap.md#mirap-x) models, those with equivariant
  message layers, on the GPU: energies, forces and virials with kernels of its own, in
  place of a package of PyTorch. It needs no PyTorch and far less memory.
- Faster `EAM`, `ADP` and pair potentials on one thread, and on many processes of one thread
  each, and `ADP` on several threads too, with the same results to the bit: the place in the
  tables is found once for each pair, and atoms away from the boundaries skip the periodic
  images. A neighbor list whose offsets do not go up from 0 is refused.
- `MIRAP` takes ghosts within its cutoff, no longer twice that and the cutoffs of its
  message layers, in molecular dynamics
  [on several GPUs](../simulation/processes.md#with-a-gpu-each): each GPU computes the energies
  of the atoms of its process alone and sends the forces on the ghosts back, and the message
  layers, as of mirap's size XL, exchange their features, which takes less time and memory.
  MIRAP-X keeps the ghosts it had.
- A `MIRAP` with `device="cuda"` reads its model file once, no longer again for every system of
  other elements or, of a model with composition experts, another composition, as the frames of a
  data set are: such a frame takes 28 ms in place of 1.1 s with mirap's size M, and 0.13 s in
  place of 4.7 s with XL.
- A potential or a simulation that asks for more [memory](../simulation/gpu.md#errors) than
  the GPU has raises `MemoryError` with what was asked for and what is free, no longer
  `RuntimeError: CUDA: out of memory`.
- `EAM`, `LennardJones`, `Morse` and `ZBL` compute each pair once on one thread, also without
  MPI: from 1300 atoms on, a step of molecular dynamics on an Intel Xeon takes 1.5 to 1.7
  times less. The results are still the same to the last bit for any number of threads, and
  differ from those of 2.4.0a2 in the last digits.
- `MIRAP` in double precision on the GPU takes about half the time with the sizes L and XL:
  on a V100 (PCIe) 7.8 ms a step in place of 17.3 ms with L and 15.0 ms in place of 30.2 ms
  with XL for 6912 atoms, and 1.7 and 1.6 times less for 55 296, with 0.9 and 1.1 GB less
  memory. The results are the same up to rounding.
- `MIRAP` is about twice as fast on the processor: 1.6 to 2.6 times for the released models,
  from S to XL, on an Apple M5 and an Intel Xeon. The results are the same up to rounding:
  energies and forces differ from those of 2.4.0a2 in the last digits.
- NEP on the GPU is 1.6 to 4 times as fast as before in mixed precision and about twice as
  fast in double precision, by the model, the elements and the number of atoms. MIRAP gains
  too, from a faster step after each build of the neighbor list.
- `MIRAP` with one message layer, mirap's size XL, on the GPU leaves out what only the virials
  of the atoms need where their sum alone is asked for, as in molecular dynamics at constant
  pressure, where a step takes a quarter less time: 190 ms in place of 258 ms for 256,000 atoms on a
  V100 (PCIe), and 66 ms in place of 88 ms on four. The virial is the same up to rounding.
- Faster: computations on the processor with few atoms or on a busy machine. A computation no
  longer waits for threads that have found nothing left to do: with several processes of MDAPY on
  the same cores, each with as many threads as there are cores, small systems took up to thirty
  times as long as alone.
- Faster: molecular dynamics on the processor with a [MIRAP](../simulation/potentials/mirap.md)
  of one message layer, such as the XL models, on one process or several. A step takes about a
  quarter less time, since the virial no longer goes through those of the atoms. `compute`
  returns `atomic_virials` of a model with message layers on the processor only when they are
  asked for.
- Changed: a missing file of `ADP`, `MEAM`, `Tersoff` or `StillingerWeber` raises
  `FileNotFoundError`, as those of the other potentials. The error is an `InvalidParameter` as
  well, so that scripts that catch this one go on.
- Fixed: a `MIRAP` model on the GPU stopped with `CUDA: invalid argument (kernel launch)` when
  another model that needs less memory was made after it in the same process: in double
  precision, and in mixed precision for models of other sizes than mirap's own. No result
  was wrong. Since 2.3.0.
- Fixed: `MEAM` on the GPU could give three atoms forces that are not numbers, where one
  screens the pair of the others with C equal to Cmin to rounding; a simulation then stops
  with "the energy or the forces are not finite". Seen in mixed precision, after 262 steps of
  864 000 atoms of copper; in double precision it is far less likely. Since 2.2.0. The processor
  is not affected. Also in [2.3.3](#233).
- Fixed: wrong energies, and with `NEP`, `Tersoff` and `StillingerWeber` wrong forces, without
  an error, in molecular dynamics on several GPUs of a box with empty space, when a process had
  no atoms left. Since 2.3.0. [2.3.3](#233) says which runs are concerned.
- Fixed: wrong forces of `NEP`, `MIRAP`, `MEAM`, `Tersoff` and `StillingerWeber` on the
  processor from a `NeighborList` given to them, then to an analysis that sorts the nearest
  neighbors, such as polyhedral template matching or common neighbor analysis, and then to
  the potential again. Since 2.3.0. Molecular dynamics and minimization, which keep lists of
  their own, were not affected.
- Fixed: a dynamics or minimization with MIRAP-X on several processes that share a GPU could end
  with a `MemoryError`, as the first of them kept intermediate values in nearly all of its memory.
  They now divide it evenly, and a process that still finds too little keeps less.

### Properties

- New: `write_electronic` and `read_electronic` of `mdapy.properties.electronic`,
  [bands, densities of states and fields in files](../dft/logs.md#bands-densities-of-states-and-fields-in-files):
  computed on a cluster, drawn on another machine.
- New: `read_volumetric` of `mdapy.properties.electronic` reads the density, the
  magnetization, the potential or the electron localization function of
  [cube files and VASP's CHGCAR, CHG, LOCPOT and ELFCAR](../dft/fields.md#cube-and-vasp-files),
  and `write_cube` writes a field to a cube.
- New: `interstitial_formation_energy` in `mdapy.properties.defects`, the
  [energy of a self-interstitial](../properties/defect-energies.md) at a position or as a dumbbell,
  an `InterstitialResult`.
- New: `Phonons.infrared_intensities(born_charges)`, the
  [infrared intensities](../properties/phonons.md#results) of the modes at Γ.
- New: the [Peierls–Nabarro model](../properties/peierls-nabarro.md) of dislocation cores.
  `peierls_nabarro` gives the disregistry of a dislocation, its width or the distance between
  its partials, and the order of magnitude of its Peierls energy and stress, from the energy
  of slip and the elastic constants, as a `PeierlsNabarroResult`. `gamma_surface` gives the
  energy of every slip in a plane, as a `GammaSurfaceResult` whose `at` gives it between the
  points too. A new [example](../examples/peierls-stress.md) moves the screw dislocation of
  iron with a stress, atom by atom.
- New: [luminescence and absorption bands of point defects](../properties/luminescence.md)
  with their phonons. `huang_rhys` gives the Huang–Rhys factor of each phonon from the
  structures or the forces of the two states and the force constants of the ground state,
  of any program or potential, and the bands at any temperature by the generating
  function; `configuration_coordinate` the diagram of two states along one coordinate, its
  factors and its bands from the overlaps of two oscillators; `configuration_displacement`
  the displacement between the structures. `plot.huang_rhys_factors`, `plot.lineshape` and
  `plot.configuration_coordinate` draw them. The results are a `HuangRhysResult`, a
  `ConfigurationCoordinateResult`, a `DisplacementResult`, and for each band a
  `LineshapeResult`.
- New: `chemical_potential_difference` in `mdapy.properties.thermodynamics`,
  [chemical potential differences](../properties/chemical-potential.md) of two elements in an
  alloy of fixed composition, from the energy of changing the element of each atom: the slope of the
  free energy of a solution, its short-range order included, for phase diagrams. The result is a
  `ChemicalPotentialDifference`. With EAM, NEP and MIRAP potentials, on the processor and on the GPU.
- Twin boundaries of hexagonal crystals such as magnesium, titanium and zirconium, and their
  energies: `build_bicrystal` and `grain_boundary_energy` take a `TwinBoundary`, given by its
  plane (hkil), at any c/a. Checked against the published twin energies of zirconium and
  LAMMPS. See [Grain boundaries](../structures/build/grain-boundaries.md).
- `grain_boundary_energy` does not take a structure in which the two boundaries of the box
  met, as mobile ones do in thin grains: its energy is not that of a boundary.
- [Grain boundaries](../structures/build/grain-boundaries.md) of cubic crystals and
  [their energies](../properties/grain-boundary-energy.md). `coincidence_boundaries` lists the
  tilt and twist boundaries of an axis by sigma, a `GrainBoundary` names one of any plane, and
  `build_bicrystal` builds two grains with it in a periodic box. `grain_boundary_energy` in
  `mdapy.properties.defects` finds the structure of lowest energy with any calculator, over the
  translations of the grains and the atoms at the boundary, and gives a
  `GrainBoundaryResult`. Checked against LAMMPS and published energies of copper.
- [`shock_hugoniot`](../properties/shock-hugoniot.md) in
  `mdapy.properties.thermodynamics` finds the Hugoniot of a shock, as `ShockHugoniot`,
  from finished runs at constant volume and temperature: density, temperature, pressure and
  the velocities of the shock and of the matter behind it, with the errors of the runs from
  their autocorrelation times. [Shocks and warm dense matter](../dft/warm-dense-matter.md)
  shows it with DFT.
- Fixed: `elastic_constants`, `md_elastic_constants`, `thermal_elastic_constants` and
  `quasi_harmonic` with a `DFT` hold the mesh of k-points over their
  [small strains](../dft/convergence.md#elastic-constants-of-a-metal). With `kspacing` the mesh
  could change from one strained cell to the next, and the difference of the two meshes went
  into the results: 8 GPa of C11 of aluminium at 0.12 1/Å. Results at a `kspacing` where the
  mesh changed will differ; with `kpoints` they stay the same. With `kspacing`, these
  functions no longer change `last` of the calculator, and with `restart=True` they start from
  the atoms and `magmoms`, not from the calculator's last field.
- Fixed: `vineyard_rate` took states of other elements or masses, and `activation_volume`
  those of other elements. Both now raise `InvalidParameter`.
- Fixed: **results that change: the symmetry of crystals with magnetic moments.**
  `elastic_constants`, `thermal_elastic_constants`, `phonons`, the force constants and all that
  comes from them took atoms of one element for alike whatever their moments, in a column
  `magmoms` or in `DFT(magmoms=...)`, so that an antiferromagnet or a ferrimagnet got the
  constants and the frequencies of too high a symmetry: in a model of fcc iron with layers of
  opposite moments C33 came out as 135 GPa in place of 100 GPa, and frequencies were off by up
  to 0.4 THz. `primitive_cell` merged atoms of different moments. Only operations between equal
  moments are used now, and of moments that are vectors only translations, which takes longer
  for a ferromagnet with vector moments. With the default `symmetry`, look again at
  results of crystals whose atoms of one element have different moments, or whose moments are
  vectors with spin-orbit coupling, an anisotropy or a field; `symmetry=False` was right, and so
  were the phonons of `ElectronicStructure`.
- Fixed: **results that change: the group velocities of crystals with isotopes in order.** Where
  atoms that are equivalent but for their mass have different ones in a `mass` column,
  `group_velocities`, `thermal_conductivity`, `thermal_elastic_constants`, the average of
  `phonons_from_frames` and the wave vectors that `WaveVectors.path(symmetry=True)` averages took
  too high a symmetry. The masses count now. The frequencies were right, and so was a crystal
  with one mass for each element.
- Fixed: **results that change: `binary_phase_diagram` with two free energies at one
  composition**, such as two structures of an element, or a compound at an end of a solution,
  could name the higher one stable, and drew a tie line of no width. Only the lowest counts now.
- Fixed: `ShockHugoniot.phases` is `None` without `phases`, as documented, in place of a tuple of
  `None`; and the message of `green_kubo` about potentials names MIRAP.

### Analysis, structures and pictures

- New example: [a crystal hidden in a glass](../examples/crystal-in-glass.md), a small Laves
  crystal that the usual tests miss, found by its Voronoi neighborhoods.
- New: `BondOrientationalCorrelation`, the [correlation of the bond orientations](../analysis/bond-orientational-correlation.md)
  of two atoms with their distance, G<sub>l</sub>(r), for the degrees and neighbors of
  `SteinhardtParameters` (`BondOrientationalCorrelationResult`): how far crystalline order
  reaches. A million atoms take seconds. Checked against the angles between the bonds, by the
  addition theorem of the harmonics, and freud.
- New: `AtomicVibrations`, the [vibration of each atom](../analysis/atomic-vibrations.md) about
  its mean position over a run (`AtomicVibrationsResult`): Debye–Waller factors, and which
  atoms of a glass are held loosely. Checked against the phonons in the classical limit, by the modes of
  the Hessian and by molecular dynamics.
- New: `VoronoiConnections`, the [connections between the clusters](../analysis/voronoi-connections.md)
  around atoms of a Voronoi index, such as the icosahedra of a metallic glass: by a vertex, an
  edge or a face that they share, or interpenetrating, and the networks they make
  (`VoronoiConnectionsResult`). Checked against the Laves phase C15, lattices and a count over
  all pairs.
- New: `SelfVanHove`, the [self part of the Van Hove function](../analysis/van-hove.md): the
  distribution of the distances that atoms go in given times, the mean squared displacement and
  the non-Gaussian parameter, of all the atoms and of each element (`SelfVanHoveResult`), drawn
  by `plot.van_hove`.
- New: `SpinStructureFactor`, the [dynamic structure factor of the magnetic moments](../analysis/spin-structure-factor.md)
  of a trajectory, along and across an axis, which shows the spin waves of a ferromagnet or an
  antiferromagnet at a temperature. The result is a `SpinStructureFactorResult`, which
  `plot.dynamic_structure_factor` draws too.
- New: time correlations of trajectories. `VelocityAutocorrelation` gives the
  [velocity autocorrelation](../analysis/velocity-autocorrelation.md), the vibrational density
  of states and the diffusion coefficient, of all the atoms and of each element;
  `DynamicStructureFactor` the [dynamic structure factor](../analysis/dynamic-structure-factor.md)
  S(q, ν) with its parts by pairs of elements, the spectra of the longitudinal and transverse
  currents and the incoherent part, at the wave vectors that `WaveVectors` takes from the box:
  on the path of a band structure, in shells, or given. They read the frames once, also as a
  run makes them, broaden by one resolution, average several runs and give standard errors.
  The results are a `VelocityAutocorrelationResult` and a `DynamicStructureFactorResult`;
  `plot.velocity_autocorrelation`, `plot.vibrational_dos` and `plot.dynamic_structure_factor`
  draw them.
- New: [dislocation cores](../analysis/dislocation-cores.md). `DifferentialDisplacement`
  gives the differential displacements between the columns of atoms along a line, as Vitek
  maps them; `NyeTensor` the Nye tensor of each atom, in any crystal, and
  `NyeTensorResult.burgers` the Burgers vector through a circle; `disregistry` the
  disregistry across the glide plane and the width of the core or the distance between its
  partials. The results are a `DifferentialDisplacementResult`, a `NyeTensorResult` and a
  `DisregistryResult`; `plot.differential_displacement` and `plot.disregistry` draw them.
  `dislocation_cylinder` and `dislocation_quadrupole` take `displaced=False`, which gives
  the perfect crystal of the same atoms.
- The [elements have colors of MDAPY's own](../analysis/visualization/colors.md#the-colors-of-elements)
  in pictures and in `element_colors`, in place of those of OVITO and Jmol: quieter, as the colors
  of the structures, with the usual hue where an element has one, and the elements that
  meet in alloys and compounds told apart under red-green color blindness too. Zr, for
  one, was pure green and is now a deep teal. `elements=` still sets others.
- `build_polycrystal` no longer copies the energies and virials per atom of the unit, as
  `minimize` leaves them, to the atoms of the grains.
- Messages: `render` warns of settings that do nothing with `bounces`, such as `shadows` in the
  style `shiny`; `green_kubo` and `hnemd` name MIRAP among their potentials, of at most one
  message layer and not MIRAP-X; and `NyeTensor.burgers` in a tilted box says which vector of
  the box must be along the line. The heats of `nemd` count from the start of the measurement,
  as they did, which the page now says.
- Fixed: `build_crystal("graphite", ...)` with two elements put one element in each layer. Both are
  now in every layer, as in boron nitride, with unlike atoms above each other. Graphite itself was
  and is right.
- Fixed: `replicate` of a system with bonds or other terms and without an `image` column joined
  other copies than the nearest where a term crosses the boundary of a tilted box, so that some
  bonds of the copies were too long. Systems in straight boxes, and those with an `image`
  column, were right.
- Fixed: `primitive_cell`, and `orthogonal_cell` with `minimal=True`, kept the `energy` and the
  `virial` of the whole crystal in the info of the smaller cell.
- Fixed: `NeighborList.within` of a list of nearest neighbors returned a list with pairs
  missing where an atom has more neighbors within the cutoff than the list holds, and the
  analyses took it for a complete one. It now raises `InvalidParameter` beyond the smallest
  distance of an atom to its last neighbor, up to which the list is complete. Lists built with
  a cutoff were and are right.
- Fixed: **the sign of the dislocation of `insert_dislocation` for three of the six choices of
  axes.** With (`line`, `normal`) = (x, y), (y, z) or (z, x) the Burgers vector along +`line`
  was the opposite of `burgers`. It is now `burgers` for every choice, as documented. The
  default, a line along z and a normal along y, was right, and so were `dislocation_cylinder`
  and `dislocation_quadrupole`. A dislocation of the other sign has the same energy in most
  crystals, but it moves the other way under a stress: with these axes, look at earlier results
  again where the sign matters.
- Fixed: `build_bicrystal` with more atoms `removed` than there are at a boundary raised a bare
  `StopIteration`, and now `InvalidParameter`.
- Fixed: `twin_lamellae` with a number of `layers` that is not whole, such as 2.5, took 2; it
  now raises `InvalidParameter`.
- Fixed: `combine` of a system with a `movable` column and one without held the atoms of the
  latter in place in minimizations and dynamics. They now move.
- Fixed: `add_vacuum` along a direction that is not periodic moved atoms outside the box to its
  other side, which cut the crystal; they now stay. Along a periodic one an atom a rounding
  error below the boundary went to the other surface, and now stays in its plane; an `image`
  column goes with the atoms.
- Fixed: **results that change: `SpatialCorrelation` of atoms outside the box.** An atom less
  than one cell of the grid below the lower face of the box counted in the first cell. It now
  counts in the last cell along a periodic direction, so that the functions are the same for
  every image of the atoms, and is left out along an open one. Atoms inside the box give the
  results they gave, except that an atom on the edge of two cells is now always in the upper.
- Fixed: `SpatialBinning` left out an atom a rounding error below the lower face of a periodic
  box. It now counts in the first bin.
- Fixed: `AtomicDisplacement` with ids that repeat measured atoms from the place of another one,
  and `GrainSegmentation` took the `PTMResult` of another system of as many atoms. Both now
  raise `InvalidParameter`.
- Fixed: `twin_lamellae` lost the masses, types, charges and other columns of the cell, and now
  keeps them. It refuses a cell with a topology, whose terms it lost.
- Fixed: `orthogonal_cell(minimal=True)` lost the bonds and other terms between atoms of
  different primitive cells. It now raises `InvalidParameter` for them.
- Fixed: **results that change: `TimeAverage` of a component of the positions**, such as
  `"positions.z"`, or of an expression with them averaged the positions in the box, also with
  `unwrap=True`, the default, so that an atom that crossed a boundary had its mean in the
  middle of the box. They now follow the atoms, as `"positions"` did.
- Fixed: **results that change: `replicate` and `orthogonal_cell` of a system whose image flags
  do not follow its bonds**, such as flags of zero with a bond across the boundary, or a chain
  without ends: the bond joined two atoms of one copy, which are far apart in the larger box.
  All terms now join the nearest images, as without an `image` column.
- Fixed: `DifferentialDisplacement` and `disregistry` of a system with repeated ids gave numbers
  without meaning, and now raise `InvalidParameter`.
- Fixed: **results that change: `AtomicTemperature` in a box thinner than twice the cutoff**
  counted a neighbor once for each of its images, and gave too low a temperature. Each atom
  now counts once.
- Fixed: `plot.phase_diagram` did not draw a boundary that moves by more than 0.1 in the
  fraction from one temperature to the next, nor those of two gaps between the same phases at
  one temperature. It now follows each of them.
- Fixed: `RingStatistics` with the bonds of a topology, `build_polycrystal` with molecules and
  `read_ca` took for the nearest image of an atom the one nearest in the fractions of the
  box, which in a thin tilted box can be another. They now take the nearest.
- Fixed: `SurfaceMesh(regions=True)` counted flat pieces, of atoms in one plane, as solid
  regions of zero volume, and no longer does. A single atom in a periodic box, and two atoms at
  the same position, raise `InvalidParameter`.
- Fixed: empty `cutoffs` of `CoordinationNumber`, `ClusterAnalysis`, `BondAngleDistribution` and
  `RingStatistics` raise `InvalidParameter`.
- Fixed: **results that change: `combine` of two systems with types** left one number for two
  elements, such as copper and aluminum both of type 1, and a LAMMPS data file then made them one.
  The added atoms now get the type of their element or a new one, and writing a data file with a
  type of two elements raises `InvalidParameter`. Look at data files written so again. The `image`
  flags of the added atoms, which count the vectors of their own box, are 0 along those the two
  boxes do not share.
- Fixed: **results that change: a comparison with NaN in a condition** counted NaN as larger than
  every number, so that `where("v > 2")` and `filter` selected its atoms. It is now false, as in
  NumPy, but for `!=`; `not v < 2` selects them. Look at selections by columns with NaN again.

### Files, other programs and assistants

- New: a [skill for AI assistants](../getting-started/assistants.md) in the package, so that
  they write code for MDAPY 2.x instead of 1.x, and `llms.txt`, the list of the pages of the
  documentation for them.
- New: CIF and PDB files with deuterium or tritium (`D`, `T`) are read: hydrogen with its mass in
  the `mass` column. They were refused.
- New: `from_ase` and `from_pymatgen` give the magnetic moments of ASE and pymatgen as the column
  `magmoms` that MDAPY's magnetic models read; `from_pymatgen` keeps the masses of deuterium and
  tritium, and warns of a site property that some site lacks, which it left out without a word.
- Messages: a LAMMPS dump of the grid, cfg, yaml or xyz style raises `UnsupportedFormat` that names
  the style, as one of the local style did.
- Changed: MDAPY takes NumPy 2.3.5 or newer. Versions 2.3.1 to 2.3.4 now and then give wrong
  products of large arrays, seen on Linux, where several Python threads compute them at once. Update
  an older NumPy as well where you use MDAPY 2.3 in several threads.
  `mdapy.mlip.novelty`, the one function of MDAPY that computed such products from several
  threads, now computes them one at a time. On ARM processors under Linux, NumPy 2.4.6 still
  gives wrong products now and then: compute large ones from one thread at a time there.
- Fixed: **results that change: LAMMPS dumps with `xu yu zu` (or `xsu ysu zsu`) and
  `ix iy iz`.** The positions held the images already, and the `image` column counted them a
  second time in `unwrap`, `MeanSquaredDisplacement` and every other analysis that follows the
  atoms. The flags now stay plain columns `ix`, `iy` and `iz`. Look at earlier diffusion
  coefficients, mean squared displacements and unwrapped positions from such dumps again; those
  of dumps with `x y z ix iy iz`, or with `xu yu zu` alone, do not change.
- Fixed: **results that change: `read_trajectory` with a `topology`** gave each frame the
  velocities, forces, energies, virials, moments and the information (energy, stress, time and so
  on) of the topology where the frame had none. They are now left out. Look again at
  temperatures, velocity correlations and energies from frames without their own, such as a dump
  without `vx vy vz` read with a data file, which `write_data` of LAMMPS gives velocities.
- Fixed: **LAMMPS dumps written with `triclinic="restricted"`** from a box in another
  orientation kept `magmoms`, `mforces`, `atomic_virials`, `born_charges` and other vectors and
  tensors in the old orientation. Those that MDAPY knows are now turned, and a warning names the
  other columns of 3, 6 or 9 values. Write such dumps again if you use these columns.
- Fixed: **results that change: OUTCAR files with `ISIF = 1`.** VASP computes only the trace of the
  stress then, and its components are not reliable, but they were read as `info["virial"]`. They
  are now left out, with a warning. Look at training sets made from such files again: their
  virials are not to be trusted, nor the pressures of a potential trained on them. Files with `ISIF` from 2 on
  were right, and those with 0, the default of molecular dynamics, hold no stress.
- Fixed: **results that change: CIF files with special positions of two or three digits**, such
  as 0.333, 0.667, gave several atoms a few hundredths of an Å apart, mostly in large cells.
  They are now one atom, at the mean of its images. A site of any number of digits on a special
  position lies on it exactly, which moves it by the error of its digits. Atoms that remain
  closer than 0.5 Å give a warning. Look at the numbers of atoms of earlier structures from CIF
  files.
- Fixed: CIF files without `_atom_site_type_symbol` warn of labels that may name two elements,
  such as `CA1`. The element read is the same as before.
- Fixed: **results that change: PDB files.** Without the element columns, hydrogen names of four
  characters such as `HG11` and `HE21` were mercury and helium. Atoms with alternate locations
  were all read, on top of each other; the first is now kept, with a warning. Serials that
  repeat gave equal ids, and a `CONECT` bond to one of them went to the last such atom; the
  atoms are now numbered from 1 and such bonds left out, with a warning. Look at the elements
  and the number of atoms of proteins read before.
- Fixed: **results that change: POSCAR files with selective dynamics along some directions.**
  VASP takes the flags along the lattice vectors, and `movable` is along x, y and z; reading and
  writing now convert them, `to_pymatgen` and `from_pymatgen` as well, and warn where they
  cannot. This concerns atoms with both `T` and `F`
  in boxes whose lattice vectors are not along x, y and z in this order.
- Fixed: Direct velocities of a POSCAR were read as lattice vectors per fs, which is right for
  `POTIM = 1` only. The time step is not in the file, so they are left out, with a warning. A
  line other than a blank one or one that starts with C or K means Direct, as in VASP. The
  velocities that VASP and ASE write were right.
- Fixed: a left-handed box was written to POSCAR as it is, at which VASP stops. **b** and **c** are
  now swapped, and with them the `kpoints` of the `VASP` calculator and the INCAR tags that go by
  the lattice vectors, such as `IDIPOL` and `NGZ`.
- Fixed: a CIF file with the Hall symbol of its space group alone, without the operations, was
  read as P1, with too few atoms. It is now refused, as with the other names of the group.
- Fixed: extended XYZ files with an integer beyond `int64` or a list of uneven lists in `info`
  raised bare errors of NumPy. They are now read and written, and an MDAPY file with such an
  integer raises `InvalidParameter`.
- Fixed: text with a line break in `info` made an extended XYZ file that could not be read. It is
  now escaped; a key with a line break raises `InvalidParameter`, as does a carriage return in
  the comment of a POSCAR.
- Fixed: **results that change: `from_ase` took results of a calculator that were not those of the
  atoms**: those from before the atoms moved, or of other atoms that a shared calculator computed
  last. It now takes them only where they belong to the atoms as they are, as ASE judges. Look again
  at training data made with `from_ase` from atoms changed after their calculation. And where the
  calculator gives forces and a `free_energy`, this is now the energy, from which the forces derive,
  as the OUTCAR reader takes it; with a smearing it differs from the `energy` of ASE's DFT
  calculators.
- Fixed: **results that change: a `MAGMOM` of each atom in `VASP` went to other atoms** where the
  elements of the system are not grouped: the POSCAR holds the atoms of each element together, and
  the INCAR kept the order of the system. The values now follow their atoms, as do those of
  `M_CONSTR`, `EFOR` and `PHON_BORN_CHARGES`, given as sequences or as text such as `"2*5 2*0"`.
  Look at earlier magnetic computations of such systems again: they began from other moments.
- Fixed: **results that change: `from_ase_calculator` gave zero forces for atoms that a `movable`
  column holds**, and gives the full ones now, as MDAPY's own calculators do. Dynamics and
  minimizations, which hold the atoms themselves, are the same.
- Fixed: **results that change: the calculator of `to_ase_calculator` did not notice another
  `magmoms` array** and gave the energy and forces of the moments before. Look at results of
  magnetic models in ASE again where the moments changed and the atoms did not.
- Fixed: `to_ovito` gave some bonds in strongly tilted boxes an image of their second atom that is
  not the nearest, so that OVITO drew them too long.
- Fixed: **results that change: an ASE calculator in MDAPY did not get the moments** of a `magmoms`
  column, and computed magnetic models with the moments of its own defaults, mostly zero.
  `from_ase_calculator` and `to_ase` now give them as ASE's initial moments. Look at results of
  magnetic ASE calculators used in MDAPY again.
- Fixed: `to_ovito` refused columns of tensors such as `atomic_virials`, and gives them as 9
  components; `where(element="Cuu")` selected nothing, and now raises `InvalidParameter`.
- Fixed: `to_ovito` lost the elements of a type that stands for two of them, and now raises
  `InvalidParameter`, as writing a data file does.

## 2.4.0a2

The second preview of MDAPY 2.4. Molecular dynamics: moments of free sizes that move with
the atoms in the field of any potential, magnetic models of MIRAP, on the processor and on
the GPU, and of PyTorch, and the two-temperature model in boxes with vacuum. Point defects
in the DFT: charged cells, a fixed total moment, excited states by delta-SCF, the zero-field
splitting, and `mdapy.properties.defects` with the correction of a charged cell for its size,
formation energies and transition levels. Exchange interactions and Curie temperatures from
spin spirals.

**Fixed: a noise that repeats.** In 2.3.0 and 2.4.0a1 consecutive runs of one
`MolecularDynamics` with the same `seed` drew the same random numbers in each. Averages
over such runs are correlated and their errors larger than they look; please run them
again. Results that change besides these: two-temperature runs of a box with vacuum or with
a `mask` that leaves out a part of the material. As a preview, details may still change
before 2.4.0.

### Molecular dynamics

- Fixed: `MolecularDynamics.load` refused the restart files of runs with a `DFT`, or with a
  calculator of your own without a `__repr__`. Files already written load too.
- Fixed: every run with a `seed` started the random numbers of that seed again, so
  that consecutive runs of one `MolecularDynamics` with the same seed (a loop of short
  runs with one seeded `Langevin`, `TwoTemperature` or `SpinLangevin`, the
  `"langevin"` thermostat of `run` with one `seed`, path integrals included, or an
  equilibration and a production run with the same seed) drew the same noise in each:
  a noise that repeats, and averages over the runs that are correlated, with errors
  larger than their independent parts would give. In MDAPY's dynamics the runs with a
  seed now draw [one sequence](../simulation/ensembles.md#seeds-over-several-runs),
  each going on where the last stopped, on the processor, the GPU and many processes,
  and restart files keep how far each seed has come: `run(k)` then `run(n - k)` is
  `run(n)`. With the LAMMPS engine, where the fixes of a run are defined anew, the
  first run with a seed gives LAMMPS the seed itself and each later run another, made
  from the seed, the kind of noise and the number of the run: the runs draw different
  numbers, without being one sequence. The results of scripts that give one seed to
  several runs change from the second run on; a single run, runs with different seeds
  and runs without a seed are as before.
- [Spin-lattice dynamics](../simulation/spin-lattice.md) with moments of free sizes
  and with any potential that gives the fields of the moments:
  `SpinLangevin(..., longitudinal=...)` is a bath on the whole vector of each moment,
  which changes its size at the temperature, and `SpinHamiltonian(..., landau=...)` the
  energy A m² + B m⁴ + C m⁶ of the sizes. The moments move whenever the system has
  `magmoms` and the potential gives `mforces`, of a `SpinHamiltonian` or of any other
  calculator, then all together about the field at the middle of their turn; `thermo`
  gains `mean_moment`. `SpinLangevin(..., precession=False)` moves the moments by the
  bath alone, with one computation of the potential in a step: for their averages at a
  temperature, as a Curie temperature, not for how they move in time. On the processor
  and on the GPU. The LAMMPS engine refuses a `SpinLangevin` and names the way to run
  it: `Overlay([LAMMPS(...), SpinHamiltonian(...)])` in MDAPY's dynamics.
- [`TwoTemperature`](../simulation/two-temperature.md#in-a-box-with-vacuum) in boxes with
  vacuum: only the cells with atoms hold electrons, from a tenth of the atoms of a cell of
  the material on (the rule of Ivanov and Zhigilei), no heat crosses into the others, and
  cells gain and lose their electrons as the atoms move, the energy of the atoms and the
  electrons kept to rounding. The coupling is that of the density of the material, found
  from the cells the atoms fill or given by the new `density`, and with a `mask` of a
  region that of the atoms there. `md.electron_temperatures` is NaN in cells without
  electrons. On the processor, on many processes and on the GPU; the LAMMPS engine
  refuses such a box and says how to run it. **Results that change:** before, the
  vacuum conducted and stored heat as the metal does, and a film relaxed too fast by the
  volume of the box over its own: scripts that multiplied `coupling` by the part of the
  box that is filled must drop that factor. A `mask` that leaves out a region of the
  material made the others relax too fast by all the atoms over the coupled ones, in
  full boxes too. Other runs of a box with atoms in every cell are as before, bit for
  bit. Checked against the exact recursion of the mean exchange, the decay of the modes
  of a film, the temperature a film and its electrons come to, and LAMMPS's
  `fix ttm/mod`.
- Fixed: the moments of a model of moments (`Torch` with a magnetic model), or of
  free sizes, turned with three computations of their fields in a step, too few where the
  fields are strong: without a bath the total energy drifted, by 0.7 meV per atom and ps
  for iron at 0.5 fs. The turn now goes on until it settles: five computations there, and
  0.015 meV. Averages with `SpinLangevin(precession=False)`, which has no turn, are not
  touched.

### Potentials

- [`MIRAP`](../simulation/potentials/mirap.md#magnetic-models) reads the magnetic models of
  mirap (model files `mirap 5`) on the processor and on the GPU: the moments of the atoms are the column
  `magmoms`, `mforces` the field on them, and
  [spin-lattice dynamics](../simulation/spin-lattice.md) moves them in it.
- `MIRAP` on the processor takes up to a third less time, with the same results to the bit:
  the backward pass of its fitting net makes eight sums at once.
- `Torch` takes magnetic models: a model that says it is magnetic (an attribute
  `magnetic` of a module, `magnetic` `"1"` in the metadata of a package, or
  `Torch(..., magnetic=True)`) takes the moments of the atoms, the column `magmoms`, as
  a fifth input and gives the derivative of the energy with them; `mforces` is its
  negative and adds to those of a `SpinHamiltonian` in an `Overlay`. The sizes of the
  moments are free, and in spin-lattice dynamics they move in its field as in that of
  any calculator that gives `mforces`. See
  [Magnetic models](../simulation/potentials/torch.md#magnetic-models).

### Density functional theory

- [Charged cells](../dft/charged-cells.md) in the DFT: `DFT(charge=q)` computes a cell
  with electrons added or removed, in a uniform background that makes it neutral, for the
  charge states of point defects (energies, relaxations, barriers by `neb` and `dimer`).
  The energy, the forces and the virial are those of the charged cell as it is, without a
  correction for its size, and agree with Quantum ESPRESSO's `tot_charge`;
  `last["charge"]` and `last["electrons"]` record it, and `info["charge"]` of each label.
  Not with `dipole_correction`, the dielectric response, phonons by perturbation theory
  or work functions.
- `DFT(total_magnetization=M)`: the magnetic moment of the cell held at M Bohr magnetons,
  with collinear spins, (N + M) / 2 electrons of spin up and (N − M) / 2 of spin down, each
  spin filling its bands to its own Fermi level under the same smearing. The energy, the
  forces and the virial are those of the free energy at that moment, whose derivative by
  the moment is half the difference of the two levels, `last["fermi_levels"]`. For
  fixed-spin-moment curves E(M) of magnets and for the spin states of point defects, the
  same S<sub>z</sub> in every configuration. With `smearing="fixed"` each spin fills whole
  bands, which gives the triplet of a molecule or a defect without a smearing. With
  norm-conserving, ultrasoft and PAW pseudopotentials, LDA, PBE, r2SCAN, HSE06 and DFT+U,
  the symmetry of the crystal, `restart`, an electron temperature and several GPUs; not
  with noncollinear spins, spin-orbit coupling, spin spirals, `constrain_moments`, or the
  responses by perturbation theory. See [Fixed total moment](../dft/fixed-moment.md).
- [Excited states of defects](../dft/excited-states.md) by delta-SCF:
  `DFT(excitation={("down", 0): -1, ("down", 1): 1})` moves an electron between two
  orbitals, named by their spin and their place from the highest occupied band of the
  ground state, whole or in fractions, and follows them by their overlap through the
  field and along a relaxation. The energy, the forces and the virial are those of the
  excited state, for vertical absorption and emission and for zero-phonon lines;
  `last["excitation_energy"]` is its energy above the ground state, and
  `last["excitation"]` tells where each orbital is and how much of it is left. With
  norm-conserving, ultrasoft and PAW pseudopotentials, LDA, PBE, r2SCAN, HSE06, DFT+U,
  `charge`, `restart` and several GPUs; with `smearing="fixed"`, `total_magnetization` and
  one k-point.
- `ElectronicStructure.zero_field_splitting()`: the zero-field splitting of the triplet
  (or higher spin) of a defect or a molecule by the magnetic dipolar interaction of its
  electrons, from the orbitals of a collinear field at Γ with norm-conserving
  pseudopotentials: the tensor in MHz, D, E and the principal axes, and the tensor of the
  unpaired electrons alone, free of spin contamination, in a `ZeroFieldSplitting`. Each electron
  acts on those within half the thickness of the box and on none of the images. Without the part
  of spin-orbit coupling. Checked against integrals in closed form and PyZFS on the same
  orbitals. See [Zero-field splitting](../dft/zero-field-splitting.md).
- `exchange` and `spiral_energies` in the new `mdapy.properties.magnetism`: the
  exchange interactions of a ferromagnet of one magnetic atom per cell from the energies
  of flat spin spirals of the DFT on a mesh of wave vectors through Γ, by their Fourier
  sum over the stars of neighbours, the energies of spirals (`SpiralEnergies`), the spin-wave
  stiffness from spirals of small q, and the Curie temperature in the mean field and random
  phase approximations. Spirals whose q/2 is not a k-point, those of the stiffness, take both
  spins on the plane waves of k, so that their energy grows smoothly from the ferromagnet.
  Checked against classical Heisenberg models: the shells that fit the mesh come back exactly,
  the Watson integrals to 1e-5 and the 1414 K of Pajda et al. from their shells of iron. bcc
  iron with PBE: J₁ 30 to 31 meV, 1585 K and 819 to 862 K, a stiffness of 200 ± 20 meV Å² from
  24³ k-points on, as a published plane-wave value (220) and below those of the atomic sphere
  approximation and the measurements ([How it was
  checked](../dft/verification.md#exchange-interactions)). See [Exchange
  interactions](../dft/exchange.md).
- Fixed: a program that made one `DFT` after another could, rarely, stop forever: when
  Python freed the pseudopotentials of an old one while those of a new one were prepared.
  2.3.0 has this too.
- Fixed: with `DFT(restart=True)` or `"second_order"`, a computation of atoms far from
  those of the last (the next image of a nudged elastic band, the other end of a hop) took
  the density, the magnetization and the bands of the old places: the moments could come
  out reversed, or the field not converge. It now starts cold when an atom is more than
  0.25 Å from where it was. A computation that does not converge from the last ground
  state starts again from the free atoms, as past a crossing of two spin states, where the
  state it followed is a solution no more
  ([Relaxing a defect with spin](../dft/charged-cells.md#relaxing-a-defect-with-spin)).
  `last["restarted"]` of HSE06 was True on a cold start too.
- `DFT(restart=True)` keeps the occupations of the bands with them: without, the first
  step from the last ground state converged the empty bands as tightly as the occupied
  ones, in more iterations of the eigensolver than the steps a restart saves. A step of
  the relaxation of a vacancy in 216 or 512 atoms of diamond takes 15 to 50 % less time,
  with the same accuracy.
- HSE06 no longer makes the exact exchange of its last bands a second time for the
  energy, nor a third with the stress, and the moments of the atoms of large cells take
  a tenth of the time; the results of both are the same.
- Fixed: `electronic_structure` and the kinetic energy density of a `DFT` with
  `restart=True` stopped with an `IndexError`, as they were computed after the bands of
  the run had been handed on to the next one.
- Fixed: a DFT cell whose electrons all have the same spin, such as a triplet of H₂,
  failed as one of more magnetization than electrons, for a rounding error.

### Properties

- [Charged defects](../properties/charged-defects.md) in `mdapy.properties.defects`:
  `finite_size_correction` (`FiniteSizeResult`) corrects the energy of a charged cell for
  its size after Kumagai and Oba, with any dielectric tensor and its parts apart;
  `defect_formation_energy` (`DefectFormationResult`) gives the formation energy against
  the Fermi level, `charge_transition_levels` (`TransitionLevelsResult`) the stable
  charges and the levels between them, and `band_filling` (`BandFillingResult`) the
  carriers in the bands of the crystal. They take the energies and potentials of any
  program. `VolumetricField.at(positions)` averages a field of the DFT around the atoms,
  and `plot.site_potentials` and `plot.formation_energies` draw the results.

## 2.4.0a1

The first preview of MDAPY 2.4: spin-lattice dynamics, the moments of a `SpinHamiltonian`
turning in `MolecularDynamics` on the processor and on the GPU; the two-temperature
model, with a coupling that follows the electrons, and the hot electrons of the DFT that
give its heat capacity and coupling; adaptive kinetic Monte Carlo, the dimer method and
knock-on atoms; machine-learned potentials of PyTorch; a LAMMPS calculator in MDAPY's own
dynamics; in the DFT, spin spirals, HSE06 with ultrasoft and PAW pseudopotentials and
with spin-orbit coupling, noncollinear DFT+U, phonons by perturbation theory of magnetic
crystals, with ultrasoft and PAW pseudopotentials and on several GPUs, and COHP; electron
diffraction and powder patterns from diffuse scattering. The old imports of the names
that moved to `mdapy.properties` in 2.2 are gone, as their warnings said; nothing else of
2.3 is taken away. Results that change: `PowderDiffraction` sums over the atoms by
Fourier transforms, within its tolerance of 1e-6 (`method="direct"` keeps the sums of
2.3); HSE06 with atoms or centres of inversion on points of the grid, where 2.3 dropped
part of its exchange; and noncollinear and r2SCAN fields take other paths to the same
convergence. `lorentz_polarization` of `PowderDiffraction` is deprecated. As a preview,
details may still change before 2.4.0.

### Molecular dynamics

- Spin-lattice dynamics: `mdapy.calculators.SpinHamiltonian`, the energy of magnetic
  moments of fixed sizes (the exchange of pairs as a curve of their distance or as shells
  of neighbors, an easy axis and a magnetic field, with forces, virial and the field
  `mforces` on the moments), added to a potential with `Overlay`, makes the moments of the
  column `magmoms` precess in `MolecularDynamics` while the atoms move, in the splitting
  of LAMMPS's `fix nve/spin`; `mdapy.simulation.controls.SpinLangevin` is their bath.
  `thermo` records `magnetization`, `magnetic_energy` and `spin_temperature`. A moment
  of m Bohr magnetons precesses at the rate of its field, g μ<sub>B</sub> B / ħ, and the
  pull of an easy axis is taken at the middle of each turn, which keeps the energy. On the
  processor, and on the GPU with `device="cuda"`, where the moments turn cell by cell in
  a checkerboard of eight colors, the same sweep in another order: checked against the
  processor turning the moments in that order, to rounding. The runs are those of LAMMPS
  step by step where the two agree in their equations (moments of 2 μ<sub>B</sub>, no
  easy axis or damping at the start of a turn); checked too against the Larmor
  precession, the damped motion of a moment, the frequency of a spin wave, the Langevin function and the conservation of the energy. See
  [Spin-lattice dynamics](../simulation/spin-lattice.md). `mdapy.units.BOHR_MAGNETON` is
  new.
- `mdapy.simulation.controls.TwoTemperature`: the two-temperature model, electrons with a
  temperature of their own on a grid of cells, which conduct heat between the cells and
  heat or cool the atoms of each, as LAMMPS's `fix ttm`, with a heat capacity and a
  conductivity that may change with the temperature; the energy the atoms lose to an
  `ElectronicStopping` goes to the electrons of their cell. On the processor, on many
  processes, on the GPU, and in LAMMPS as `fix ttm`. `thermo` records
  `electron_temperature` and `electron_energy`, and `md.electron_temperatures` gives the
  grid. See [Two-temperature model](../simulation/two-temperature.md).
- `TwoTemperature(coupling=(temperatures, values))`: the coupling of the electrons and
  the atoms of the [two-temperature model](../simulation/two-temperature.md) may change
  with the temperature of the electrons, as the heat capacity and the conductivity do:
  the atoms of each cell relax at the rate of the coupling at the temperature of its
  electrons at the start of the step. On the processor, on many processes and on the
  GPU; a table whose values are all the same gives the run of the number bit for bit,
  and the atoms and the electrons keep their energy together as before.
- `MolecularDynamics(..., engine="mdapy")` runs a LAMMPS calculator in MDAPY's own
  dynamics, LAMMPS computing the forces of each step, for what the LAMMPS engine does
  not do: path integrals, a `movable` column, `Switch`, a `TwoTemperature` with tables,
  with the energy of an `ElectronicStopping` or with atoms of several masses, walls and
  held atoms in a box of any orientation, more than 24 controls and restart files; the
  same run as MDAPY's EAM of the same file, to the rounding of the forces. What the
  LAMMPS engine refuses says how to get it. See
  [A LAMMPS potential in MDAPY's dynamics](../simulation/in-lammps.md#a-lammps-potential-in-mdapys-dynamics).
- `find_events` and `kinetic_monte_carlo` in `mdapy.simulation.monte_carlo`: adaptive kinetic Monte
  Carlo. Dimer searches from random pushes near chosen centres find the events out of a
  state, each joined to the state and a product, until the events found reach the
  confidence of EON; the walk draws one relevant event by its rate in harmonic transition
  state theory, with a fixed prefactor, and advances the time by the residence time of the
  state, reusing the events of states visited again. They return an `EventCatalog` and a
  `KineticMonteCarloResult`. Checked against the saddle points of
  the surface of Müller and Brown, the twelve equal hops of a vacancy in copper and the
  nudged elastic band, and the distributions of the draws. See
  [Kinetic Monte Carlo](../simulation/kinetic-monte-carlo.md).
- `mdapy.simulation.dimer` and `DimerResult`: a saddle point of the energy from one state,
  without the final one, by the dimer method of Henkelman and Jónsson (1999) with the
  turns of Heyden et al. (2005): from a minimum with some atoms pushed, the saddle point
  of a way out of it, its energy, the direction of lowest curvature and the curvature.
  See [Saddle points from one state](../simulation/dimer.md).
- `mdapy.simulation.set_pka(system, energy, direction, *, index=None, element=None)`:
  the system with a primary knock-on atom, one atom given a kinetic energy in eV along a
  direction, by default the atom (of an element) nearest the center of the box through
  its periodic directions, the start of a collision cascade, as `System.set_pka` of 1.x.
  The example [Radiation damage in tungsten and
  MoNbTaVW](../examples/radiation-cascade.md) uses it. See
  [A knock-on atom](../simulation/running.md#a-knock-on-atom).
- Molecular dynamics and minimization on many processes share the atoms when they crowd
  into some bricks of the box, as a film in a box with vacuum or a cluster: the faces of
  the bricks move along each box vector cut into bricks so that the slabs between them
  hold as many atoms, at a build of the neighbor lists where the process of the most
  atoms holds more than 1.1 times their mean, on the processor and with a GPU each. A
  film filling half the box on 4 processes cut along its normal left two of them idle
  before. See
  [How the box is split](../simulation/processes.md#how-the-box-is-split).
- `compute` of a potential on the GPU takes boxes thinner than its cutoff and the skin of
  1 Å along periodic directions, down to a cell of one atom: it computes the supercell of
  the fewest copies thicker than them and gives each atom the mean of its copies, the
  energy and the virial over the copies. It raised `InvalidParameter`; the molecular
  dynamics on the GPU still needs boxes thicker than them. See
  [On the GPU](../simulation/gpu.md).

### Potentials

- `Torch(model)` in `mdapy.calculators`: machine-learned potentials written in PyTorch,
  a model compiled ahead of time by AOTInductor into a `.pt2` package or a
  `torch.nn.Module`, that gives the energies of the atoms and their gradient with the
  vectors of the pairs. Energies, forces, virials and those of the atoms, in molecular
  dynamics, minimization and on several processes, the model on the processor or on a
  GPU of PyTorch with the steps on the processor; the pairs stay on the device between
  builds of the neighbor list; on the processor PyTorch takes MDAPY's number of
  threads. A module of Morse's potential gives the results of
  `Morse` to rounding, and the models of mirap those of `MIRAP`. Install with
  `pip install mdapy[torch]`. See [Models of PyTorch](../simulation/potentials/torch.md).

### Density functional theory

- [Hot electrons](../dft/hot-electrons.md): `DFT(electron_temperature=...)` computes a
  crystal whose electrons have a temperature of their own, with Fermi-Dirac occupations
  and as many bands as these need, its energy the free energy of the electrons, its
  forces and virial their derivatives; `last` gains `entropy` and `bands`.
  `hot_electrons` of `mdapy.properties.electronic` gives, as `HotElectrons`, the heat
  capacity, entropy, chemical potential and pressure of the electrons at each
  temperature, from a self-consistent field at each or from the density of states of
  the ground state, and their coupling to the atoms from the density of states and a
  given λ⟨ω²⟩; `table` hands the heat capacity and the coupling to `TwoTemperature`.
- `DFT(spin_spiral=q)`: spin spirals of any wave vector by the generalized Bloch theorem,
  flat or in a cone, in the cell of their atoms: the spin up of each spinor on the plane
  waves k − q/2 + G and the spin down on k + q/2 + G, the density and the fields in the
  frame that turns with the spiral, with LDA, PBE and PBEsol, energy, forces and stress,
  norm-conserving pseudopotentials. A commensurate spiral gives the energy, forces and
  stress of the supercell with its moments turned by hand, and q at the zone boundary those
  of the collinear antiferromagnet. See [Spin spirals](../dft/spin-spirals.md).
- HSE06 takes ultrasoft pseudopotentials and PAW datasets, with spin or without, at Γ and
  on a mesh of k-points: the product of two bands gains the augmentation charges of their
  projections, on the sphere of four times the cutoff of the bands as Quantum ESPRESSO (whose
  `ecutfock` is that sphere with ultrasoft species), and the exchange of each band adds
  strengths to its projectors. Inside the spheres of PAW atoms the exchange is that of the
  all-electron partial waves less the pseudo ones, with the bare Coulomb interaction as
  Quantum ESPRESSO, and the one-center terms take the semilocal part of HSE06. What it
  adds to PBE agrees with `pw.x` to 1e-12 hartree without spin and to 2e-8 hartree for a
  triplet Si₂ molecule with spin; the forces and the stress take the
  augmentation moving with the atoms and changing in a strain. With symmetry it solves the
  irreducible k-points, the projections of the image of each band made at its own wave
  vector. It solves complex bands, without spinors, DFT+U or band groups for now. See [the
  HSE06 hybrid](../dft/functionals.md#the-hse06-hybrid).
- HSE06 takes noncollinear spins and spin-orbit coupling on a mesh of k-points: each band
  is a spinor and two bands exchange through the product of their spinors summed over
  both components, the PBE part the multi-collinear one of noncollinear spins. Spinors
  solve every k-point of the mesh and take no band group. The first steps in single
  precision (`precision="mixed"`) hold the exact exchange too, in single precision. See
  [the HSE06 hybrid](../dft/functionals.md#the-hse06-hybrid).
- HSE06 takes DFT+U and the constraint of the moments, the occupations of the orbitals
  carried from the field of PBE into that of HSE06. See [the HSE06
  hybrid](../dft/functionals.md#the-hse06-hybrid).
- HSE06 keeps its short-range exchange where the gradient of the density vanishes, at
  atoms and centres of inversion on points of the grid, which it dropped there: diamond
  silicon on 32 points a side moved off them changed its energy by 9.4e-3 hartree, now by
  as much as PBE (5e-8 apart). With spin-orbit coupling and moments that start parallel,
  HSE06 takes the spin axis of PBE in its gradients, as Quantum ESPRESSO does: bcc iron
  agrees with `pw.x` on what HSE06 adds to PBE to 4e-8 hartree.
- DFT+U with noncollinear spins and with spin-orbit coupling: the occupations of the
  orbitals on both spins, complex, and E_U = (U/2) Tr[N − N N], as Quantum ESPRESSO's
  noncollinear DFT+U; `last["hubbard_occupations"]` gives each atom (2, 2, 2l + 1, 2l + 1)
  complex128. With spin-orbit coupling it takes norm-conserving pseudopotentials, the
  orbital of a fully relativistic one the mean of j = l ± 1/2. See
  [DFT+U](../dft/functionals.md#dftu).
- r2SCAN takes DFT+U, adaptive damping and mixed precision: the kinetic energy density is
  mixed along with the occupations of the orbitals, enters the model of the adaptive
  damping with its potential, and the steps in single precision apply its term of the
  Hamiltonian in single precision. Its residual now joins the least squares of Pulay's
  mixing once the moments are no longer held: a sheared cell of two iron atoms converged
  in 25 steps with adaptive damping, and not in 100 before. See [the r2SCAN
  meta-GGA](../dft/functionals.md#the-r2scan-meta-gga).
- Pulay's mixing of noncollinear spins keeps the last 16 steps instead of 8: 59
  noncollinear fields of iron (thermal frames of a training set) converged in
  0.69 of the steps, none in more, and one that did not converge in 150 steps converged in
  69. Collinear fields keep 8.
- `DFT(bands_on_host=True)` keeps the bands of every k-point and spin in the memory of the
  host and copies those of each to the GPU while they are solved or added up, so that the
  GPU holds the bands of one k-point instead of all of them: small cells of many k-points,
  as noncollinear cells on dense meshes or several such calculations on one GPU, no longer
  run out of memory of the GPU. The results are those of the bands on the GPU to the last
  bit, at a cost of 1-2 % of the time on a V100. See
  [Bands on the host](../dft/gpus.md#bands-on-the-host).
- The Davidson eigensolver of the DFT with ultrasoft and PAW pseudopotentials applies the
  nonlocal parts of H and S in one product: SCF runs of 108 to 256 atoms take 9 to 18 %
  less time on a V100, with the same steps and energies.
- Band groups of large cells solve the Rayleigh–Ritz step together: each process makes a
  part of the eigenvectors of the subspace instead of all of them, with the same results
  to the last digit. Silicon of 512 atoms at Γ on eight V100 of one node: 20.9 s instead
  of 21.3 s; the reduction to tridiagonal form, 3.9 s of the 5.4 s of the eigensolver,
  is still made on each GPU.
- The labels of the DFT say more of how they were computed: `info["dft"]` holds the
  commit of the sources of MDAPY and of its GPU part, the form of the gradient correction
  of noncollinear spins, the inner radii of the spheres of the constraint, the steps of the
  field and its last residual, which spheres `magmoms` come from and whether the energy is
  less that of the constraint; the column `sphere_moment` gives the moments within the
  spheres of `moment_radius` also where the constraint gives `magmoms` from its own. See
  [What each label keeps](../dft/logs.md#what-each-label-keeps).
- `ElectronicStructure.cohp(cutoff)`: the crystal orbital Hamilton and overlap populations
  (COHP, COOP) of every pair of atoms closer than the cutoff, and their integrals up to the
  Fermi level, from the bands on a mesh projected on the pseudo-orbitals of the atoms made
  orthonormal, as LOBSTER's projected COHP, in a `CrystalOrbitalPopulations`; with collinear
  spin, norm-conserving, ultrasoft and PAW pseudopotentials. See [Bonds, COHP and
  COOP](../dft/bonding.md).
- `ElectronicStructure.elf()` of magnetized spinors, with noncollinear spins or a moment
  with spin-orbit coupling: the two spins along the magnetization at each point, and a von
  Weizsäcker term that adds the turning of the magnetization, the least kinetic energy
  density of spinors there, so that the ELF is that of collinear spins where the
  magnetization keeps its direction. See
  [Densities and potentials on the grid](../dft/fields.md#definition).
- Phonons by perturbation theory ([`ElectronicStructure.phonons`](../dft/dfpt.md)) take
  collinear spins: magnetic crystals such as iron and nickel, each spin in its own
  potential, with the operations of the crystal that keep the moments of the atoms.
- Phonons by perturbation theory take ultrasoft pseudopotentials and PAW datasets,
  with or without collinear spins, and any cutoff of the density (`ecutrho`), the bands
  then on their smooth grid. With them the symmetry of the crystal reduces the wave
  vectors of the phonons, each still on the whole mesh of the electrons, for now.
- Phonons by perturbation theory run on several processes (a `DFT` with `comm`, started
  by `mpirun`, a GPU each): the wave vectors of the phonons that the symmetry does not
  relate are shared among the processes, and every process gets the same `Phonons`. It
  raised `InvalidParameter`. See
  [The electronic structure on several GPUs](../dft/gpus.md#the-electronic-structure-on-several-gpus).
- `Phonons.with_dielectric` of a sheet: the non-analytic correction of a polar sheet in
  vacuum, screened by itself, whose longitudinal optical modes rise above the transverse
  ones linearly from Γ instead of splitting there, as Quantum ESPRESSO's `matdyn.x` with
  `loto_2d` (Sohier et al. 2017), from the dielectric tensor of the sheet in a periodic
  box of its height. Against the exact sheet of springs and point dipoles, summed over the
  lattice by Ewald's method, the frequencies between the wave vectors of a 6 × 6 supercell
  are right to 1.5e-3 THz of 50, against 1.3 THz without. See
  [Phonons](../properties/phonons.md#results).

### Analysis

- `mdapy.analysis.ElectronDiffraction(zone_axis, voltage, k_max, thickness)`: the selected
  area electron diffraction pattern of a periodic box of any shape: an
  `ElectronDiffractionResult` of the reciprocal lattice vectors of the box on the Ewald
  sphere of the beam, with their kinematic intensities and their coordinates on the plane
  of the pattern, as LAMMPS's `compute saed` gives them for orthogonal boxes; and
  `mdapy.elements.electron_form_factors(elements, q)`, the scattering factors of the elements for electrons of Peng et al. (1996). See
  [Electron diffraction](../analysis/electron-diffraction.md).
- Powder patterns from diffuse scattering: `DiffuseScatteringResult.powder()` averages
  a cube around the origin into a `PowderProfile`, whose `pattern()` is that of
  `PowderDiffraction` with its `diffuse` and `bragg` parts; `partials=True` keeps the
  `amplitudes` of each element for `partial()` and `weighted()`, and the results record
  `subtract_mean` and `laue`. See
  [Powder patterns](../analysis/diffuse-scattering.md#powder-patterns).
- `anomalous={"Ta": (f1, f2)}` of `DiffuseScattering` and `PowderDiffraction`: the
  anomalous terms f′ and f″ of X-rays near an absorption edge, complex form factors
  f(q) + f′ + i f″, with which q and −q scatter differently; Laue units are then over
  the mean of |f − ⟨f⟩|², and `symmetrize="cubic"` averages q and −q.
  `DiffuseScatteringResult` also gives its `radiation`.
- `PowderDiffraction(method="auto")` computes the sums over the atoms by a fast Fourier
  transform for atoms on a grid of the box and by a non-uniform one within `tolerance`
  (default 1e-6) otherwise, in boxes of any shape: 65,536 displaced atoms to |h| = 5.4
  r.l.u. in 14 s and 1.4 GB instead of 242 s and 2.0 GB on 8 threads. `method="direct"`
  keeps the sums at each wave vector of 2.3, to the last digit. The default `"auto"`
  changes the patterns within the tolerance: each bin between the Bragg peaks within twice
  `tolerance` of the diffuse level of the direct sums, which a test checks, in orthogonal
  and triclinic boxes. Broadening spreads each bin over the Gaussian within the width
  where it falls to 1e-16 of its peak instead of over all bins, the same to 1e-14.
- `PowderDiffraction(lorentz=True, polarization="unpolarized")` set the Lorentz and the
  polarization factors apart; `lorentz_polarization` is deprecated, warns with a
  `DeprecationWarning`, refuses `lorentz` or `polarization` other than their defaults,
  and goes in 3.0.

### Removed

- The old imports of the names that moved to `mdapy.properties` in 2.2, which warned in
  2.2 and 2.3: the module `mdapy.lattice_dynamics`, and in `mdapy.simulation` the
  properties such as `free_energy`, `melting_point`, `stacking_fault_energy` and
  `vacancy_formation_energy` with their results. Import them from
  `mdapy.properties.phonons`, `.elastic`, `.transport`, `.thermodynamics` and `.defects`,
  where their warnings pointed. See [Compatibility](compatibility.md).

## 2.3.4

Sixty-two fixes and nothing else, most of them for results that were wrong without an error.
Results to look at again, the most serious first; the entries below say which change and how to
tell:

- Forces, energies and virials: molecular dynamics on several GPUs in slanted boxes with atoms
  held on a face; computations of `DFT` for ferromagnets with the default number of bands, with
  `restart` after an atom moved far, with HSE06 and `smearing="methfessel-paxton"` or with
  datasets written by atompaw; `VASP` with a `MAGMOM`, `M_CONSTR` or `EFOR` of each atom where the
  elements are not grouped; virials of `DFT` at the default `tolerance`, and its elastic constants
  with `kspacing`; elastic constants and phonons of crystals whose atoms of one element have
  different magnetic moments, or moments that are vectors; `kinetic_energy_density` and `elf` with
  ultrasoft pseudopotentials and PAW datasets.
- Training data: virials from OUTCAR files with `ISIF = 1`; energies, forces and stresses that
  `from_ase` took from atoms changed after their calculation; `Predictions` of a potential that
  may give no finite number.
- Structures: `build_crystal("graphite")` with two elements; `insert_dislocation` where the sign
  matters; CIF files with coordinates of two or three digits; PDB files without element columns,
  with alternate locations or with repeated serials; POSCAR files with selective dynamics along
  some directions or with Direct velocities; `combine` of systems with types, for LAMMPS data
  files, or where one part has a `movable` column; `add_vacuum` with atoms outside the box;
  `twin_lamellae` of cells with masses or charges; `replicate` with bonds in a tilted box, or, as
  `orthogonal_cell`, with image flags that do not follow the bonds; and
  `orthogonal_cell(minimal=True)` with bonds.
- Trajectories: mean squared displacements, diffusion coefficients and unwrapped positions from
  LAMMPS dumps with both `xu yu zu` and `ix iy iz`, or over several runs of molecular dynamics
  joined; velocities, forces and energies of frames read with a `topology`; vectors and tensors in
  dumps written with `triclinic="restricted"`.
- Dynamics and thermodynamics: `free_energy` and Langevin dynamics with `keep_momentum=True` of
  atoms of unequal masses; `free_energy` of isotopes, and LAMMPS runs with a `mass` column; group
  velocities and thermal conductivities of crystals with isotopes in order; `binary_phase_diagram`
  with two phases at one composition.
- Analyses: those of a list that `NeighborList.within` made from a list of nearest neighbors;
  `TimeAverage` of components of the positions; `AtomicTemperature` in small boxes;
  `AtomicDisplacement` with repeated ids; `SpatialCorrelation` of atoms outside the box;
  selections by columns with NaN.

### Fixes

- Fixed: **wrong forces in molecular dynamics on several GPUs with atoms exactly on a face of a
  slanted box**, such as a hexagonal cell. Atoms held there, as by `Hold`, gave wrong forces
  at every second step, by up to some eV/Å on the atoms around the face: please run such
  simulations again. Runs that start from a perfect crystal had wrong forces at their first
  step alone. An atom and its copy on another GPU were wrapped to opposite sides of the box
  by rounding. Since 2.3.0. Not affected: runs on one GPU or on the processor, also with many
  processes, straight boxes, runs whose barostat changes the box at every step, and
  `minimize`.
- Fixed: **virials of `DFT` off at the default `tolerance`.** As the forces before, the virial
  is now corrected for the change of the potential in the last step, and is within about
  0.01 GPa of that of the converged field. It was off by 0.02 to 0.16 GPa in iron without
  moments with the ultrasoft pseudopotential of GBRV, and by some 0.02 to 0.06 GPa in magnetic
  iron, copper and its alloy with aluminium, where the energy was right to 1e-7 eV. Stresses,
  pressures, cells relaxed with them and virials as labels of a dataset change by as much.
  Energies and forces stay the same, and so does the virial of a tightly converged field: at
  `tolerance=1e-8` it was off by up to 0.03 GPa in the same iron.
- Fixed: **too few bands for ferromagnets, without a warning.** With a smearing and no `bands`
  given, `DFT` took 1.2 N/2 bands for N electrons, which does not know the moment. For iron
  with 16 electrons it is 9.6 bands an atom in cells of three atoms or more, while a k-point
  where the d bands of one spin and an s band all lie below the Fermi level fills 10.
  Close-packed stacks of four and six atoms at 2.7 μB an atom came out 4 and 10 meV an atom
  too high and their stress 0.7 and 1.4 GPa off, four atoms of bcc iron at 3.6 μB in another
  state. The first count now follows the first `magmoms` too, and more bands are added where
  electrons belong above them (the new `last["electrons_above"]`), as with a wide smearing;
  with `bands` given, and with HSE06, a warning says when they may be too few. A result of an
  earlier version may be affected if `last["top_occupation"]` is above 1e-8, and is not if it
  is below; whether it is, a run with more `bands`, or with this version, tells. Energies,
  forces, virials and moments change where electrons were left out, and by nothing beyond the
  tolerance elsewhere.
- Fixed: **Langevin dynamics with `keep_momentum=True` too hot for atoms of unequal masses.** In
  MDAPY's dynamics each atom gave up an equal share of the momentum of the noise, as in LAMMPS,
  which leaves the temperature too high by about 1/N for N atoms: 1.8 % for 32 atoms, half of
  them four times as heavy as the others, 0.06 % for 1000. Each now gives up a share by its
  mass, which leaves the [equilibrium](../simulation/ensembles.md#thermostats). `free_energy` of
  solids of several elements runs such dynamics, and its results change with it. Runs of equal
  masses are unchanged but for the rounding.
- Fixed: **elastic constants of a `DFT` with `kspacing`.** The number of k-points is rounded up
  for each cell, so that the mesh could change from one strained cell to the next, and the
  difference of the two meshes went into the results: 8 GPa of C11 of aluminium at 0.12 1/Å.
  `elastic_constants`, `md_elastic_constants`, `thermal_elastic_constants` and `quasi_harmonic`
  now hold the mesh over their [small strains](../dft/convergence.md#elastic-constants-of-a-metal).
  Results at a `kspacing` where the mesh changed will differ; with `kpoints` they stay the same.
  With `kspacing`, these functions no longer change `last` of the calculator, and with
  `restart=True` they start from the atoms and `magmoms`, not from the calculator's last field.
- Fixed: **the symmetry of crystals with magnetic moments.** `elastic_constants`,
  `thermal_elastic_constants`, `phonons`, the force constants and all that comes from them took
  atoms of one element for alike whatever their moments, in `DFT(magmoms=...)` or in a column
  `magmoms`, so that an antiferromagnet or a ferrimagnet could get the constants and the
  frequencies of too high a symmetry, such as C33 = C11 for a cubic crystal with layers of
  opposite moments. `primitive_cell` merged atoms of different moments. Only operations between
  equal moments are used now, and of moments that are vectors, or with `spin_orbit=True`, only
  translations, which takes longer. Results of ferromagnets with one moment for each element,
  given as numbers and without spin-orbit coupling, were right, and so was `symmetry=False`.
- Fixed: **the group velocities of crystals with isotopes in order.** Where atoms that are
  equivalent but for their mass have different ones in a `mass` column, `group_velocities`,
  `thermal_conductivity`, `thermal_elastic_constants` and the average of `phonons_from_frames`
  took too high a symmetry. The masses count now. The frequencies of `phonons` were right, and so
  was a crystal with one mass for each element.
- Fixed: **wrong `kinetic_energy_density` and `elf` of `electronic_structure`** with ultrasoft
  pseudopotentials and PAW datasets, and wherever `ecutrho` is above four times `encut`: the
  values of the coarser grid of the bands stood in the array of the grid of the density. Please
  compute them again. Since 2.3.0. Energies, forces and stresses were not affected.
- Fixed: **HSE06 of `DFT` with `smearing="methfessel-paxton"`** left the bands of negative
  occupation out of the exact exchange but not out of the rest of the energy: aluminium came
  out too low by some 6 meV per atom at a `sigma` of 0.54 eV and 1.3 meV at 0.27 eV (estimated
  to first order). The two now raise `InvalidParameter`: please compute such results again with
  another smearing. The others, whose occupations are never negative, were not affected. Since
  2.3.0.
- Fixed: **PAW datasets that atompaw writes in the UPF format** were read only up to the
  `mesh_size` of their header, which is smaller than the radial grid of the file, in some files
  inside the first bohr. The functions are now read whole: energies, forces and virials with
  such files change, and are to be computed again.
- Fixed: with **`DFT(restart=True)` or `"second_order"`**, a computation of atoms far from
  those of the last (the next image of a nudged elastic band, the other end of a hop)
  started from the density, the magnetization and the bands of the old places, however far
  the atoms had moved. Where a neighbor had hopped into a vacancy of diamond, the moment of
  the cell came out reversed, −2 instead of 2 μB, at the energy of a cold start. It now
  starts cold when an atom is more than 0.25 Å from where it was, and a computation that
  does not converge from the last ground state starts again from the free atoms.
  `last["restarted"]` of HSE06 was True on a cold start too.
- Fixed: **`NeighborList.within` of a list of nearest neighbors with pairs missing.** Where an
  atom has more neighbors within the cutoff than the list holds, the shorter list lacked them,
  and analyses within a cutoff, such as `CoordinationNumber`, took it for a complete one. It now
  raises `InvalidParameter` beyond the smallest distance of an atom to its last neighbor, up to
  which the list is complete. Lists built with a cutoff were and are right.
- Fixed: **`spin_orbit` missing in the record of a `DFT`.** `DFT.last["parameters"]`, the logs and
  the labels left it out, so that a `DFT` made again from the `arguments` of a computation with
  spin–orbit coupling was one without it: add `spin_orbit=True` to those of earlier versions.
  The computations themselves were right.
- Fixed: **`build_crystal("graphite", ...)` with two elements** put one element in each layer. Both
  are now in every layer, as in boron nitride, with unlike atoms above each other. Graphite itself
  was and is right.
- Fixed: **the sign of the dislocation of `insert_dislocation` for three of the six choices of
  axes.** With (`line`, `normal`) = (x, y), (y, z) or (z, x) the Burgers vector along +`line`
  was the opposite of `burgers`. It is now `burgers` for every choice, as documented. The
  default, a line along z and a normal along y, was right, and so were `dislocation_cylinder`
  and `dislocation_quadrupole`. A dislocation of the other sign has the same energy in most
  crystals, but it moves the other way under a stress: with these axes, look at earlier results
  again where the sign matters.
- Fixed: **`replicate` of a system with bonds or other terms and without an `image` column** joined
  other copies than the nearest where a term crosses the boundary of a tilted box, so that some
  bonds of the copies were too long. Systems in straight boxes, and those with an `image`
  column, were right.
- Fixed: **`replicate` and `orthogonal_cell` of a system whose image flags do not follow its
  bonds**, such as flags of zero with a bond across the boundary, or a chain without ends: the
  bond joined two atoms of one copy, which are far apart in the larger box. All terms now join the
  nearest images, as without an `image` column.
- Fixed: `primitive_cell`, and `orthogonal_cell` with `minimal=True`, kept the `energy` and the
  `virial` of the whole crystal in the info of the smaller cell.
- Fixed: **`orthogonal_cell(minimal=True)` lost the bonds and other terms between atoms of
  different primitive cells.** It now raises `InvalidParameter` for them; without `minimal` they
  are kept.
- Fixed: **`SpatialCorrelation` of atoms outside the box.** An atom less than one cell of the grid
  below the lower face of the box counted in the first cell. It now counts in the last cell
  along a periodic direction, so that the functions are the same for every image of the atoms,
  and is left out along an open one. Atoms inside the box give the results they gave, except
  that an atom on the edge of two cells is now always in the upper.
- Fixed: `SpatialBinning` left out an atom a rounding error below the lower face of a periodic
  box. It now counts in the first bin.
- Fixed: **`combine` of a system with a `movable` column and one without** held the atoms of the
  latter in place in minimizations and dynamics. They now move.
- Fixed: **`add_vacuum` with atoms outside the box.** Along a direction that is not periodic it
  moved them to the other side, which cut the crystal; they now stay. Along a periodic one an
  atom a rounding error below the boundary went to the other surface, and now stays in its
  plane; an `image` column goes with the atoms.
- Fixed: **`twin_lamellae` lost the masses, types, charges and other columns of the cell**, and now
  keeps them, so that a mass or a charge set by hand has to be looked at in crystals of earlier
  versions. It refuses a cell with a topology, whose terms it lost, and a number of `layers`
  that is not whole, such as 2.5, for which it took 2.
- Fixed: `build_polycrystal` kept the `atomic_energies` and `atomic_virials` that a calculator had
  computed for the unit, which are not those of the atoms in the grains. They are now left out,
  as the forces were.
- Fixed: `vineyard_rate` and `activation_volume` took two states of other elements, and
  `vineyard_rate` of other masses, whose results mean nothing. They now raise
  `InvalidParameter`.
- Fixed: **a potential that gives no finite number looked right in `Predictions`.** `rmse` left
  its frames out, as those without labels, and `worst` put them last. The error is now
  infinite, and `worst` puts these frames first.
- Fixed: **`TimeAverage` of a component of the positions**, such as `"positions.z"`, or of an
  expression with them averaged the positions in the box, also with `unwrap=True`, the
  default, so that an atom that crossed a boundary had its mean in the middle of the box.
  They now follow the atoms, as `"positions"` did.
- Fixed: **the masses of isotopes in `free_energy` and in LAMMPS.** `free_energy` took the
  masses of the elements where MDAPY's dynamics took those of a `mass` column, an error of
  3/2 kT times the logarithm of their ratio. LAMMPS moves the atoms with the masses of the
  elements or of the potential's file, without a word: `MolecularDynamics` with a `LAMMPS`
  calculator, and all that runs on it, now raises `InvalidParameter` where the `mass` column
  differs from these by more than 0.5 %.
- Fixed: **`binary_phase_diagram` with two free energies at one composition**, such as two
  structures of an element, or a compound at an end of a solution, could name the higher one
  stable, and drew a tie line of no width. Only the lowest counts now.
- Fixed: `plot.phase_diagram` did not draw a boundary that moves by more than 0.1 in the
  fraction from one temperature to the next, nor those of two gaps between the same phases at
  one temperature. It now follows each of them.
- Fixed: **`AtomicTemperature` in a box thinner than twice the cutoff** counted a neighbor once
  for each of its images, and gave too low a temperature. Each atom now counts once.
- Fixed: `RingStatistics` with the bonds of a topology, `build_polycrystal` with molecules and
  `read_ca` took for the nearest image of an atom the one nearest in the fractions of the
  box, which in a thin tilted box can be another. They now take the nearest.
- Fixed: `farthest_point_sampling` returned points twice where fewer differ than were asked
  for, and now raises `InvalidParameter`.
- Fixed: `SurfaceMesh(regions=True)` counted flat pieces, of atoms in one plane, as solid
  regions of zero volume, and no longer does. A single atom in a periodic box, and two atoms at
  the same position, raise `InvalidParameter`.
- Fixed: `AtomicDisplacement` with ids that repeat measured atoms from the place of another one. It
  now raises `InvalidParameter`.
- Fixed: `GrainSegmentation` took the `PTMResult` of another system of as many atoms. It now raises
  `InvalidParameter`.
- Fixed: an `AdaptiveTimestep` whose `min_timestep` is not below the time step of the dynamics,
  without a `max_timestep`, ran at that time step without a word. The run now raises
  `InvalidParameter`.
- Fixed: **`from_ase` took results of a calculator that were not those of the atoms**: those from
  before the atoms moved, or of other atoms that a shared calculator computed last. It now takes
  them only where they belong to the atoms as they are, as ASE judges. And where the calculator
  gives forces and a `free_energy`, this is now the energy, from which the forces derive, as the
  OUTCAR reader takes it; with a smearing it differs from the `energy` of ASE's DFT calculators.
- Fixed: **a `MAGMOM` of each atom in `VASP` went to other atoms** where the
  elements of the system are not grouped: the POSCAR holds the atoms of each element together, and
  the INCAR kept the order of the system. The values now follow their atoms, as do those of
  `M_CONSTR`, `EFOR` and `PHON_BORN_CHARGES`, given as sequences or as text such as `"2*5 2*0"`.
  Earlier magnetic computations of such systems began from other moments.
- Fixed: **the image flags of a run began at 0**, not at those of the starting system, in MDAPY
  and in LAMMPS. The unwrapped positions of runs joined, each from the `system` of the last,
  jumped, and with them mean squared displacements and diffusion coefficients. The flags now go on
  from run to run and over restarts. In LAMMPS, atoms that began outside the box, or by rounding
  beside a face, jumped by a box vector in the first step.
- Fixed: **`from_ase_calculator` gave zero forces for atoms that a `movable`
  column holds**, and gives the full ones now, as MDAPY's own calculators do. Dynamics and
  minimizations, which hold the atoms themselves, are the same.
- Fixed: the calculator of `to_ase_calculator` did not notice another array of the atoms and
  gave the energy and forces of the one before. This concerns calculators of your own that read
  such a column; those of MDAPY read none.
- Fixed: **`combine` of two systems with types** left one number for two elements, such as copper
  and aluminum both of type 1, and a LAMMPS data file then made them one. The added atoms now get
  the type of their element or a new one, and writing a data file with a type of two elements
  raises `InvalidParameter`. The `image` flags of the added atoms, which count the vectors of
  their own box, are 0 along those the two boxes do not share.
- Fixed: **a comparison with NaN in a condition** counted NaN as larger than
  every number, so that `where("v > 2")` and `filter` selected its atoms. It is now false, as in
  NumPy, but for `!=`; `not v < 2` selects them.
- Fixed: `to_ovito` gave some bonds in strongly tilted boxes an image of their second atom that is
  not the nearest, so that OVITO drew them too long.
- Fixed: a run took options that nothing in it reads without a word, such as
  `md.run(n, temperature=300)`, which without an ensemble runs at constant energy. It now warns,
  naming them.
- Fixed: `where(element="Cuu")` selected nothing, and now raises `InvalidParameter`, as the
  condition `"element == 'Cuu'"` does.
- Fixed: **LAMMPS dumps with `xu yu zu` (or `xsu ysu zsu`) and `ix iy iz`.** The positions held
  the images already, and the `image` column counted them a second time in `unwrap`,
  `MeanSquaredDisplacement` and every other analysis that follows the atoms. The flags now stay
  plain columns `ix`, `iy` and `iz`. Results of dumps with `x y z ix iy iz`, or with `xu yu zu`
  alone, do not change.
- Fixed: **`read_trajectory` with a `topology`** gave each frame the velocities, forces,
  energies, virials, moments and the information (energy, stress, time and so on) of the topology
  where the frame had none. They are now left out. So a dump without `vx vy vz`, read with a data
  file that `write_data` of LAMMPS wrote with velocities, gave temperatures and velocity
  correlations that mean nothing.
- Fixed: **LAMMPS dumps written with `triclinic="restricted"`** from a box in another
  orientation kept `magmoms`, `mforces`, `atomic_virials`, `born_charges` and other vectors and
  tensors in the old orientation. Those that MDAPY knows are now turned, and a warning names the
  other columns of 3, 6 or 9 values. Write such dumps again if you use these columns.
- Fixed: **OUTCAR files with `ISIF = 1`.** VASP computes only the trace of the stress then, and
  its components are not reliable, but they were read as `info["virial"]`. They are now left out,
  with a warning. The virials of training sets made from such files are not to be trusted, nor the
  pressures of a potential trained on them. Files with `ISIF` from 2 on were right, and those with
  0, the default of molecular dynamics, hold no stress.
- Fixed: **CIF files with special positions of two or three digits**, such as 0.333, 0.667, gave
  several atoms a few hundredths of an Å apart, mostly in large cells. They are now one atom, at
  the mean of its images. A site of any number of digits on a special position lies on it exactly,
  which moves it by the error of its digits. Atoms that remain closer than 0.5 Å give a warning.
- Fixed: CIF files without `_atom_site_type_symbol` warn of labels that may name two elements,
  such as `CA1`. The element read is the same as before.
- Fixed: **PDB files.** Without the element columns, hydrogen names of four characters such as
  `HG11` and `HE21` were mercury and helium. Atoms with alternate locations were all read, on top
  of each other; the first is now kept, with a warning. Serials that repeat gave equal ids, and a
  `CONECT` bond to one of them went to the last such atom; the atoms are now numbered from 1 and
  such bonds left out, with a warning.
- Fixed: CIF and PDB files with deuterium or tritium (`D`, `T`) were refused. They are now read,
  as hydrogen with its mass in the `mass` column.
- Fixed: **POSCAR files with selective dynamics along some directions.** VASP takes the flags
  along the lattice vectors, and `movable` is along x, y and z; reading and writing now convert
  them, `to_pymatgen` and `from_pymatgen` as well, and warn where they cannot. This concerns atoms
  with both `T` and `F` in boxes whose lattice vectors are not along x, y and z in this order.
- Fixed: Direct velocities of a POSCAR were read as lattice vectors per fs, which is right for
  `POTIM = 1` only. The time step is not in the file, so they are left out, with a warning. A
  line other than a blank one or one that starts with C or K means Direct, as in VASP. The
  velocities that VASP and ASE write were right.
- Fixed: a left-handed box was written to POSCAR as it is, at which VASP stops. **b** and **c**
  are now swapped, and with them the `kpoints` of the `VASP` calculator and the INCAR tags that go
  by the lattice vectors, such as `IDIPOL` and `NGZ`.
- Fixed: a CIF file with the Hall symbol of its space group alone, without the operations, was
  read as P1, with too few atoms. It is now refused, as with the other names of the group.
- Fixed: extended XYZ files with an integer beyond `int64` or a list of uneven lists in `info`
  raised bare errors of NumPy. They are now read and written, and an MDAPY file with such an
  integer raises `InvalidParameter`.
- Fixed: text with a line break in `info` made an extended XYZ file that could not be read. It is
  now escaped; a key with a line break raises `InvalidParameter`, as does a carriage return in
  the comment of a POSCAR.

## 2.3.3

Two fixes and nothing else: `MEAM` on the GPU, and molecular dynamics on several GPUs in
boxes with empty space. Some runs of the second kind were wrong without an error. Please read
whether yours are among them.

- Fixed: **forces that are not numbers from `MEAM` on the GPU.** Where an atom screens the pair
  of two others with C equal to Cmin to rounding, the three could get forces that are not
  numbers; a simulation then stops with "the energy or the forces are not finite". Seen in
  mixed precision, after 262 steps of 864 000 atoms of copper; in double precision it is far
  less likely. Since 2.2.0. The processor is not affected.
- Fixed: **wrong energies and forces, without an error, in molecular dynamics on several GPUs
  when a process has no atoms left.** Each process holds the atoms of its brick of the box.
  Where the last atoms of a brick left it during a run, and atoms of the bricks around stayed
  within the reach of the potential, the process took these for its own. As long as this
  lasted, the potential energy counted them twice with every potential, and with `NEP`,
  `Tersoff` and `StillingerWeber` the forces, and so the motion of the atoms, were wrong. The
  temperature and the pressure in `thermo` were nan, by which such a run can be told, and a
  Nosé–Hoover thermostat spread this to all the atoms. It takes a box with empty space: a
  film, a wire or a cluster in vacuum, a large void, a crystal that breaks. A box filled with
  atoms is not affected, nor is a run on one GPU or on the processor. Since 2.3.0. Please run
  such simulations again. A run with a brick empty from the start stopped with "the GPU needs
  atoms"; it now runs.

## 2.3.2

One fix of 2.3.0 and 2.3.1 and nothing else. Some forces of the DFT with spin were wrong
without an error. Please read whether yours are among them.

- Fixed: **wrong forces on atoms around which one spin holds no electron.** In a cell with
  spin, `DFT` gave wrong forces on hydrogen atoms apart from one another, or on one far from a
  surface or a molecule: with PBE by 1 eV/Å and more, with the local density by 0.01 eV/Å. A
  tighter `tolerance` did not help. The energies were right, and so were the forces on atoms
  around which both spins hold electrons. The correction for a field that is not fully
  converged took the potential of the empty spin, which nothing converges; each atom's density
  now takes the polarization of the field around it. Since 2.3.0. Please compute such
  relaxations and runs of molecular dynamics again.

## 2.3.1

Fixes of 2.3.0 and nothing else. Some results of 2.3.0 were wrong without an error: phonons
and dielectric tensors of the DFT with DFT+U, its bands with constrained moments, averages
over runs of molecular dynamics that repeat one seed, and forces from a neighbor list that an
analysis has sorted. Please read whether yours are among them.
Restart files are read only by the version that wrote them: finish runs from files of 2.3.0
with 2.3.0.

- Fixed: **wrong phonons and dielectric tensors with DFT+U.** `phonons` and `dielectric` of
  `electronic_structure` left out the U of a `DFT(hubbard=...)` in the response: the optical
  mode of silicon with U = 4 eV came out at 17.49 THz, where displaced atoms give 17.71 THz,
  and its ε∞ and Born effective charges lacked the U too. Both now raise `InvalidParameter`.
  Please compute phonons with DFT+U again from displaced atoms, with
  [`phonons(system, DFT(...))`](../properties/phonons.md), and do not use ε∞ and charges
  computed with DFT+U.
- Fixed: **wrong bands with constrained moments.** `energies`, `band_structure`, `dos`,
  `projected_dos`, `populations`, `unfold`, `thermal`, `mesh_error`, `magnetic_anisotropy` and
  `dielectric` of a `DFT(constrain_moments=...)`, `True` or `"penalty"`, left out the field
  that holds the moments: bands of silicon held at 0.3 Bohr magneton an atom were wrong by up
  to 0.8 eV. They now raise `InvalidParameter`; please do not use such results of 2.3.0. The
  density, the magnetization, Bader's charges and the other fields on the grid are
  those of the held state, as before.
- Fixed: `electronic_structure` ended the process with a segmentation fault with
  `DFT(functional="hse")`, and failed with `DFT(restart=...)` for every functional. The
  density, `elf`, `bader`, the potential and the work function of a field of HSE06 are now
  given. Its bands at other wave vectors, the densities of states and the phonons and
  dielectric tensors by perturbation theory are not computed yet and raise
  `InvalidParameter`; the eigenvalues at the k-points of the field are in the file of
  [`DFT.save`](../dft/logs.md#the-ground-state-in-a-file).
- Fixed: **a noise that repeats.** Every run with a `seed` started the random numbers of that
  seed again, so that consecutive runs of one `MolecularDynamics` with the same seed (a loop
  of short runs with one seeded `Langevin`, the `"langevin"` thermostat of `run` with one
  `seed`, path integrals included, or an equilibration and a production run with the same
  seed) drew the same noise in each. Averages over such runs are correlated and their errors
  larger than they look; please run them again. In MDAPY's dynamics the runs with a seed now
  draw [one sequence](../simulation/ensembles.md#seeds-over-several-runs), each going on
  where the last stopped, on the processor, the GPU and many processes: `run(k)` then
  `run(n - k)` is `run(n)`. With the LAMMPS engine each later run with a seed draws other
  numbers than the runs before. The results of scripts that give one seed to several runs
  change from the second run on; a single run, runs with different seeds and runs without a
  seed are as before.
- Fixed: **wrong forces**, without an error, of `NEP`, `MIRAP`, `MEAM`, `Tersoff` and
  `StillingerWeber` on the processor from a `NeighborList` given to them, then to an
  analysis that sorts the nearest neighbors, such as polyhedral template matching or common
  neighbor analysis, and then to the potential again. Molecular dynamics and minimization,
  which keep lists of their own, were not affected.
- Fixed: a `DFT` calculation could, rarely, wait forever when the memory of an earlier
  pseudopotential was freed while the tables of another were kept.
- Fixed: a `MIRAP` model on the GPU stopped with `CUDA: invalid argument (kernel launch)` when
  another model that needs less memory was made after it in the same process: in double
  precision, and in mixed precision for models of other sizes than mirap's own. No result
  was wrong.

## 2.3.0

MDAPY 2.3: its own plane-wave density functional theory on NVIDIA and AMD GPUs,
`mdapy.calculators.DFT`, with norm-conserving, ultrasoft and PAW pseudopotentials, LDA,
PBE, PBEsol, r2SCAN and HSE06, DFT+U, collinear and noncollinear magnetism with spin-orbit
coupling and constrained or relaxed moments, the electronic structure of a field (bands,
densities of states, charges, dielectric response, phonons by perturbation theory,
magnetic anisotropy), and its k-points and bands shared by several GPUs; MIRAP, the
machine-learned potential of [mirap](https://github.com/mushroomfire/mirap), as a
calculator on the processor and on GPUs; molecular dynamics on many processes with MPI,
path integrals of quantum nuclei and restart files; electronic stopping, ZBL, DFT-D3 and
`Overlay` for radiation damage and dispersion; total scattering, powder diffraction and
analyses of chemical order; the rates, elastic dipoles and activation volumes of
defects; colors of MDAPY's own for structures; and the GPU part for AMD GPUs and for
Windows. What 2.3 holds is in the notes of 2.3.0a1 to 2.3.0rc4 below. Code written for
2.2 keeps working, and the API of 2.3.0 holds in every later 2.x release. MDAPY now
requires matplotlib, spglib and seekpath as well, and runs of Langevin dynamics and baths
with a seed draw other numbers than in 2.2. Since 2.3.0rc4:

- MDAPY requires matplotlib 3.10.7, spglib 2.5 and seekpath 2.2 or newer, besides NumPy
  and polars, so that `pip install mdapy` gives every feature on the processor. The
  symmetry of the crystal is therefore always used by default: the DFT, phonons and
  elastic constants no longer fall back, without spglib, to every k-point or every
  displacement. The three load only when first used, so `import mdapy` takes no longer.
  The extras `full`, `plot` and `symmetry`, which installed them, are gone; a command
  that names them still installs MDAPY.
- A picture with a legend no longer fails with matplotlib 3.10 for some heights, such as
  460 pixels, where matplotlib drew the legend a pixel shorter than the picture.
- The response of a gradient-corrected functional (the phonons by perturbation theory and
  the [dielectric response](../dft/dielectric.md)) keeps the gradient correction at the
  points of the grid where the gradient of the density vanishes, the points of high
  symmetry of a crystal with its atoms on their sites. The functionals drop the correction
  there, which the potential does not feel but its change does. With PBE and no spin the
  two corrections, of exchange and of correlation, cancel there, and nothing changes;
  with PBEsol, the dynamical matrix of bcc iron at Γ was off by 5e-3 hartree/bohr² before
  the acoustic sum rule (now 2e-7 from the second difference of the energy), and the
  frequencies of silicon by 2e-4 THz.
- The dielectric tensors, Born charges and phonons of the DFT on large cells: the response
  negated its right-hand sides with a length of 32 bits, which wrapped above 2^30 complex
  numbers at a k-point (the plane waves times the occupied bands times the perturbations
  solved together) and left them unnegated or partly negated, so that the response was
  wrong without an error. The scaling of the DFT now takes lengths of 64 bits.

## 2.3.0rc4

The fourth release candidate of MDAPY 2.3: the DFT of noncollinear spins takes the gradient
correction of the multi-collinear approach and is smooth in the angles of the moments, the
vendor's eigensolver on AMD GPUs no longer gives NaN now and then, potentials on the GPU take
small boxes, and the nudged elastic band lets the boxes of the images change.

- The `MemoryError` of the DFT when the GPU runs out of memory also gives the memory of
  the device: what is free once the run has stopped, what the DFT of the process keeps,
  and what other processes and libraries take. It gave only what the bands take at most,
  which misled where several calculations shared one GPU and their bands were small.
- `mdapy.simulation.neb(cell=None, pressure=0.0, max_stress=1e-2)`: the boxes of the
  images change too, as in `minimize`, and the band finds the path of least enthalpy at a
  pressure, as of a phase transition, by the generalized solid-state band of Sheppard et
  al. (2012); the final state may be in a turned box. `NEBResult.max_stress` gives the
  largest stress of the band on a box. See
  [Changing boxes](../simulation/neb.md#changing-boxes).
- The DFT of noncollinear spins without spin-orbit coupling takes, with PBE and PBEsol, the
  gradient correction of exchange of the multi-collinear approach
  ([Pu et al. 2023](../reference/references.md#pu2023)) where the magnetization is below
  0.3 of the density, on the grid and in the one-center terms of PAW. It took everywhere the
  gradients of the spin densities along the magnetization, (n ± |**m**|)/2, as Quantum
  ESPRESSO does; it still takes them above 0.5 of the density, weighted smoothly between.
  Those gradients have a kink where **m** vanishes and turns, as in the interstitial of
  iron, so that moments turned slightly from parallel changed the energy in proportion to
  the angle, by an amount that changed with the grid (parallel moments of bcc iron lay
  4 meV per atom below the same two moments 0.1° apart), and fields of moments at angles
  converged slowly or not at all. The energy is now the collinear one for collinear
  moments of either sign and smooth in the angles: of second order in a small turn, its
  derivative the torque of the fields of the constraint, and the three moments of chromium
  at 120 degrees converge with PBE as with LDA. Labels of noncollinear moments made with
  PBE before should be computed again; collinear ones and those of LDA, and spin-orbit
  coupling, are unchanged.
- The DFT on AMD GPUs gives the right eigenvalues of the subspace with the library of the
  vendor, `kernels="vendor"`, which now zeroes its work before it calls hipSOLVER. That
  library reads part of the work before writing it, and the work held what earlier
  calculations had left. Now and then it gave NaN, mostly in single precision after
  calculations in double precision, and sometimes wrong eigenvalues. MDAPY's own kernels,
  the default, were not affected.
- `mdapy.simulation.neb`: a shift of a whole image, which changes no energy, no longer
  counts in the band, as by Melander et al. (2015): images given shifted, a final state
  shifted as a whole, or forces that do not sum to zero give the band of the states as
  they are. Unless atoms are held, `NEBResult.distances` leaves out the mean step of the
  atoms of each image. See [The band](../simulation/neb.md#the-band).
- Potentials on the GPU take boxes thinner than twice their cutoff and the skin of 1 Å
  along periodic directions, down to a hair thicker than the cutoff and the skin: their
  neighbor list holds a pair through each image of the box within the cutoff, as the list
  of the processor does. Small cells of crystals raised an error before, such as 3 × 3 × 3
  cubic cells of copper (10.8 Å) under the EAM of Zhou (cutoff 5.7 Å). Boxes thicker than
  twice the cutoff and the skin give the same numbers as before. `thermal_phonons` with a
  potential on the GPU takes by default the supercell of the processor, at least twice
  the cutoff thick.
- The Uhlenbeck-Ford model computes 1 - exp(-r²/σ²) by `expm1`, so its energy and forces
  stay finite as two atoms meet. In single and mixed precision on the GPU they were
  infinite below about 2e-4 Å: the free energy of a liquid, whose ideal gas lets atoms pass
  through each other, could stop now and then with "the energy or the forces are not
  finite".

## 2.3.0rc3

The third release candidate of MDAPY 2.3: the plane-wave DFT is no longer experimental, the
pictures and the analyses take colors of MDAPY's own, MEAM on the processor and NEP on the GPU
run faster, and `attach` writes the whole result of a DFT, the moments and the forces on them
among it, into the system.

- The DFT warns when spglib is not installed and the mesh has more than one k-point: it
  then computes every k-point of the mesh without the symmetry of the crystal, which can
  take many times longer (6 to 11 times as many k-points for L1₀ FePt with spin-orbit
  coupling). `symmetry=False` computes without it and without the warning.
- The plane-wave DFT, with its phonons by perturbation theory
  (`ElectronicStructure.phonons`) and the error of its mesh (`mesh_error`), is no longer
  experimental: see [How it was checked](../dft/verification.md).
- MDAPY has colors of its own for structures, planar faults, dislocation lines, atom types,
  labels and the faces of Voronoi cells, in place of OVITO's: fcc light blue, hcp red, bcc
  amber, and [the others](../analysis/visualization/colors.md#the-colors-of-structures).
  A structure has one color in every analysis that finds it, and any two of the nine
  structures are told apart with red-green color blindness too. The numbers and names of
  the types are those of OVITO as before. Surfaces are drawn in a lighter blue and arrows
  in orange by default, and grains beyond the twelfth take colors of their own.
- Pictures are drawn in the style `bright` by default: the matte spheres of `matte` in more
  light, so that the faces of a crystal show the colors of its atoms nearly as given.
  `style="matte"` draws as before, after OVITO's Tachyon renderer.
- MEAM on the processor computes each atom from its own neighbors alone, the screening
  among them, where it went through all the pairs several times: about twice as fast on
  one thread and four times on ten, with the same energies, forces and virials to
  rounding. Run on many processes it keeps ghosts within its cutoff, no longer within
  twice it, and sends the forces on them back, as Tersoff does.
- NEP on the GPU works out several angular functions together, with the numbers of the
  spherical harmonics known to the compiler: a step takes 5 to 35 % less time in mixed and
  in double precision, with the same results to rounding.
- The orbitals of the atoms that start the bands of noncollinear spins, up and down along
  each moment, have a random part, the same in the spinor up and in the spinor down (with
  spin-orbit coupling they had one already). Without it the bands solved loosely from them
  lacked some kinds of band, which only many iterations found: three chromium atoms at 120
  degrees lost a band below the Fermi level with their first bands solved to 1e-4 hartree,
  as a computation started from a file solves them. Fields started from the free atoms
  were not affected: their first bands are solved to 1e-6 hartree, as before.
- Molecular dynamics on many processes copies the rows of the ghosts with fewer passes over
  memory: a step of Lennard-Jones on four processes takes about 5 % less time, with the
  same numbers to the last bit.
- `thermal_phonons` with a potential on the GPU takes by default a supercell thicker than
  twice the cutoff and the skin of 1 Å, which the dynamics on the GPU needs: the supercell
  twice the cutoff thick that it took could be too thin, and the run then failed (a MIRAP
  model of aluminium with a cutoff of 6 Å in its primitive cell: 3 × 3 × 3 cubic cells,
  12.2 Å, where 4 × 4 × 4 are needed).
- `Box.wrap` looks for positions too far from the box for their image flags on all threads,
  as it wraps them, where it went over them on one thread before: `build_polycrystal`, which
  wraps every atom it places, builds 2 million atoms of copper as fast as in 2.0 again, about
  five times as fast as in 2.1 and 2.2 on ten cores. A coordinate that is infinite along a
  periodic direction now keeps an image flag of 0, as a coordinate that is not a number does.
- The neighbor search takes about a quarter less time for long cutoffs, and so does the
  list of molecular dynamics on many processes, whose pairs stay the same and in the same
  order.
- The tests compare with OVITO 3.18.0. Its direct structure factor now averages over
  every pair of wave vectors of the box, as MDAPY's does: the two agree.
- `attach` writes the whole result of a DFT into the system, as the results of the analyses
  go into it: what each atom has into columns, what the cell has into `info`. New are the
  moments of the atoms, `magmoms` (Bohr magnetons), with `constrain_moments` the force on
  each, −∂E/∂**m**, `mforces` (eV per Bohr magneton), the volumes of Bader's basins,
  `bader_volume`, and in `info` the Fermi level and, where computed, the dipole and the
  energies of the constraint, of U and of the exact exchange. With
  `constrain_moments="penalty"` the energy it writes is that without the constraint's, the
  one the moments and the forces on them belong to. See
  [The results in the system](../dft/dft.md#the-results-in-the-system) and
  [Labels of the moments](../dft/constraints.md#labels-of-the-moments).
- `System.with_columns` takes the results of `ElectronicStructure.bader`, `populations` and
  `dielectric`.
- Extended XYZ files read and write `magmoms` and `mforces`, numbers or vectors, and
  `born_charges`.
- The record of a computation with `constrain_moments` (`info["dft"]`) holds the radii of
  the spheres of the constraint, `constraint_radii`. Its `moment_radius` was that of the
  free moments where none was given, so that a computation made again from the record held
  the moments in other spheres.

## 2.3.0rc2

The second release candidate of MDAPY 2.3: spin-orbit coupling of the DFT with ultrasoft and
PAW pseudopotentials, checked against Quantum ESPRESSO, and a fix of molecular dynamics
started from many threads at once.

- `DFT(spin_orbit=True)` takes fully relativistic ultrasoft and PAW pseudopotentials, such
  as pslibrary's `rel-pbe` datasets, beside norm-conserving ones: their augmentation acts
  through the states of j, and the small components of PAW's all-electron partial waves
  add to its one-center charge and turn its magnetization, as in Quantum ESPRESSO. Against
  `pw.x` 7.6 with `lspinorb`, pslibrary's datasets made by its `ld1.x`: platinum off its
  sites in a sheared cell, ultrasoft and PAW, the energy to 2e-8 hartree, the forces to
  5e-8 hartree/bohr, the levels to 2e-7 and the stress to 3e-9 on the diagonal (pw.x's
  shear stress there departs from the slope of its own energy by 3e-7 hartree/bohr³, with
  or without spin-orbit coupling); tetragonal iron magnetized along z and along x with
  LDA, the energy to 4e-9 hartree, the size of the magnetization to 2e-6 and the energy of
  magnetic anisotropy to 5e-9 hartree; the forces and the stress against differences of
  the energy. With PAW the occupations of the projectors join the least squares of the
  mixing, as those of j = l ± 1/2 hardly differ in the density. With PBE, spin-orbit
  coupling and moments that start parallel, the gradient correction takes a smooth sign of
  the magnetization along their direction in place of Quantum ESPRESSO's, which jumps
  where spin-orbit coupling turns the magnetization across it: with that sign the field
  never settles, in `pw.x` too, and the moment changes with the grid (by 0.02 μB for PAW
  iron from 12 to 16 times the cutoff of the bands; by 1e-4 μB with the smooth sign). Iron
  with ultrasoft and PAW pseudopotentials now converges in about 20 steps; against `pw.x`
  the energy is within 5e-6 hartree, the energy of magnetic anisotropy within 3e-7 hartree
  (1 %) and the moment 0.01 to 0.04 μB smaller. Norm-conserving iron changes by 2e-5 μB,
  and nothing changes without spin-orbit coupling. The force theorem takes norm-conserving
  pseudopotentials still, as Quantum ESPRESSO's; with ultrasoft or PAW ones the energy of
  magnetic anisotropy comes from self-consistent fields along each direction. See
  [Noncollinear magnetism](../dft/noncollinear.md).
- Molecular dynamics finds the handedness of the box by the triple product, as `Box` does,
  so that runs started from many threads at once no longer meet a spurious floating-point
  warning of LAPACK's determinant on some machines.

## 2.3.0rc1

The first release candidate of MDAPY 2.3: MIRAP, the machine-learned potential of
[mirap](https://github.com/mushroomfire/mirap), as a calculator on the processor and on
GPUs, in molecular dynamics on one process or on many, and the documentation's
machine-learned potential; the documentation as a book, in parts; wheels of the GPU part
for AMD GPUs; and the relaxation of the moments of the DFT, no longer experimental.

- `mdapy.calculators.MIRAP(path, device="cpu", precision=None)`: the models of
  [mirap](https://github.com/mushroomfire/mirap), the Moment-Invariant Radial–Angular
  Potential, from its model files, plain or compressed (`.xz`, `.gz`, `.bz2`), such as
  its universal models of 89 elements: every property on the processor and on NVIDIA's
  GPUs, in mixed or double precision, in molecular dynamics on one process or on many,
  with a GPU each or on the processor. A system takes the model of its own elements,
  with the composition experts mixed for its composition, built again only when they
  change; the processes of a run take the composition of all the atoms. Against mirap's own evaluator in
  double precision, to rounding; the virials of the atoms give the heat flux with at
  most one message layer. `MIRAP.descriptors(system)` gives the input of its fitting net
  for each atom, as mirap's own, for the analyses of descriptors. See [MIRAP](../simulation/potentials/mirap.md).
- The documentation takes MIRAP as its machine-learned potential: the home page, the
  README and the pages of MLIP, molecular dynamics, the errors and the uncertainty of a
  model, and the examples of CrCoNi, elastic anisotropy, screening alloys, generated
  training sets for aluminium, whose teacher and students are MIRAP models, and a
  potential from MDAPY's DFT, both of which train with mirap. NEP stays supported as before.
- `DFT(relax_moments=True)` is no longer experimental. Its page says when to take it:
  collinear cells whose moments compete, whose field does not converge, with
  `preconditioner="ldos"`, from several first moments, the lowest energy kept; the
  verification of the DFT shows it on CrCoNi expanded, where it gave a result from each of
  38 starts. See
  [Relaxing the moments](../dft/constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge).
- The parameters of the DFT say that a Kerker wave vector of 3.0 Å⁻¹ converges large cells
  of magnetic metals in fewer steps, and molecules and slabs in more.
- `pip install "mdapy[rocm6]"` installs the GPU part for AMD GPUs, `mdapy-rocm6`, from
  wheels for the Instinct MI200 and MI300 series (gfx90a, gfx942) on Linux x86-64, which
  take the HIP runtime of the ROCm 6 on the machine; other GPUs still build it from source.
- The documentation is a book: its parts are tabs (Structures, Simulation, DFT, Properties,
  Analysis, MLIP), each opening with what it holds and how to choose within it; the DFT is
  split by task; eight lessons; every old page redirects to its new place.

## 2.3.0a5

The fifth preview of MDAPY 2.3: two analyses of chemical order in crystals, the order on
the two sublattices of a bcc crystal and the diffuse scattering in a cube of reciprocal
space; a DFT that converges large metallic cells in fewer iterations, gives the memory of
its solvers back before the forces and the stress, and starts from neutral atoms; and
faster fast Fourier transforms of double precision on AMD GPUs.

- `mdapy.analysis.SublatticeOrder(plus, minus, a)`: the long-range chemical order of a bcc
  crystal on its two sublattices, the order of the B2 structure, from the site of each atom:
  the order parameter, the excess of each element on the corners of the cubic cells, the
  sublattice and spin of each atom, and with a radius the local order of each atom and the
  antiphase domain it is in, in a `SublatticeOrderResult`; `mdapy.analysis.LATTICES` names
  the lattices it takes, bcc for now. Against sums over the sites in NumPy. See [Sublattice order](../analysis/sublattice-order.md).
- `mdapy.analysis.DiffuseScattering(a, radiation=None)`: the intensity that a crystal
  scatters in a cube of reciprocal space around a point, I(q) = |Σⱼ (wⱼ − ⟨w⟩)
  exp(−iq·rⱼ)|² / N on the wave vectors of the periodic box, in reciprocal lattice units
  of its cubic cells: the diffuse scattering of chemical short-range order, antiphase
  domains and displacements, weighted by X-ray form factors, neutron scattering lengths
  or weights given for the elements, with or without the mean weight and in Laue units
  if asked, averaged over the 48 symmetries of the cube with `symmetrize="cubic"`. Atoms
  on the grid of half cells are summed by a fast Fourier transform of that grid, exact;
  others by a native non-uniform fast Fourier transform with the kernel of finufft,
  within a tolerance and the same for any number of threads. Its
  `DiffuseScatteringResult` has `at`, `section`, and `radial` and `directional`
  profiles on shells around the center. 9.8 million atoms around H = (1 0 0) with cubic
  symmetry take 1.4 s on their sites and 3.4 s displaced, on 10 threads. See [Diffuse scattering](../analysis/diffuse-scattering.md).
- DFT: the Davidson solver projects the new vectors on its basis once instead of twice when
  the first projection leaves each of them at least half its squared norm, as what is left
  along the basis is then of the rounding (Kahan's "twice is enough"); the two passes of
  Cholesky QR that orthonormalize the new vectors among themselves stay. Of bcc tungsten of
  250 atoms at Γ (2100 bands), the first projections left 0.40 to 0.89 of the squared norms
  and the second found less than 5e-14 along the basis. On an A100 its self-consistent field
  takes the same 11 steps to the same energy in 172.3 s instead of 179.6 s.
- DFT: in every step of the self-consistent field the Davidson solver may leave open the
  highest empty bands, those above the last band that held electrons in the step before
  and four more (a twentieth of the bands at most); before, only in the first step of a
  cold start. With nothing above them in the basis, they converged slowly and took most
  of the iterations of large metallic cells: of bcc tungsten of 250 atoms at Γ (2100
  bands) the top 30 to 70 bands, 2.8 eV above the Fermi level, held 40 to 60 iterations of
  some steps at 1 to 2.5 times their tolerance. On an A100 its 233 iterations are now 98,
  and the steps take 216.5 s instead of 229.9 s (17 steps instead of 15). They hold no
  electrons, and the ground state is that of fewer bands, every one converged.
- DFT: the Davidson solver gives the memory of its bases back to the GPU once the steps
  have converged, before the forces and the stress. Bcc tungsten of 250 atoms at Γ (2100
  bands), whose bases took 39 GB, ran out of the 80 GB of an A100 in the stress after
  converging; the forces and the stress now take no more memory than the steps. With
  precision "mixed" the solver in double precision, which makes the first bands from the
  pseudo-orbitals, gives its memory back before the steps in single precision: the same
  cell ran out of memory in its first step, as both solvers held their bases (29 GB more).
- DFT on AMD GPUs: the fast Fourier transforms of double precision keep the values each
  thread loads ahead in registers. The compiler of ROCm copies a complex number of double
  precision by a copy of memory, which it does not keep in registers, so that these values
  stayed in scratch memory and each load waited for the one before. On one GCD of an
  MI250X the complex transforms of 64³ to 160³ take 0.82 to 0.92 of the time they took
  (of 100³ 0.90 of hipFFT's instead of 1.04), and those between reals and complex numbers
  0.81 to 1.01. Single precision and the code for NVIDIA GPUs are unchanged;
  `tests/cpp/hip_barriers.sh` also checks that no kernel of the transforms keeps values
  in scratch memory.
- DFT: the first density is that of the free atoms made neutral. Some pseudopotentials
  hold the density of an ion as their free atom (GBRV's ultrasoft Ni that of 3d8 4s0, 16
  of its 18 electrons; Cr 13 of 14, Co 16 of 17), which scaled up to the valence, as
  Quantum ESPRESSO starts, puts the missing electrons into the shells it holds. The first
  Fermi level then lay 15 eV above the converged one and the next ones up to 100 eV
  below, most of all in slabs, where the preconditioner of the local density of states
  could diverge. The missing electrons now go into the most diffuse s pseudo-orbital of
  the file. A Ni(111) slab of three layers with that preconditioner converges in 23 steps
  instead of 39, the Hartree energy of its first change of the density 59 eV instead of
  6.5 × 10³ eV; one of twelve atoms with spin in 20 instead of 29. Files whose free atom
  holds its valence start as before; Hirshfeld's charges still share the density by the
  free atoms of the files.

## 2.3.0a4

The fourth preview of MDAPY 2.3: a fix of the fast Fourier transforms of the DFT on AMD
GPUs, which went wrong at random, a faster DFT on AMD GPUs, and the work of augmentation
and PAW shared by the processes of pools and band groups. Results on NVIDIA GPUs change
only by rounding.

- DFT on AMD GPUs: the fast Fourier transforms went wrong at random. Before the barrier at
  the head of the passes of some of their kernels the compiler of ROCm 6.3 left out the
  wait for the shared memory of each thread (gfx90a and gfx942), so that a wavefront could
  read a place before another had written it. Every barrier of MDAPY's kernels now waits
  first. On an MI250X the inverse transform of two boxes of 160³ went wrong about once in
  four, and the processes of a band group then held different potentials: 128 iron atoms
  of PAW at Gamma, in two pools of band groups of two on 4 GCDs, take 25 steps and 49.5 s
  instead of 36 steps and 279 s in which the Davidson solver ran to its limit 7 times, and
  two runs of two pools now take the same steps. The transforms of grids up to 75 points
  went right in 50 repeats before as well. The code for NVIDIA GPUs is unchanged;
  `tests/cpp/hip_barriers.sh` checks the compiled kernels.
- DFT on AMD GPUs: MDAPY's kernels tell the compiler of ROCm the threads of their blocks,
  for which it otherwise kept registers as for 1024, so that the products of matrices
  spilled to memory; and on the MI210 and MI250X (gfx90a) the products of double precision
  run on the matrix cores. On one GCD of an MI250X the single points of 64 and 216 silicon
  atoms, 54 tungsten and 54 iron atoms take 14.6, 16.6, 83.4 and 383 s instead of 29.7,
  164, 225 and 856 s, also less than with hipBLAS, hipFFT and hipSOLVER
  (`kernels="vendor"`: 27.4, 37.4 and 152 s for the first three), in the same steps to
  the same energies within 1e-8 eV. The code for NVIDIA GPUs is unchanged.
- The subspace eigensolver of the DFT on AMD GPUs: matrices from 385 rows are reduced in
  panels, and the factor of a block of reflectors is kept in shared memory instead of the
  scratch memory. On one GCD of an MI250X the eigenpairs of a real matrix of 1024 rows take
  18.6 ms instead of 39.4, of a complex one of 2048 rows 110 ms instead of 132; 216
  silicon atoms at Gamma in a band group of 8 GCDs take 4.09 s instead of 4.97. The code
  for NVIDIA GPUs is unchanged.
- The page of the DFT names the `MemoryError` raised when the GPU runs out of memory.
- The DFT keeps the strengths D and the overlaps q of the projectors as the block of each
  atom alone instead of a dense matrix of all the projectors, multiplies them block by
  block, and sums the occupations of the projectors atom by atom. 512 silicon atoms (9216
  projectors) start 1.1 s sooner and hold 2 GB less on the GPU (twice that with ultrasoft
  or PAW pseudopotentials); in a band group of 8 GCDs of an MI250X their single point takes
  14.2 s instead of 15.6, to the same energy and forces.
- In a band group of more than two GPUs of one node, the sums of 1 MiB and more that pass
  device to device go in two passes: each GPU adds its share of the elements and passes
  that sum to the others, instead of every GPU adding everything; and what the first GPU
  shares the others copy at once. In a band group of 8 GCDs of an MI250X the single points
  of 512 and 216 silicon atoms take 12.45 and 3.48 s instead of 14.08 and 3.84, to the same
  energies.
- In pools of processes over the k-points, with ultrasoft or PAW pseudopotentials, each
  pool now computes a part of the augmentation charges and of their strengths, forces and
  strain (a part of the plane waves of the density) and of the one-center terms of PAW (a
  part of the atoms), which every pool computed whole; the density is then summed over the
  pools after its augmentation. In 8 pools on 8 GCDs of an MI250X, 54 iron atoms of PAW
  spend 2.0 s on the potentials instead of 6.3 and 0.7 s on the forces and stress instead
  of 1.5, and their single point takes 57.9 s instead of 61.3, to the same energy within
  2e-8 eV.
- The same in band groups: with ultrasoft or PAW pseudopotentials, each process of a band
  group now computes a part of the augmentation charges, of their strengths, forces and
  strain and of the one-center terms, which every process of the group computed whole; the
  density is summed over the group after its augmentation. 54 iron atoms of PAW at Gamma,
  in two pools of band groups of two on 4 GCDs of an MI250X, spend 1.13 s on the potentials
  instead of 1.99 and 2.09 s on the density instead of 2.41, and their single point takes
  10.4 s instead of 11.7, to the same energy within 1e-9 eV; on 8 GCDs the potentials take
  0.93 s instead of 2.0.
- DFT on AMD GPUs: on the matrix cores of the MI210 and MI250X, the products of matrices
  neither of which is transposed (the rotations of the bands) keep their chunks in one
  buffer of shared memory instead of two, so that a compute unit holds two blocks at once.
  On one GCD of an MI250X they take 0.77 to 0.97 of the time, and the bands of the single
  points of 64 and 216 silicon atoms, 54 tungsten and 54 iron atoms 10.5, 11.1, 71.8 and
  279 s instead of 10.7, 11.2, 73.1 and 287 s, to the same energies within 1e-10 eV. The
  code for NVIDIA GPUs is unchanged.

## 2.3.0a3

The third preview of MDAPY 2.3: a fix of the DFT where the highest band holds electrons,
the GPU part for Windows and a new name of the extra that installs NVIDIA's libraries.
Results of runs whose highest band is empty do not change.

- The extra `dft` is now `cuda12-vendor`, and installs the GPU part `mdapy-cuda12` with
  NVIDIA's cuBLAS, cuFFT and cuSOLVER: `pip install "mdapy[cuda12-vendor]"` for
  `DFT(kernels="vendor")`, in place of `pip install "mdapy[cuda12,dft]"`.
- `mdapy-cuda12` for Windows on x86-64, with the DFT: `pip install "mdapy[cuda12]"` on
  Windows as on Linux, for NVIDIA GPUs from the V100 on.
- DFT: a self-consistent field that converges with electrons in its highest band solves its
  last potential once more with more bands, and goes on where they lower the occupied
  ones. With a window of bands that cuts a manifold of f states, the Davidson iteration
  could lose a member of a degenerate multiplet at some k-points and end in a higher state
  that depended on the random start: EuO3 and GdO3 of the verification set of the ACWF at
  their default 22 bands ended up to 0.3 meV per atom above Quantum ESPRESSO's pw.x on the
  same input; now in its state from every start. A run whose highest band is empty, as
  with the default bands of most cells, is unchanged. `DFT.last["top_occupation"]` holds
  the largest occupation of the highest band: above about 1e-3 the bands are too few.

## 2.3.0a2

The second preview of MDAPY 2.3, a fix of the speed of 2.3.0a1; its results agree with
those of 2.3.0a1 within the tolerances of the self-consistent field.

- DFT: the random part of the first bands from the pseudo-orbitals of the atoms is taken
  on the GPU. 2.3.0a1 copied the bands to the host for it, the GPU idle: 1.7 s of the
  first step of 64 silicon atoms with k-points on an H100, its bands 6.2 s instead of
  3.5 s; now 3.8 s. The random numbers are those of 2.3.0a1 but for their rounding: on
  an H100 the steps and energies are the same; on a GH200 a pair of iron atoms takes
  138 steps instead of 133, its strain derivative within 2e-6 of 9.5 hartree.

## 2.3.0a1

The first preview of MDAPY 2.3: its own plane-wave density functional theory on
NVIDIA and AMD GPUs, `mdapy.calculators.DFT`, with norm-conserving, ultrasoft and PAW
pseudopotentials, LDA, PBE, PBEsol, r2SCAN and HSE06, DFT+U, collinear and noncollinear
spin with spin-orbit coupling and constrained moments, the electronic structure of a field
(bands, densities of states, charges, dielectric response, phonons, magnetic anisotropy),
and its k-points and bands shared by several GPUs; molecular dynamics on many processes
with MPI, path integrals of quantum nuclei and restart files; electronic stopping, ZBL,
DFT-D3 and `Overlay` for radiation damage and dispersion; total scattering and powder
diffraction; and the rates, elastic dipoles and activation volumes of defects. Nothing of
2.2 is taken away. One result changes: runs of Langevin dynamics and baths with a seed
draw other numbers than in 2.2. As a preview, details may still change before 2.3.0.

### Density functional theory

- `mdapy.calculators.DFT(encut)`: MDAPY's own plane-wave density functional theory on an
  NVIDIA GPU, in the GPU part `mdapy-cuda12`, or on an AMD GPU in `mdapy-rocm6`, built from
  source with HIP of ROCm 6. It gives energies, forces and virials
  of periodic cells with norm-conserving, ultrasoft and PAW pseudopotentials (UPF 2, and UPF
  1 such as GBRV's: every file of SSSP 1.3), LDA, PBE and PBEsol,
  collinear spin and smearings, DFT+U of Dudarev on norm-conserving
  pseudopotentials (`hubbard`), the symmetry of crystals (by spglib), real bands at
  Gamma, the k-points and spins of one configuration shared by several GPUs
  (`comm`), the k-points of a small cell solved side by side on one GPU and calculations
  in several threads of one process at once, and mixed precision (`precision="mixed"`,
  single precision in the first steps) for GPUs of little double precision, for
  labelling training sets; the preconditioner of the local density of states
  (`preconditioner="ldos"`) for slabs, surfaces and magnetic alloys. The FFT grids
  are those of Quantum ESPRESSO (factors 2, 3 and 5, multiples of the denominators of
  the fractional translations). The energies, forces,
  stresses, eigenvalues and magnetizations agree with Quantum ESPRESSO run on the
  same input; the functional of the pseudopotentials is taken as Quantum ESPRESSO takes
  it. Under development.
- The extra `dft`, `pip install "mdapy[cuda12,dft]"`: NVIDIA's cuBLAS, cuFFT and cuSOLVER
  from NVIDIA's packages, which the DFT in `mdapy-cuda12` loads from where pip puts them;
  the package holds none of them, and its potentials and molecular dynamics need none.
  With ROCm the DFT of `mdapy-rocm6` takes the libraries of the machine.
  `-Ccmake.define.MDAPY_DFT=OFF` builds either package without the DFT.
- `mdapy.properties.electronic.electronic_structure(system, dft)`: the self-consistent
  field of a crystal by `DFT` once, then the energies of the electrons at any wave
  vectors in its potential (`energies`), band structures along the paths of the phonons
  (`band_structure`) and densities of states by the linear tetrahedron method or with
  Gaussians (`dos`), relative to the Fermi level and with spin; `plot.electronic_bands`
  and `plot.electronic_dos` draw them. The bands agree with those of Quantum ESPRESSO's
  `calculation = "bands"`, the densities with its `dos.x`. See
  [Electronic structure](../dft/electronic-structure.md).
- `DFT` takes norm-conserving and ultrasoft or PAW pseudopotentials together in one cell,
  in any order of the atoms: silicon of PseudoDojo with carbon of pslibrary agrees with
  `pw.x` in the energy, the forces and the stress either way.
- `DFT` without spin: where the density is negative, as the tails of the partial core
  charges leave it in a vacuum, the potential of the gradient corrections is the
  derivative of their energy, which Quantum ESPRESSO's is not; the stress of a molecule
  in a vacuum agrees with differences of the energy three times better (3e-6 hartree
  for water in 2900 bohr³), the energies unchanged to 1e-9 hartree.
- `DFT(dipole_correction=...)`: the dipole correction of a slab, or a molecule, along a cell
  vector across its vacuum: a sawtooth potential cancels the field of the dipoles of
  the periodic images, its jump in the middle of the vacuum, as Quantum ESPRESSO's
  `dipfield`, with its energy, its forces on the ions and its stress (pw.x gives no stress
  with it); `last["dipole"]`. `ElectronicStructure.work_function()`: the work functions
  of the two surfaces of a slab, and `VolumetricField.planar_average()`: the profile
  of a field across it. Energies, forces, dipoles and potentials equal those of pw.x
  and pp.x with `tefield` and `dipfield`. See
  [slabs and the dipole correction](../dft/slabs.md#slabs-and-the-dipole-correction).
- `DFT(basis_correction=...)`: the Pulay stress of the incomplete basis in the virial,
  −2/3 of dE/dln(`encut`) on its diagonal, so that the stress is the derivative of
  energies at a fixed cutoff, as labels of several volumes are: estimated at each
  computation from two more fields at lower cutoffs (`True`), or given in eV per atom
  from an earlier `last["basis_derivative"]`. See
  [the Pulay stress](../dft/convergence.md#the-pulay-stress).
- `DFT(restart="second_order")`: the density of each step of molecular dynamics is
  extrapolated from the last three steps (Arias, Payne and Joannopoulos), not only
  moved with the free atoms, which takes fewer iterations; `restart=True` is as before.
- `DFT(log=...)`: every step of the self-consistent field of each computation, its free
  energy, change, residual, magnetization, Fermi level and iterations of the eigensolver,
  as rows that `numpy.loadtxt` reads, with the parameters of each computation as one line
  of JSON; nothing more is copied from the GPU, and nothing is reported without a log. A
  run's log and that of its calculator cannot share a file. See
  [the log](../dft/logs.md#the-log-and-the-parameters-of-each-computation).
- `DFT.save(path)` and `DFT(start=path)`: the ground state of a computation in a file of
  NumPy's `.npz`, its structure, energy, forces, density, occupations of PAW or DFT+U,
  k-points and bands with the parameters of the computation, and a computation started
  from its density, which checks that the structure, the pseudopotentials and the grid
  are those of the file. See
  [the ground state in a file](../dft/logs.md#the-ground-state-in-a-file).
- `DFT.last["parameters"]`: every parameter a computation took, its defaults and
  `"auto"` resolved, the pseudopotentials by SHA-256, and the settings of the
  self-consistent field that `DFT` does not take; `DFT(**parameters["arguments"])` gives
  the computation again. `CalculatorResult.info` holds it under `dft`, and `attach` adds
  `info` to the frame's, so that each label keeps how it was computed.
- The DFT gives back the memory of the GPU at the end of each run: its memory pool kept
  what the arrays freed, for the next ones, until the process ended, so that a process
  that once ran a large configuration, or many side by side, went on holding their
  memory (105 GiB of a GH200 during an Al108 that needs 11.4 GiB, after sixteen Fe16 at
  once). A run now keeps no more than its steps used. `DFT.last["gpu_memory"]` holds
  the memory in use by the DFT, reserved by its pool and in use on the GPU, in MiB; see
  [Memory of the GPU](../dft/gpus.md#memory-of-the-gpu).
- The DFT raises the error of a configuration whose bands fail on the host threads of
  its k-points, as on one thread; after the first bands of the atoms it waited for ever.
- DFT+U takes ultrasoft and PAW pseudopotentials, on the projectors S φ of Quantum
  ESPRESSO's atomic ones, the forces and the stress with the change of S φ through the
  projectors of the atoms around; the electronic structure of a field with U (bands,
  densities of states) takes the potential of U from its occupations. The pseudo-orbitals
  of a pseudopotential are normalized as `pw.x` does on reading it, where their norm in
  the file is off one by more than 1e-6 (for DFT+U, the projections and the first bands).
- `DFT(functional="r2scan")`: the meta-GGA r2SCAN, on the kinetic energy density of the
  bands, which is mixed with the density; libxc's functional to 1e-11 at any point, and
  against `pw.x` built with libxc, silicon and iron with spin in sheared cells, the energy
  to 2e-8 hartree, the forces to 2e-8 hartree/bohr, the stress to 0.002 kbar and the
  magnetization to 1e-9 Bohr magneton; with band groups too. Norm-conserving
  pseudopotentials, collinear spins and double precision for now.
- `DFT(functional="hse")`: the hybrid HSE06 at Γ, real bands, with spin or without: the
  exact exchange of the bands screened as erfc(0.106 r)/r, compressed as Lin's and built
  again at every step of the self-consistent field after one of PBE; the short-range PBE
  exchange that of Quantum ESPRESSO's `pbexsr`. Against `pw.x` for silicon of eight
  atoms, what HSE06 adds to the PBE energy to 1e-8 hartree, the levels to 1e-7 and the
  forces to 1e-6 hartree/bohr; for triplet O2 with spin, the energy to 1e-9; the stress
  against differences of the energy to 2e-7 hartree. On a mesh of k-points (the whole
  mesh, each k with every k' at k − k' + G): silicon on 2 × 2 × 2 against `pw.x` with q the
  same mesh, the energy to 1e-9, forces 5e-8, levels 5e-8; with spin, a crystal of triplet
  O2 on 2 × 1 × 1 gives the cell twice as long at Γ to 4e-13. `pw.x` 7.6 halves the stress of
  exact exchange and leaves the cap of the reduced gradient out of the short-range
  potential; MDAPY's are the derivatives of the energy.
- HSE06 with symmetry: the fields of PBE and HSE06 on the irreducible k-points, the
  exact exchange summing over the whole mesh with the bands of each other wave vector the
  images of those of its irreducible one (rotated and moved by the fractional translation
  of the operation on the grid, conjugated by time reversal). Against the whole mesh:
  silicon in the diamond structure on 3 × 3 × 3 (4 of 27 k-points) to 1e-13 hartree in the
  energy, 7e-11 in the exact exchange and 9e-10 in the strain derivative, its levels at
  every k-point to 1e-8; silicon with an atom moved along [111] (6 of 27), the forces to
  2e-10 hartree/bohr; triplet O2 (2 of 3), the energy to 2e-10 and the magnetization to
  1e-14.

### DFT: spin, noncollinear magnetism and spin-orbit coupling

- `DFT` with noncollinear spin: `magmoms` of vectors, (N, 3) or by element, make the bands
  spinors of one electron each and the magnetization a vector field; exchange and
  correlation along the local magnetization as Quantum ESPRESSO's (with PBE, |m| signed along
  first moments that all start parallel); `last["magnetization"]` a vector and
  `last["magnetic_moments"]` (N, 3). Moments tilted together give the collinear energy to
  1e-13 hartree, forces and stress; against `pw.x` with `noncolin`, tilted iron and a
  triangle of chromium at 120 degrees; forces and stress against differences of the energy.
  Norm-conserving pseudopotentials only, without symmetry, for now.
- `DFT` with `magmoms`: the magnetization stays that of the first moments for the first
  steps of a computation from the free atoms, while the total density alone is mixed,
  until the Hartree energy of its residual is below 0.27 eV per atom (12 steps at most;
  `last["held_steps"]`, and the log marks them). The bands of the first steps do not
  carry the moments they are given, and a magnetization mixed from them ended in states
  of smaller moments or none, 50 to 320 meV per atom too high: six of seven small cells of
  Co2CrNi, Ni3Fe and FeNi at most volumes, CrCoNi2, and nickel expanded by 4 to 6 %. Held,
  all of them reach the lowest state, in as many steps as before where they did. A
  computation whose moments are gone at
  its end warns and sets `last["moments_lost"]`; the log has a column `absolute`, the
  absolute magnetization of each step; with spin a result keeps `magnetization` and
  `absolute_magnetization` in its `info`, with each label. See
  [The first moments and the magnetic state](../dft/magnetism.md#the-first-moments-and-the-magnetic-state).
- `DFT.last["magnetic_moments"]`: with spin, the magnetic moment of each atom in Bohr
  magnetons, the magnetization density integrated within a sphere around it, of radius
  `moment_radius` (by default half the shortest distance between two atoms, periodic
  images included).
- `DFT(constrain_moments=...)`: the moment of each atom held at its value in `magmoms`, in
  spheres whose weights fall smoothly to their outer radius, Quantum ESPRESSO's rule for
  the radii; `"exact"` (and `True`) to 1e-4 Bohr magneton by multipliers found run by run,
  `"penalty"` by λ (M − m)² alone as `pw.x`'s `constrained_magnetization = "atomic"`, whose
  moments, energy and magnetization it matches; the forces and the virial with the terms
  of the moving spheres, which `pw.x` leaves out, agreeing with differences of the energy;
  `last` holds the moments, the radii, the energy of the constraint and the field on each
  moment, minus the derivative of the energy by its value.
- `DFT(relax_moments=True)` (experimental): a field of collinear spin that does not
  converge relaxes its moments by proximal steps, fields that hold each atom's moment near
  that of the field before by a penalty whose strength adapts, until minus the derivative
  of the energy by the moments vanishes, then runs free from there; should the free field
  wander where the held fields reached 0.002 eV per Bohr magneton, the last held field is
  the result, with a warning (`last["moment_relaxation"]`).
- `DFT(spin_orbit=True)`: spin-orbit coupling on spinors with fully relativistic
  norm-conserving pseudopotentials (PseudoDojo FR), without magnetism (the magnetization
  held at zero, levels in Kramers pairs) or with moments, whose direction then changes the
  energy. Against `pw.x` with `lspinorb`: gold off its sites in a sheared cell, the energy
  to 2e-8 hartree, the forces to 3e-7 hartree/bohr, the stress to 1e-8 and the levels to
  1e-7; tetragonal iron magnetized along z and along x, the energy of magnetic anisotropy
  to 3e-11 hartree. A folder of pseudopotentials also finds PseudoDojo's names,
  `Au-sp_r.upf`.
- `ElectronicStructure` of spinors, of `DFT(spin_orbit=True)` or noncollinear `magmoms`:
  the energies, band structures, densities of states, electrons at a temperature,
  projections, populations, unfolded bands, density, `magnetization(direction)` (of
  noncollinear spins its component along a direction), kinetic energy density, electron
  localization function (without magnetization), electrostatic potential, Bader's basins
  and work functions; `spinors` tells them apart, one set of bands, each holding one
  electron. Spinors project on each pseudo-orbital with spin up and with spin down, and on
  the states of l and j of fully relativistic pseudopotentials (channels such as
  `"5D5/2"`), as `projwfc.x` does; the populations and Bader's basins of magnetized
  spinors have vector moments. Magnetized spinors break time reversal: their densities of
  states solve k and −k both. Against `pw.x` with `lspinorb` and `projwfc.x`: gold in a
  sheared cell, its bands to 1.3e-6 eV and its Löwdin charges and spilling to the four
  digits `projwfc.x` prints; iron tilted from z, its charges and polarization likewise and
  its electronic structure that of the collinear field turned. The bands at a fixed
  density now solve at least as many bands as hold the electrons, also when fewer are
  asked for, which failed before.
- The first bands of spinors with spin-orbit coupling from the pseudo-orbitals of the
  atoms take a random part in each coefficient, 1 + 0.05 r e^(ia), as Quantum ESPRESSO's
  `'atomic+random'`: the orbitals up and down along the moments kept a symmetry of space
  and spin that the coupling conserves on an axis of the crystal, and a band of another
  kind was never found. Tetragonal iron magnetized along z lost one below the Fermi level
  at Z, (0, 0, 1/2), 3 meV of band energy in a field of a 6 × 6 × 6 mesh; its bands at Z
  now equal those from random functions to 1e-8 hartree.
- The first collinear bands from the pseudo-orbitals of the atoms take the same random
  part: the orbitals alone kept the symmetry of the crystal, and where there were as many
  of them as bands, a kind of band they lacked was never found. Nickel in the diamond
  structure with GBRV's ultrasoft file, 13 orbitals an atom for 22 bands, lost a band at
  L, (1/2, 1/2, 1/2), up to 0.1 meV an atom on the equation of state of the verification
  of the ACWF; its bands at L now equal those from random functions to 1e-8 hartree. Both
  spins take the same random part. In a symmetric cell run without symmetry the first
  density loses the symmetry too, and the field may regain it slowly: a pair of iron atoms
  with ultrasoft pseudopotentials, one off its site, takes 127 steps instead of 30 (21
  with symmetry, as before).
- `DFT(constrain_moments=...)` of noncollinear spins and spin-orbit coupling: the moments
  are vectors, each held at its vector in `magmoms` (numbers along z), the field on it a
  vector added to the magnetic potential; `last["magnetic_moments"]` and
  `last["constraint_fields"]` then (N, 3). Against `pw.x` with `noncolin` and
  `constrained_magnetization = "atomic"`: iron held at 1.5 Bohr magnetons along a tilted
  direction, the energy of the constraint to 1e-8 hartree, the energy without it to 2e-8
  and the magnetization to 1e-6; the forces and the strain derivative of two atoms held in
  two directions against differences of the energy to 2e-7; `"exact"` reaches vector
  targets, also of spin-orbit coupling, to 1e-4 Bohr magneton.
- Noncollinear spin and spin-orbit coupling with symmetry: the operations of the magnetic
  group, those of the crystal that take the moment of each atom, an axial vector, to that
  of the atom it moves to, or reverse it together with time, as Quantum ESPRESSO keeps
  them. The k-points reduce to the irreducible ones of those operations (and of time
  reversal for spin-orbit coupling without magnetization) and the magnetization is made
  symmetric as an axial vector; `symmetry` is on by default for them as for collinear
  spins. The operations are those of spglib's magnetic group (iron, cobalt, an
  antiferromagnet and a 3Q state). Against the whole mesh without symmetry: tetragonal
  iron with spin-orbit coupling magnetized along z, x and [110] (13 and 18 of 64
  k-points) and gold (8 of 64) to 1e-13 hartree in the energy, the magnetization and the
  strain derivative; a breathing triangle of chromium at 120° (6 of 18) to 2e-13 hartree
  and its forces to 6e-9 hartree/bohr, its moments held at 120° where the field without
  symmetry stops 5e-5° off; the densities of states and populations of the electronic
  structure to 4e-8.
- `DFT(hirshfeld=True)`, `DFT(bader=True)` and `DFT(start=...)` of noncollinear spins and
  spin-orbit coupling: the moments of magnetized spinors are vectors (N, 3), in `last` and
  as the columns `hirshfeld_moment` and `bader_moment`; a start keeps the four functions of
  their density, also of spin-orbit coupling without magnetization. Iron with moments
  tilted together has the charges of the collinear field to 1e-6 and its moments along the
  direction to 1e-5; noncollinear iron and gold with spin-orbit coupling started from
  their ground states reach their energies to 1e-10 eV in a third of the steps.
- `DFT(precision="mixed")` of noncollinear spins and spin-orbit coupling: their first
  steps in single precision too, the local potential of V and **B** on both components and
  the spin-orbit blocks of the projectors rounded as for collinear bands. The solver of
  single precision on spinors, with spin-orbit coupling and without, finds the eigenvalues
  of their matrix to 3e-7 hartree; gold and iron with spin-orbit coupling and noncollinear
  iron reach the energy of double precision to 2e-13 hartree, the forces to 3e-8
  hartree/bohr and the strain derivative to 6e-7.
- `DFT` with noncollinear spins takes ultrasoft and PAW pseudopotentials: the occupations
  of the projectors in four sets (the charge and the three components of the
  magnetization), each augmented, the strengths of each spinor block from V and **B** over
  the augmentation charges, and the one-center terms of PAW of n and **m** as Quantum
  ESPRESSO's (LDA of (n ± |**m**|)/2, the gradient correction of the spin densities
  expanded again in harmonics); the projections of the electronic structure take them too.
  Iron tilted 40° from z gives the collinear energy to 3e-13 hartree, forces to 2e-9
  hartree/bohr and strain derivative to 4e-7 hartree, ultrasoft and PAW, with PBE; the
  one-center terms of a magnetization along one axis are the collinear ones to 1e-14, and
  their strengths the derivatives of the energy. Against `pw.x` with `noncolin`, three
  atoms at 120° on a triangular lattice, breathing, with LDA: ultrasoft chromium to 1e-8
  hartree in the energy and 3e-8 hartree/bohr³ in the stress, PAW iron to 7e-9 hartree,
  2e-7 hartree/bohr in the forces and 6e-8 hartree in the one-center energy. Not yet with
  spin-orbit coupling.
- `ElectronicStructure.magnetic_anisotropy(directions)` (experimental): the energy of
  magnetic anisotropy by the force theorem, as Quantum ESPRESSO's `lforcet`: the
  magnetization of a collinear field turned along each direction at every point,
  spin-orbit coupling added, and the band free energy of one pass of spinors at that
  density, on the wave vectors that the magnetic group of each direction leaves. Without
  `spin_orbit`, `DFT` takes fully relativistic pseudopotentials through their
  scalar-relativistic average, as Quantum ESPRESSO does, where it refused them before.
  Against `pw.x` on tetragonal iron with LDA: the energy of the collinear field to 2e-8
  hartree and the differences of the band energies of four directions to 2e-11 hartree.

### DFT: electronic structure and properties

- `ElectronicStructure.density()`, `magnetization()` and `electrostatic_potential()`: the
  fields of the self-consistent field on its grid as a `VolumetricField`, in e/Å³, μB/Å³
  and eV, with its `integral()` and the `isosurface(level)` that `render` draws; equal to
  those of Quantum ESPRESSO's `pp.x` point by point. See
  [densities and potentials](../dft/electronic-structure.md#results).
- `ElectronicStructure.projected_dos(...)` and `populations()`: the density of states of
  each atom and pseudo-orbital, and the electrons and moments of each in the
  self-consistent field, the states projected on the pseudo-orbitals made orthonormal as
  Löwdin did (with the overlap of ultrasoft and PAW pseudopotentials), with the spilling;
  the Löwdin charges and polarizations equal those of Quantum ESPRESSO's `projwfc.x`.
  See [projections on the atoms](../dft/electronic-structure.md#results).
- `ElectronicStructure.bader()` and `DFT(bader=True)`: Bader's charge, volume and with
  spin moment of each atom, as a `BaderResult`, by the weight method of Yu and Trinkle on
  the grid of the density, any cell, the basins those of the valence density with the
  partial core charges of the pseudopotentials; maxima away from the atoms listed; in
  `last` and as the columns `bader_charge` and `bader_moment` of the labels. They equal
  critic2's weight method on the same field to 5e-9 e. See
  [Bader charges](../dft/electronic-structure.md#results).
- `DFT(hirshfeld=True)`: Hirshfeld's charge of each atom, and with spin its moment, the
  density shared among the atoms in proportion to the densities of their free atoms; in
  `last` (`hirshfeld_charges`, `hirshfeld_moments`) and as the columns `hirshfeld_charge`
  and `hirshfeld_moment` of a result and of the frames it is attached to, so that labels
  carry them for models of charges and moments. They add up to zero in a neutral cell and
  to the magnetization. See
  [charges and moments of the atoms](../dft/charges.md#charges-and-moments-of-the-atoms).
- `ElectronicStructure.unfold(primitive, path)`: the bands of a supercell, of an alloy
  or a crystal with a defect, unfolded onto a path through the Brillouin zone of a
  primitive cell, each state with its spectral weight, as an `UnfoldedBandStructure`
  with its `spectral` function; `plot.unfolded_bands` draws them. A perfect crystal
  unfolds onto the bands of its primitive cell. See
  [unfolded bands](../dft/electronic-structure.md#results).
- `ElectronicStructure.kinetic_energy_density()` and `elf()`: the kinetic energy density
  of the bands and the electron localization function on the grid, as `VolumetricField`s;
  against `pp.x` (`plot_num` 22 and 8) to 1e-7 of the largest kinetic energy density and
  3e-7 in the function, silicon and iron with spin. The bands at a fixed density of
  r2SCAN take the kinetic energy density of the field.
- `ElectronicStructure.thermal(temperatures)`: the free energy, energy, entropy and heat
  capacity of the electrons excited across the Fermi level, per atom, with their chemical
  potential, at the density of states of the self-consistent field by the linear
  tetrahedron method on a mesh of 0.05 1/Å; and `quasi_harmonic(..., electrons=True)`
  with `DFT`, which adds them at each volume (`electronic_free_energies`). Aluminium from
  750 to 3000 K agrees with self-consistent fields of Fermi–Dirac occupations to 0.3 %.
- `ElectronicStructure.mesh_error(fold=2)` (experimental): the error of the energy of a
  self-consistent field from its mesh of wave vectors, the band free energy at its
  potential on a mesh twice as dense less that on its own, by a reduced Hamiltonian of
  the bands of a coarse mesh on one set of plane waves, solved on the GPU; with the
  uncertainty of the model. Norm-conserving, ultrasoft and PAW pseudopotentials, with or
  without collinear spin, for now.
- `ElectronicStructure.dielectric(mesh)`: the high-frequency dielectric tensor and the
  Born effective charges of an insulator by density-functional perturbation theory, the
  response of the bands to a homogeneous electric field on a mesh through Γ, as
  `DielectricResponse`; against `ph.x` (`epsil`) on 3C-SiC off its sites to 1.3e-6, on a
  mesh without Γ, where `ph.x` drops the slope of the projectors of l = 1 at k + G = 0;
  with collinear spins, triplet CH2 to 5e-8 (LDA). Norm-conserving, for now.
- `Phonons.with_dielectric(epsilon, born_charges)`: the non-analytic correction of polar
  crystals, the LO-TO splitting near Γ, as phonopy's default (Gonze and Lee): the
  frequencies agree with phonopy 4.8.6 to 1e-9, a triclinic cell and a supercell that is
  not diagonal included; `frequencies(q, direction=...)` and band structures take the
  direction at Γ. `ElectronicStructure.dielectric` takes the same count along the three
  vectors by default (9 × 9 × 9 for silicon) and, with a `DFT` of several processes,
  shares its wave vectors among them as pools.
- `ElectronicStructure.phonons(supercell)` (experimental): harmonic phonons by
  density-functional perturbation theory, without a supercell. The response of the bands
  to displacements of the atoms with each wave vector that the supercell repeats gives
  the dynamical matrices there (the bare perturbation of the local potential, the
  projectors and the core charge, the bands at k + q, the Hartree and
  exchange-correlation response, mixed to self-consistency for all 3 N perturbations
  together; with a smearing the occupations respond, and at Γ the Fermi level); the wave
  vectors that the symmetry of the crystal and time reversal relate are solved once, and
  the Fourier sum of the matrices is the force constants of a `Phonons`, with band
  structures, densities of states and thermal properties as from displaced atoms, and
  `with_dielectric` for polar crystals. Against `ph.x` of Quantum ESPRESSO 7.6 on the
  same input, in hartree/bohr²: silicon off its sites to 2e-7 with LDA and 8e-7 with PBE
  at Γ and off the mesh, aluminium with each smearing to 3e-7, 3C-SiC to 7e-7; against a
  wave frozen in a supercell of silicon to 5e-8, where `ph.x` is at 1.3e-6; against
  atoms displaced by 0.005 Å in 2 × 2 × 2 cells of silicon the frequencies to 7e-4 THz.
  Within each wave vector the operations that keep it, and those that time reversal
  brings back, leave the wave vectors of the electrons and the atoms they do not relate
  (at Γ of silicon 8 wave vectors of 64 and one atom of two); the change of the density
  is made symmetric at every step, and the equations of several wave vectors of the
  electrons are solved in one launch where one does not fill the GPU. With and without
  these operations the dynamical matrices are the same inside the Brillouin zone, 2e-12
  to 2e-11 hartree/bohr²; on the zone boundary they part by what the plane waves kept
  leave of symmetry, 4e-8 for silicon and 2e-7 for aluminium, 6e-6 for SiC at 12
  hartree, and by 1e-9 once the cutoff is that of the element. On one Tesla V100 the
  phonons of 2 × 2 × 2 cells take 0.7 s for silicon, 1.0 s for aluminium and 0.9 s for
  SiC, where atoms displaced in the supercell take 0.6 s, 0.3 s and 1.2 s; those of
  silicon at 450 eV 3 s, 9 s, 19 s and 57 s for 2, 3, 4 and 6 cells a side, displaced
  atoms 1.2 s and 8.5 s for 2 and 3. Norm-conserving
  pseudopotentials, LDA and GGA, without spin, on one GPU, for now. See
  [Electronic structure](../dft/electronic-structure.md#results).

### DFT: several GPUs and speed

- `DFT(comm=...)` with more processes than pairs of spin and k-point: the processes of each
  pool form a band group that shares the plane waves of its bands, each holding its part
  of every band and of the projectors, so that a large cell at Γ runs on several GPUs and
  its memory is spread over them. The GPUs of a group on one machine pass their data to
  each other directly; otherwise through the processors. Groups of 2, 3 and 4 give the
  energy, forces, stress and eigenvalues of one process to 1e-10 hartree, with PAW and
  with spin. See [Many GPUs](../dft/gpus.md#many-gpus).
- DFT on several processes: HSE06 over pools of spin and k-point, each pool the exchange
  of its own pairs with the occupied bands of every pool; `ElectronicStructure` of a `DFT`
  with `comm` shares the wave vectors of its band structures, densities of states,
  projections, unfolded bands and electrons at a temperature among the processes. Against
  one process to 1e-9 (the projections to 1e-7, the tolerance of the bands).
- Band groups of HSE06 and of spinors: the processes of a band group share the exact
  exchange, each building that of its part of the bands from the occupied bands gathered
  whole, and the bands of noncollinear spins and spin-orbit coupling form band groups as
  collinear bands do, each process holding its rows of both components. Groups of 2, 3
  and 4 against one process: the energy to 1e-10 hartree (silicon of HSE06 at Γ and at a
  k-point, oxygen of HSE06 with spin, gold with spin-orbit coupling, tilted triplet
  CH2 of noncollinear spin).
- Band groups of `DFT` pass their data through NVIDIA's NCCL where it is installed
  (`pip install nvidia-nccl-cu12`, found at run time, each process on a GPU of its own),
  the transposes of the bands overlapping their Fourier transforms; the first random
  bands are drawn on the GPU, each process its own rows; the projectors' strengths are
  applied by blocks of each atom instead of one dense product; and the first step of the
  self-consistent field from free atoms leaves the highest twentieth of the empty bands
  open. Silicon of 512 atoms at Γ on four V100 joined through the processors: 109.6 s on
  one GPU, 38.2 s on four (2.3 times one GPU before), the same energy to the last digit.
- `DFT(kernels="mdapy")`: the fast Fourier transforms of the DFT are MDAPY's own kernels
  on the GPU, for the grids and the transforms the plane waves take, in place of those
  of cuFFT or hipFFT, and so are its dense linear algebra (the products of matrices and
  the triangular solves of the solver and the projectors), in place of cuBLAS or
  hipBLAS, and its Hermitian eigensolver and Cholesky factorization, in place of
  cuSOLVER or hipSOLVER;
  `kernels="vendor"` runs the GPU libraries of the vendor throughout. MDAPY's kernels
  are the default: a self-consistent field with them takes 0.64 to 0.88 times the time of
  one with the vendor's on a GH200 and 0.82 to 1.04 on a V100. The results agree to
  rounding, and `DFT.last["provenance"]` keeps the kernels that ran.
- The DFT no longer links the libraries of the vendor, NVIDIA's cuBLAS, cuFFT and
  cuSOLVER in `mdapy-cuda12`, hipBLAS, hipFFT and hipSOLVER of ROCm in `mdapy-rocm6`: it
  loads them at their first use, which only `kernels="vendor"` makes (and the FFT of a
  grid given whose sizes are not products of 2, 3, 5 and 7), from NVIDIA's packages or
  the system, and from the folders of ROCm. `pip install "mdapy[cuda12]"` is all the DFT
  needs; the extra `dft`, about 2.3 GB of NVIDIA's libraries, only serves
  `kernels="vendor"`, which raises `InvalidParameter` naming it when they are missing.
  With ROCm the DFT needs only the HIP runtime.
- `DFT(kernels="mdapy")` takes the FP64 tensor cores of the A100, H100, GH200 and B200 for
  its products of double precision, and copies their tiles whole on Hopper; on the GH200 its
  products of real numbers run as fast as cuBLAS's and those of complex numbers at about 0.9
  of their speed, against a fifth before. Its products on the other GPUs, and with HIP, go
  through two buffers without conflicts of banks: about 0.8 of cuBLAS on the V100, against a
  half before, and faster than cuBLAS in double precision on cards of little double precision.
  The results are those of the vendor's to rounding.
- The eigensolver of `DFT(kernels="mdapy")` keeps pace with cuSOLVER's on the subspaces of
  the Davidson solver: a step of the tridiagonalization is one launch, the merges of a
  height of the divide and conquer go together, with their secular equations on the GPUs
  of full double precision, and the transforms take the shared memory the GPU gives (227 kB
  on the GH200). A self-consistent field with MDAPY's kernels takes 0.64 to 1.05 times the
  time of one with the vendor's on a GH200 and 0.71 to 1.21 on a V100, against 1.00 to 1.52
  and 0.82 to 1.38 before.
- The eigensolver of MDAPY's kernels makes only the eigenvectors the Davidson solver takes,
  multiplies each block of reflectors only into the rows it reaches, takes a column of a
  panel in two launches and the update of a panel as one product, and on the GPUs of full
  double precision runs every step of a small tridiagonalization in one cooperative launch:
  on a GH200 it takes 0.78 to 0.92 times the time of cuSOLVER from 154 to 512 rows and 1.15
  to 1.33 beyond, against 1.3 to 1.6 before. The real transforms of Gamma read and write
  only the planes of the sphere too, the local potential of the complex bands is taken on
  the way of the forward transform, and a k-point set again is not made again. With these,
  the cases of the GH200 take 0.53 to 0.95 times the time of the vendor's: Al108 at Gamma
  9 % less than before them, Fe16 with k-points 8 %.
- With MDAPY's kernels the same DFT computation on the same GPU gives the same numbers to the
  last bit at each run: its sums over the blocks of a kernel go in their order, and the host
  threads of the k-points add up the density of the same k-points in the same order. Two
  runs differed by up to 1.6e-12 hartree before.
- The DFT no longer does on one core of the host what each step of its self-consistent
  field repeats. Pulay's mixing of the densities runs on the GPU, where the densities stay;
  it was 15 % of a step of Fe72 on a GH200. The plane waves of each k-point are found once.
  The transforms of the pseudopotentials take every q at once and are kept while the
  pseudopotential lives, so that molecular dynamics makes them once; those of an ultrasoft
  or PAW pseudopotential took 6 to 7 s at each run before. On a GH200, Fe72 and Si64 at Gamma
  run 15 % faster, Al4 with 112 k-points 35 %, Fe16 and Fe54 with PAW 33 %, and Al108 with
  an ultrasoft pseudopotential 64 %.
- MDAPY's transforms of the complex bands skip the planes of the box that the sphere of the
  bands misses, about half of them, and the diagonal of the preconditioner of the Davidson
  solver takes the whole GPU: Fe72 and Si64 at Gamma run 12 % faster on a GH200, Fe16, Si64
  and Al32 with k-points 8 to 9 %. With MDAPY's kernels the cases of the GH200 take 0.51 to
  1.00 times the time of the vendor's.
- MDAPY's transforms skip the planes the sphere of the bands misses also where a plane of
  the box does not fit the shared memory of a block (the large grids of a V100, those
  beyond 227 kB on a GH200): the lines of the planes of the sphere go axis by axis. The
  eigenvectors of the subspaces of up to 1024 rows come back from the tridiagonal matrix in
  one launch, the leaves of the divide and conquer are solved on the GPU, the Cholesky
  factorization of the Davidson solver no longer waits for the host at each block, and the
  steps of a tridiagonalization too large for a block a column keep the trailing matrix in
  the shared memory of the GPU. On a GH200 Fe16 with k-points runs 9 % faster and Al32 10 %,
  and the eigensolver takes 0.79 times the time of cuSOLVER's in Fe16, against 1.06; on a
  V100 Fe72 runs 16 % faster, Si64 with k-points 20 %, Fe16 5 %, and Fe72 and Si64 take the
  time of the vendor's, against 1.18 and 1.19 times before.
- On the V100, whose double precision is half as fast as its single, the products of
  double precision of MDAPY's kernels take blocks of 128 threads, two or three to a
  multiprocessor, so that one sums while another waits at its barrier or for its next
  terms; a block of the last rows of a result sums only the rows it holds, and the complex
  values are read 16 bytes an instruction, as the real ones of matrices whose columns start
  on 16 bytes. The products of the self-consistent fields of Fe16 and Si64 with k-points
  and of Al108, Al256 and Fe72 at Gamma take 0.85 to 1.25 times the time of cuBLAS's, two
  in three of them 1.08 at most, against 0.87 to 1.44 and one in eight; those of one to
  thirteen columns 1.0 to 1.5 times, against 1.6 to 2.3. A self-consistent field with
  MDAPY's kernels takes 0.78 to 1.02 times the time of one with the vendor's, against 0.81
  to 1.04: Fe72 runs 6 % faster, Si64 with k-points 7 %, Fe16 and Al108 4 %, Al256 2 %.
- Fix: `DFT(precision="mixed")` with ultrasoft and PAW pseudopotentials. The solver of
  single precision makes the projections of new directions again after their step against
  its basis, which cancels as far as they lie in it, and orthonormalizes them in more
  passes where two leave them far from orthonormal. Before, with many bands a direction
  of zero norm could enter the basis, its eigenvalue far below the bands (-22 hartree in
  the first step of noncollinear iron), and the steps in double precision that followed
  took longer: 31 instead of 20 for noncollinear iron on an RTX A2000, 139 on an MI250X.
- The DFT built with HIP makes the first bands of its k-points as fast as with CUDA: the
  random numbers of their start took two logarithms each in the C++ library of the host,
  which the clang of ROCm does not fold, while the GPU stood idle. On an MI250X the start
  of Cr2O3 of the ACWF set (455 k-points) went from 50 s to 3 s, and its whole run from
  351 s to 301 s. The numbers are the same, bit for bit.
- With HIP each host thread of the DFT runs on a default stream of its own, as with CUDA,
  so that the k-points of a cell solved side by side, and the calculations of several
  threads, run at once on the GPU instead of taking turns. On an MI250X, at the central
  volume of structures of the ACWF set: Hf SC (1330 k-points) 19 s instead of 57 s, Ac XO
  (1140) 59 s instead of 186 s, Ar X2O (455) 30 s instead of 58 s, with the same
  energies. The threads of the k-points are started once for a run.

### Molecular dynamics

- MDAPY's own dynamics runs on many processes with MPI: started by `mpirun` or `srun`,
  the processes cut the box into bricks, each owning the atoms in its brick and keeping
  copies of those within the reach of the potential, and the run is that of one
  process, to the rounding of the forces; in every ensemble and with every control,
  with MDAPY's potentials on the processor. Restart files hold the atoms in their own
  order, whatever the number of processes. As LAMMPS, each process computes its own
  atoms alone, with ghosts within the cutoff and the skin, sending what the atoms of
  a many-body potential have of their neighbors to the ghosts, or the forces on the
  ghosts back, and bricks thinner than the cutoff pass the ghosts on. It needs
  mpi4py. A process of one thread computes each pair of EAM, ADP and the pair
  potentials once among the processes. See
  [On many processes](../simulation/processes.md), and its times on 1 to 40
  processes in [Performance](../performance/mpi.md).
- `minimize` under `mpirun` shares the forces of MDAPY's potentials among the
  processes, each computing the atoms of its brick with their ghosts, every process
  taking the steps of FIRE over every atom: the minimization of one process, with and
  without the box relaxing. See [Energy minimization](../simulation/minimize.md).
- `comm=`, an mpi4py communicator, for `MolecularDynamics`, `minimize`, `neb` and the
  `LAMMPS` calculator: `MPI.COMM_SELF` gives each process a simulation of its own, a
  temperature or a seed on each, and a communicator of a group splits one among the
  group. The processes of one simulation check that they hold the same system and take
  the same runs, and all raise when one differs, where a temperature on each process
  would have run one system made of the atoms of each. See
  [A simulation on each process](../simulation/processes.md#a-simulation-on-each-process).
- `neb` on many processes shares the images among them, each process computing its own
  whole: the path of one process, to the last bit, with any calculator. See
  [Minimum energy paths](../simulation/neb.md#on-many-processes).
- On many processes with a potential on the GPU, each process keeps its atoms and
  their ghosts on a GPU of its machine and runs the steps there, as LAMMPS's KOKKOS
  does: each step sends only the positions of the ghosts and the sums of the
  thermostats and barostat, in every ensemble and with every control. The processes
  of a machine take its GPUs in turn. What they send goes to MPI in the memory of the
  GPU when MPI moves it, as Open MPI built with CUDA tells, or as
  `MDAPY_GPU_AWARE_MPI` says. See [With a GPU
  each](../simulation/processes.md#with-a-gpu-each).
- On many processes of one thread the processes of a crystal compute as much each:
  the atoms of a lattice plane on a face of a brick all go to one of its two bricks,
  and the pairs across a face are shared half and half between them. Stillinger–Weber
  and Tersoff compute each term once there, as LAMMPS's `newton on`, and the pairs a
  process computes once are found in one search. See [Molecular dynamics on many
  processes](../performance/mpi.md).
- Path-integral molecular dynamics of quantum nuclei: `MolecularDynamics(..., beads=P)`,
  each atom a ring polymer of P beads, sampled by BAOAB in the normal modes with the
  PILE_L thermostat, or run without it as ring-polymer molecular dynamics, or as
  thermostatted RPMD with the centroids free, `thermostat_damping=math.inf`; `thermo`
  records the centroid-virial and primitive kinetic energies and the centroid-virial
  pressure, `md.beads` the atoms at each bead. Harmonic oscillators give the energies
  of the finite ring polymer in closed form, and neon at 20 K the averages of LAMMPS's
  `fix pimd/langevin`; under `mpirun` the beads are shared among the processes. At a
  pressure, `ensemble="npt"` with `barostat="iso"`, the barostat of Bussi,
  Zykova-Timan and Parrinello scales the centroids and the box by the centroid-virial
  pressure, as LAMMPS's `barostat BZP`: neon at 20 K and zero pressure takes the volume
  of LAMMPS, 5763 ± 7 against 5759 ± 7 Å³, and heavy atoms that of the classical
  crystal. See [Path integrals](../simulation/pimd.md).
- Restart files of molecular dynamics: `run(..., restart="md.restart",
  restart_every=1000)` and `iterate` write the state of the dynamics every so many
  steps and at the end of a run, replacing the last once the new one is whole;
  `MolecularDynamics.load(path, potential)` reads it, `resume()` finishes the run it
  stopped in, as if it had not stopped, to the rounding of the forces, and `save(path)`
  writes one between runs. On the processor and the GPU, in every ensemble and with
  every control. See [Restart files](../simulation/restart.md).
- A restart of molecular dynamics on the GPU keeps the boxes each atom crossed, its
  `image`, which the run after a restart counted again from zero.
- The noise of Langevin dynamics and baths is drawn by a counter-based generator,
  Philox4x64-10, from the seed, the index of each atom and the step, the same on the
  processor and the GPU, whatever order the GPU keeps its atoms in: a run of a seed
  on the GPU in double precision is that on the processor. Runs of the same seed draw
  other numbers than in 2.2.
- `ElectronicStopping`, a control of molecular dynamics: the friction of the electrons
  on the atoms faster than an energy, from a table of the stopping power of each
  element, for cascades of radiation damage, the energy the electrons took recorded
  as `electronic_loss`; as LAMMPS's `fix electron/stopping`, the same runs step by
  step, on the processor, on many processes, on the GPU and in LAMMPS. See
  [Electronic stopping](../simulation/electronic-stopping.md).
- MDAPY's own dynamics on the processor, `minimize` and `neb` give MDAPY's potentials
  their neighbor list with the skin as it is between two builds, instead of the pairs
  within the cutoff at each step, and they pass over the pairs beyond their cutoffs: the
  same runs to the last bit, 1.3 times as fast with EAM and 2.3 times with
  Lennard-Jones on one thread. Other calculators get the pairs within their cutoff as
  before.
- The dynamics on the processor computes the virial only at the steps that need the
  pressure, and the kernels of EAM, ADP and the pair potentials leave it out then;
  EAM's densities skip their derivatives and pairs that cross no boundary their
  shift: with the neighbor lists kept with their skin, EAM runs 1.7 times as fast on
  one thread as in 2.2 and Lennard-Jones 2.8 times, the same runs to the last bit.
  Tersoff, Stillinger-Weber, NEP and MEAM find the reverse of each pair once for a
  neighbor list, not at each call: Stillinger-Weber 1.6 times as fast, Tersoff 1.2
  times.

### Potentials and calculators

- `mdapy.calculators.D3`, the dispersion correction DFT-D3 of Grimme et al., native on
  the processor and the GPU: Becke–Johnson and zero damping, the parameters of twelve
  functionals or numbers given, the three-body term, the elements H to Lr. Added to
  another potential with `Overlay`, in single points and in molecular dynamics. Its
  results are those of s-dftd3 1.7.0 to rounding with the same constants, and those of
  LAMMPS's `pair_style dispersion/d3` to the rounding of its tables; on the GPU it finds
  its pairs itself, for any box. See [DFT-D3 dispersion](../simulation/potentials/d3.md).
- `ZBL`, the screened nuclear repulsion of Ziegler, Biersack and Littmark switched off
  between two distances, as LAMMPS's `pair_style zbl`, on the processor and the GPU.
  See [Pair potentials](../simulation/potentials/pair-potentials.md#the-zbl-repulsion).
- `Overlay`, calculators added together, as LAMMPS's `pair_style hybrid/overlay`: a
  ZBL on an EAM for the close collisions of a cascade, the same as LAMMPS atom by atom
  and in a cascade with electronic stopping step by step; on the processor, on many
  processes, split as its calculators, and on the GPU. See [Overlaid potentials](../simulation/potentials/overlay.md).
- `CalculatorResult.per_atom`: other values of each atom by column name, which become
  columns as the forces do.

### Properties

- `mdapy.properties.transport.vineyard_rate(initial, saddle, calculator)`: the rate of a
  thermally activated event in harmonic transition state theory (Vineyard), from its
  barrier and the normal modes of its initial state and its saddle point, such as those
  of `neb`, as a `VineyardResult` with its `rate(temperature)`; with any calculator. The
  modes of a perfect crystal are its phonons at the wave vectors its box holds. See
  [rates of events](../simulation/transition-rates.md).
- `mdapy.properties.defects.activation_volume(initial, saddle, calculator)`: how a stress
  changes the barrier of a thermally activated event, from its initial state and its
  saddle point, such as those of `neb`: the change of the elastic dipole and, with the
  elastic constants, the activation volume tensor, as an `ActivationVolumeResult`. The
  jump of a vacancy in tungsten agrees with the barriers of bands found again in
  strained boxes to 0.5 %. See
  [activation volumes](../properties/activation-volume.md).
- `mdapy.properties.defects.elastic_dipole(perfect, defect, calculator)`: the elastic
  dipole of a point defect, from the stress it leaves in the box of the perfect crystal,
  and with the elastic constants its relaxation volume tensor, as an
  `ElasticDipoleResult`; with any calculator. A
  vacancy and a dumbbell of tungsten agree with the strain of the box relaxed to zero
  stress around them to 0.6 % in 1024 sites. See
  [elastic dipoles](../properties/elastic-dipole.md).

### Analysis

- `mdapy.analysis.TotalScattering(radiation, q_max)`: the total structure factor S(q)
  and F(q) and the reduced pair distribution function G(r) as X-rays or neutrons see
  them, each pair of elements weighted by the form factors or the scattering lengths;
  its `TotalScatteringResult` has `transform`, G(r) from S(q) over the range an
  experiment measures, with the function of Lorch. Against the sum over the wave vectors of the box in NumPy. See
  [Total scattering](../analysis/total-scattering.md).
- `mdapy.analysis.PowderDiffraction(wavelength, two_theta)`: the X-ray or neutron powder
  pattern of every wave vector of the box at its own angle, with the Lorentz-polarization
  factor, a Debye–Waller factor and a broadening, in a `PowderDiffractionResult`; against LAMMPS's `compute xrd` and the
  reflections of copper. See
  [Powder diffraction](../analysis/powder-diffraction.md).
- `mdapy.elements.xray_form_factors(elements, q)`, the form factors of the neutral atoms
  of Waasmaier and Kirfel (1995), and `neutron_scattering_lengths(elements,
  mass_numbers)`, the coherent scattering lengths of the elements and their isotopes of
  Rauch and Waschkowski (2003).
- `StructureFactor(weight=...)`: each atom weighed by a column, a component or an
  expression over the columns in the sums of the direct method; the magnetic moments of
  the atoms give the magnetic structure factor, where a magnetic order scatters, such as
  antiferromagnetic chromium at (100). See
  [weighted by a property of the atoms](../analysis/structure-factor.md#weighted-by-a-property-of-the-atoms).

### Installation and GPUs

- The GPU part of MDAPY runs on AMD GPUs: the kernels of the potentials and of
  molecular dynamics, written for CUDA, compile as they are with HIP of ROCm 6
  (`-Ccmake.define.MDAPY_HIP=ON`, the module `mdapy._hip`), and `device="cuda"` uses
  whichever GPU part is there. On the Instinct MI250X they give the results of the
  processor as on NVIDIA GPUs. See [AMD GPUs](../getting-started/installation.md#potentials-dynamics-and-dft-on-an-amd-gpu).
- `pip install "mdapy[full]"` installs matplotlib, spglib and seekpath, the optional
  packages MDAPY's own features use, so that every feature works; the extras `plot` and
  `symmetry` still work.

### Examples

- The example [Radiation damage in tungsten and MoNbTaVW](../examples/radiation-cascade.md)
  replaces the collision cascade in tungsten: with the machine-learned potential of Liu
  et al. (2025), the threshold displacement energies of Mo, Nb, Ta, V and W and of each
  element in the alloy over all directions, their Figures 3 and 4, and the Frenkel pairs
  of cascades of 1 to 10 keV against the NRT and arc-dpa models; the four scripts that
  ran them.
- The example [Isotopes of lithium hydride](../examples/lih-isotopes.md): path integrals
  of 40 beads give the lattice of ⁶LiH, ⁷LiH, ⁶LiD, ⁷LiD and ⁷LiT at room temperature,
  a = A μ^−1/2 + B with A = 0.0495 Å against 0.054 Å measured, where classical nuclei
  give the same lattice for all five.
- The example [A potential from MDAPY's DFT](../examples/dft-potential.md): generated cells
  of aluminium labelled by MDAPY's DFT, a NEP model trained on them, and its equation of
  state, vacancy, surface and phonons against the DFT's; the elastic constants of
  aluminium against the mesh of k-points.

## 2.2.1

A fix of 2.2.0:

- LAMMPS data files: the element of each atom type follows its line of `Masses` by the
  type the line names, not by its place in the section. Lines in another order than the
  types, which LAMMPS's `read_data` takes, gave the atoms the elements of other types
  (`2 1.008 # H` before `1 15.9994 # O` made type 1 H); the masses were right
  ([#163](https://github.com/mushroomfire/mdapy/issues/163)).

## 2.2.0

MDAPY 2.2: its own molecular dynamics engine, on the processor and on NVIDIA GPUs, made
for materials and machine-learned potentials, with the controls of mechanical and thermal
loading and of shock; the GPU part as a package of its own,
`pip install "mdapy[cuda12]"`; the classic potentials of LAMMPS as native calculators; the
thermal conductivity by Green–Kubo, HNEMD and NEMD in MDAPY; minimum energy paths by the
nudged elastic band; the coverage of descriptor space and generated training sets; and the
API in layers. What 2.2 holds is in the notes of 2.2.0rc1 below. Code written for 2.1
keeps working: the names that moved warn until 2.4, and the API of 2.2.0, its additions
included, holds in every later 2.x release. Since 2.2.0rc1:

- With an `Indenter`, MDAPY's own dynamics on the processor took the energy of the last
  indenter for the virial of the atoms, so that the pressure and the stress of `thermo`,
  and a barostat, were wrong while an indenter was there; on the GPU and in LAMMPS they
  were right. See [Indentation](../simulation/indentation.md).
- `nemd` takes the temperature of each slab from the atoms in it at the start, as it
  takes the baths, and places the slab at their mean position. The atoms of a bath on
  the edge of its slab vibrated across it and warmed or cooled the next slab, by up to
  1 K in solid argon at 40 K, on one side of the bath only. The conductivity, fitted
  without the slabs next to the baths, moved within its errors. See
  [NEMD](../properties/nemd.md).
- Examples run again, larger and longer: [Deformation](../simulation/deformation.md)
  draws the stresses of copper as they are and adds graphene pulled along its two
  directions; [NEMD](../properties/nemd.md) shows the heat of the baths and its
  table of lengths with three seeds; [Indentation](../simulation/indentation.md)
  presses a film 36 nm thick and draws its dislocation lines; the wave diagram of
  [shock and spall](../examples/shock.md) leaves the slabs without atoms white. Graphene in
  [Sheets](../properties/sheets.md) and
  [Elastic constants of graphene](../examples/graphene-elastic.md) takes the NEP model of
  carbon in place of LCBOP.

## 2.2.0rc1

The release candidate of MDAPY 2.2: its own molecular dynamics engine, on the processor
and on NVIDIA GPUs, made for materials and machine-learned potentials, with the controls
of mechanical and thermal loading and of shock; the GPU part as a package of its own,
`pip install "mdapy[cuda12]"`; the classic potentials of LAMMPS as native calculators;
the thermal conductivity by Green–Kubo, HNEMD and NEMD in MDAPY; minimum energy paths by
the nudged elastic band; the coverage of descriptor space and generated training sets;
and the API in layers, simulations in `mdapy.simulation` and the properties of materials
in `mdapy.properties`. Nothing of 2.1 is taken away: the names that moved keep working,
with a warning, until 2.4. One result changes: the heat flux of EAM, now that of Fan et
al. (2015), gives a lower conductivity than 2.1. Until 2.2.0 only fixes and
documentation follow.

### API in layers

- The calculations of properties live in `mdapy.properties`, in five modules by what
  they give, and `mdapy.simulation` keeps what runs a simulation, `MolecularDynamics`,
  `minimize`, `thermal_velocities` and its `controls`: a feature belongs where its
  result belongs, and `mdapy.lattice_dynamics`, which held the conductivities and the
  elastic constants beside the phonons, goes. The old imports keep working in 2.2 and
  2.3, with a `DeprecationWarning` that names the new one, and go in 2.4. See the
  [API reference](../reference/api/index.md) and
  [Compatibility](compatibility.md#when-something-has-to-change).
  - `mdapy.properties.defects`, from `mdapy.simulation`: `vacancy_formation_energy`,
    `VacancyResult`, `surface_energy`, `SurfaceResult`, `stacking_fault_energy`,
    `StackingFaultResult`, `stacking_fault_free_energy`, `FaultFreeEnergyResult`.
  - `mdapy.properties.elastic`, from `mdapy.lattice_dynamics`: `elastic_constants`,
    `ElasticResult`, `SheetElasticResult`, `thermal_elastic_constants`,
    `ThermalElasticResult`, `md_elastic_constants`.
  - `mdapy.properties.phonons`, from `mdapy.lattice_dynamics`: `phonons`, `Phonons`,
    `PhononDOS`, `ThermalProperties`, `BandStructure`, `read_band_structure`,
    `primitive_cell`, `force_constants`, `displaced_supercells`, `ForceConstants`,
    `read_force_constants`, `bond_stiffness`, `BondStiffness`, `thermal_phonons`,
    `phonons_from_frames`.
  - `mdapy.properties.transport`, from `mdapy.lattice_dynamics`: `thermal_conductivity`,
    `ThermalConductivity`, `green_kubo`, `green_kubo_from_flux`, `GreenKubo`; and the
    new `hnemd`, `HNEMD`, `nemd` and `NEMD`.
  - `mdapy.properties.thermodynamics`, from `mdapy.lattice_dynamics`: `quasi_harmonic`,
    `QuasiHarmonicResult`, `SheetQuasiHarmonicResult`; from `mdapy.simulation`:
    `free_energy`, `FreeEnergyResult`, `PhaseCoexistence`, `melting_point`,
    `MeltingPointResult`, `MeltingAttempt`, `binary_phase_diagram`, `BinaryPhaseDiagram`,
    `TieLine`, `PhaseBoundary`, `pressure_temperature_diagram`,
    `PressureTemperatureDiagram`.

### Molecular dynamics

- `MolecularDynamics` runs in MDAPY itself with any calculator but a LAMMPS one, such
  as NEP, EAM or an ASE calculator, for small systems: the equations and steps of
  LAMMPS's fixes `nve`, `nvt`, `npt` and `nph`, which give the same runs with the same
  constants, and Langevin dynamics, `run(..., thermostat="langevin", seed=)`, also in
  LAMMPS; a `movable` column keeps atoms still. See
  [Molecular dynamics](../simulation/running.md).
- The potentials of MDAPY run on an NVIDIA GPU with CUDA: `EAM`, `EAM.zhou`,
  `LennardJones`, `Morse`, `ADP`, `Tersoff`, `StillingerWeber`, `MEAM` and `NEP` take `device="cuda"`
  and `precision`, `"mixed"` (by default,
  single precision for the terms of each pair and double for the positions and the
  sums, as the GPU package of LAMMPS in mixed precision) or `"double"`, and compute on
  the device with a neighbor list of their own; every calculator has `device` and
  `precision`. `MolecularDynamics` with such a potential runs on the GPU whole, in
  every ensemble and with atoms held by a `movable` column; the atoms are copied back
  only for records and frames. See [On the GPU](../simulation/gpu.md).
- The GPU part of MDAPY is a package of its own on PyPI, `mdapy-cuda12`, built with
  CUDA 12 for Linux on x86-64 and ARM and NVIDIA GPUs from the V100 on:
  `pip install "mdapy[cuda12]"` installs it at the version of MDAPY, and it needs only
  the driver of the GPU, 525 or newer. MDAPY built from its source with the CUDA
  toolkit holds its own, which comes first; `show_versions` names the GPU part in use.
  See [Installing the GPU part](../simulation/gpu.md#installing-the-gpu-part).
- `MolecularDynamics.iterate(steps, *, save_every, ...)` runs as `run` does and gives the
  atoms every `save_every` steps as the run reaches them, keeping none, so that
  `mdapy.io.write(path, md.iterate(...))` writes a trajectory while it runs, in LAMMPS
  and in MDAPY; the run stops where the reading stops. See
  [Frames in files](../simulation/records.md#frames-in-files). A run of no
  steps records the thermodynamic state once, and with `save_every` keeps the atoms once,
  not twice.
- `MolecularDynamics(log=...)` and `minimize(log=..., log_every=10)` write what
  they do to a file or a stream as they go: a heading with the engine and the
  potential, the settings of each run, the thermodynamic state with the wall
  time, and the speed of each run or where it stopped; rows of numbers between
  lines that start with `#`, which `numpy.loadtxt` reads back. See
  [Molecular dynamics](../simulation/records.md#log).
- The logs of molecular dynamics, `minimize` and `neb` name the hardware in their
  heading: the processor, its logical CPUs and the memory of the machine, and a GPU's
  memory, compute capability and multiprocessors. See
  [Records and frames](../simulation/records.md#log).
- `mdapy.simulation.thermal_velocities(system, temperature, *, seed, mask=None)`:
  velocities of a temperature for the atoms of a system, or of a part of
  them, with no total momentum, those `MolecularDynamics.velocities` gives in
  MDAPY with the same seed; a system's velocities are where a run starts. See
  [Molecular dynamics](../simulation/running.md#running).
- Controls of molecular dynamics: `run(..., controls=[...])` and `iterate`
  hold groups of atoms still (`mdapy.simulation.controls.Hold`), move them at a
  velocity and record the force on them (`Move`), push them (`AddForce`), or
  keep them at a temperature and record the heat this takes (`Langevin`), for
  that run, in MDAPY and in LAMMPS alike; the temperature and the thermostat
  count the directions that move freely. See
  [Groups and controls](../simulation/controls.md).
- The controls of a run of molecular dynamics, `Hold`, `Move`, `AddForce`, `Langevin`,
  `Deform`, `AdaptiveTimestep`, `Switch`, `Wall` and `Indenter`, live in a module of their
  own, `mdapy.simulation.controls`, beside `MolecularDynamics` in `mdapy.simulation`:
  `from mdapy.simulation.controls import Deform`. See
  [Groups and controls](../simulation/controls.md).
- `mdapy.simulation.controls.Deform`, a control that stretches, compresses or shears the
  box at constant strain rates, engineering or true, the atoms carried with it,
  with a barostat on the lengths it leaves for uniaxial stress; in MDAPY, on the
  GPU and in LAMMPS (`fix deform`) alike. See
  [Deformation](../simulation/deformation.md).
- `mdapy.simulation.controls.AdaptiveTimestep`, a control that sets the time step by the
  fastest atom, so that no atom moves more than a distance in a step, within
  bounds, as LAMMPS's `fix dt/reset`: for collision cascades; in MDAPY, on the GPU
  and in LAMMPS alike. See [Adaptive time step](../simulation/adaptive-timestep.md).
- `mdapy.simulation.controls.Indenter`, a control of a virtual indenter, as LAMMPS's
  `fix indent`: a sphere, a cylinder or a plane, still or moving, that pushes the
  atoms inside it out with a force K d², recording the force on it and its energy;
  in MDAPY, on the GPU and in LAMMPS alike. See
  [Indentation](../simulation/indentation.md).
- `mdapy.simulation.controls.Wall`, a control of a flat wall across an axis that reflects
  the atoms that pass it, still (a momentum mirror) or moving at a velocity (a
  piston that drives a shock wave), as LAMMPS's `fix wall/reflect` and
  `fix wall/piston`; in MDAPY, on the GPU and in LAMMPS alike. See
  [Walls](../simulation/walls.md).
- `run(..., ensemble="nphug")`, the Hugoniostat of LAMMPS's `fix nphug`: a barostat
  at one pressure, along one axis or alike along every axis, and a thermostat that
  drives the energy to the Hugoniot of the state at the start, or of `hugoniot`;
  `thermo` records the distance from it and the shock and particle velocities. And
  barostats along one axis, `barostat="x"`, `"y"` or `"z"`, as `fix npt ... z`.
  In MDAPY, on the GPU and in LAMMPS alike. See
  [Hugoniostat](../simulation/hugoniostat.md).
- `run(..., ensemble="msst", barostat="z", shock_velocity=...)`, the multiscale
  shock technique of LAMMPS's `fix msst`: the box compressed along an axis as by a
  steady shock of that velocity, its settings `q`, `mu` and `tscale` in `msst`, the
  reference in `hugoniot`; `thermo` records the distances from the Hugoniot and the
  Rayleigh line, the particle velocity, the Lagrangian position and the energy of
  the box. In MDAPY, on the GPU and in LAMMPS alike. See
  [Multiscale shock technique](../simulation/msst.md).

### Minimum energy paths

- `mdapy.simulation.neb(initial, final, calculator, *, images=5, climb=True)`: the
  minimum energy path between two states by the nudged elastic band, with the improved
  tangent and the climbing image of Henkelman, Uberuaga and Jónsson (2000), which gives
  the saddle point and the barrier: the band of LAMMPS's `neb`, to 1e-9 eV on the saddle. Any calculator,
  on the processor or the GPU, or one for each image, which then compute at the same
  time, as VASP in directories of their own; the images start on a straight line or
  relaxed on the image dependent pair potential (`interpolation="idpp"`). `NEBResult`
  holds the band, its energies, the distances along it and the barrier, and `profile`
  the energy between the images. See [Minimum energy paths](../simulation/neb.md).

### Potentials

- Native calculators of the classic potentials of LAMMPS, which read its files and compute
  energies, forces and virials as LAMMPS does, atom by atom, sharing the energy and the
  virial of each term among its atoms as LAMMPS does:
  [`MEAM`](../simulation/potentials/meam.md) (`pair_style meam`, first and second
  neighbors, the reference structures fcc, bcc, hcp, dia, dim, sc, b1, b2 and l12),
  [`ADP`](../simulation/potentials/adp.md) (`pair_style adp`),
  [`Tersoff`](../simulation/potentials/tersoff.md) (`pair_style tersoff`),
  [`StillingerWeber`](../simulation/potentials/stillinger-weber.md) (`pair_style sw`),
  [`LennardJones`](../simulation/potentials/pair-potentials.md) (`pair_style lj/cut`, with its
  mixing rules) and [`Morse`](../simulation/potentials/pair-potentials.md) (`pair_style morse`).
  Where two entries of a Tersoff or Stillinger–Weber file meet in one term and disagree,
  LAMMPS takes one by the numbering of the atoms or the order of the neighbors; these take
  their mean, the same whatever the order. Each has the `cutoff`, `elements` and
  `implemented` of every calculator; `masses`, `path`, `cutoffs`, `epsilon`, `sigma`, `rc`,
  `library` and `parameters` where they apply.

### Properties

- `mdapy.properties.transport.nemd(system, potential, temperature)`: the thermal
  conductivity by nonequilibrium molecular dynamics, a hot and a cold Langevin bath in
  two slabs of the box, the heat they drive over the gradient of temperature between
  them; in MDAPY, on the GPU and in LAMMPS. See
  [NEMD conductivity](../properties/nemd.md).
- `mdapy.properties.transport.hnemd(system, potential, temperature, *, field)`: the
  thermal conductivity by homogeneous nonequilibrium molecular dynamics in MDAPY, a
  small field pushing each atom through its virial, as GPUMD does, with EAM, the
  pair potentials and NEP. See [HNEMD conductivity](../properties/hnemd.md).
- `hnemd(..., convective=True)` puts the energy each atom carries in the field and in
  the flux, as Evans's method does, for liquids and hot solids of one element: each atom
  pushed also by the field times its energy less their mean, its kinetic energy at the
  velocity the end of the step gives it. At constant energy the field does the work of
  the whole flux, on the processor and the GPU. See
  [HNEMD conductivity](../properties/hnemd.md).
- `green_kubo` takes MDAPY's EAM, pair potentials and NEP: its molecular dynamics
  run in MDAPY, with the heat flux of the atomic energies and virials of the
  potential, the flux of LAMMPS's `compute heat/flux` for the same atoms; or in
  LAMMPS, as before, for a LAMMPS calculator. Stillinger–Weber, Tersoff, ADP and
  MEAM, whose virials of each atom do not give the heat flux, are refused. See
  [Green–Kubo conductivity](../properties/green-kubo.md).
- The [Green–Kubo](../properties/green-kubo.md) and
  [HNEMD](../properties/hnemd.md) conductivities take Stillinger–Weber and
  Tersoff, on the processor and the GPU: their heat flux has the energy of each
  three-body term whole with its centre atom and the virials of each atom of Fan et al.
  (2015). The energies and virials of each atom that `compute` gives stay LAMMPS's
  shares, which would give a wrong flux. In a free cluster the flux is the change of the
  moment of the energies to 3e-7.
- The heat flux of EAM in `green_kubo` and `hnemd`: the virial of each atom of Fan et al.
  (2015), from the derivatives of the energies of the others, instead of its pair forces
  split in halves, LAMMPS's centroid stress of EAM, which do not give the change of the
  moment of the energies in a free cluster. The conductivity of copper with Zhou's EAM
  is 9 % lower at 300 K, and 12 % lower in the liquid at 1600 K, than with the flux of
  2.1, which LAMMPS's `compute heat/flux` gives. The energies and virials of each atom
  that `compute` gives stay LAMMPS's. See
  [Green–Kubo conductivity](../properties/green-kubo.md).
- `thermal_conductivity(..., progress=None, cancel=None)` reports its progress and stops
  when asked, between the pieces of the scattering of each wave vector, as the other long
  calculations do: `progress(done, total)` counts the pieces, and a `CancelToken` raises
  `mdapy.errors.Cancelled`.
- `free_energy` takes MDAPY's own potentials: the solid is switched to an Einstein
  crystal and the liquid to the Uhlenbeck–Ford model in MDAPY's dynamics, on the
  processor or on the GPU, through
  three new parts: `mdapy.simulation.controls.Switch`, a control that turns the potential of a
  run into another, recording λ and the difference of their energies, as LAMMPS's
  `fix ti/spring` and `pair_style hybrid/scaled`; `mdapy.calculators.Springs`, the
  springs of an Einstein crystal; and `mdapy.calculators.UhlenbeckFord`, LAMMPS's
  `pair_style ufm`, also on the GPU. `run(..., keep_momentum=True)` gives Langevin
  dynamics whose random forces keep the total momentum (`fix langevin ... zero yes`).
  `stacking_fault_free_energy` runs in MDAPY likewise. See
  [Switching between potentials](../simulation/switching.md) and
  [Free energy](../properties/free-energy.md).
- `melting_point` takes any calculator: its molecular dynamics run in MDAPY, or in
  LAMMPS for a LAMMPS calculator; the solid half is held by a `Hold` while the
  other melts with a thermostat of its own, and the crystal gets its velocities
  from `thermal_velocities`, in either engine. See
  [Melting point](../properties/melting-point.md).
- `md_elastic_constants` takes any calculator: its molecular dynamics run in
  MDAPY, or in LAMMPS for a LAMMPS calculator, with the Langevin thermostat of
  `run` in either; the Born term of the fluctuations in MDAPY is that of
  LAMMPS's `compute born/matrix numdiff`. The kinetic term counts all N atoms,
  as the thermostat no longer holds the momentum of the center of mass. See
  [Elastic constants from molecular dynamics](../properties/md-elastic.md).
- `thermal_phonons` takes any calculator: its molecular dynamics run in MDAPY,
  or in LAMMPS for a LAMMPS calculator, with the Langevin thermostat of `run`
  in either. See [Phonons at finite temperature](../properties/thermal-phonons.md).

### Analysis and visualization

- `SpatialBinning` reduces moving atoms: `reduction="mass_mean"`, the mean weighted by
  mass, the velocity of the center of mass of a bin for a column of velocities;
  `"temperature"` of the velocities and `"stress"` of the virials of each atom, both
  about the center of mass of each bin, for the profiles of shocks and flows. See
  [Spatial binning](../analysis/spatial-binning.md#moving-atoms).
- `SpatialBinning(..., bounds=[(lo, hi)])` bins a fixed range of each axis, in Å along
  its box vector from (0, 0, 0), instead of the box: the same bins in every frame of a
  run whose box changes or whose atoms leave it along a direction that is not periodic,
  as in the release of a shock. See
  [Spatial binning](../analysis/spatial-binning.md#fixed-bins).
- `render(..., dislocation_color="family")` colors dislocation lines by the family of their
  Burgers vector, as before; `"character"` by the angle of each piece of a line to its
  Burgers vector, from blue for screw to red for edge on coolwarm; or in one color. See
  [Screw and edge](../analysis/dislocations.md#screw-and-edge).
- `mdapy.io.read`, `read_trajectory` and `detect_format` name
  `mdapy.analysis.read_dislocations` in their error for a CA file (`.ca`), which holds
  dislocations rather than atoms; they only said that the format was unknown.

### MLIP

- `mlip.entropy` measures how much of descriptor space a training set covers, and
  `mlip.information_gain` what new structures add to it, without labels and whatever the
  model: the methods of QUESTS, with its descriptor of the nearest neighbors of each atom,
  `mlip.QUESTS(cutoff, num_neighbors)`, whose `descriptors` have `dimension` values per
  atom. The information gain stays finite far from all reference points. See
  [Coverage of descriptor space](../mlip/coverage.md).
- `mlip.generate_structures` makes the structures of a training set without a model or a
  calculation: periodic cells of 2 to 32 atoms, many small and few large, of random shape
  and composition, a fifth of them slabs or clusters in vacuum, whose atoms, box and
  elements are moved while they raise the entropy of the descriptors of the set, after
  Subramanyam and Perez (2025) and Bochkarev et al. (2026). The volume per atom and the
  shortest distances bound them, a calculator and `max_energy` their energy, a
  `reference` training set is complemented. It makes `count` structures, 1000 for each
  element by default, and gives them in the order they were kept with the entropy of the
  set as they were, in a `GeneratedStructures`, whose `extend` adds more where the
  generation ended; the `config_type` of each, bulk, slab or cluster, groups them. See
  [Generated structures](../mlip/generation.md).

### Documentation

- The documentation gives MDAPY's own molecular dynamics a part of its own in the user
  guide, [Simulation](../simulation/index.md): an overview of what the engine
  is for and of every feature with where it runs, then running,
  [ensembles](../simulation/ensembles.md),
  [records and frames](../simulation/records.md),
  [LAMMPS](../simulation/in-lammps.md), the controls, mechanical loading and
  shock, with a page on [choosing a method](../simulation/shock.md) of shock,
  and [energy minimization](../simulation/minimize.md). The potentials and
  the properties have parts of their own, the properties in the groups of
  `mdapy.properties`; the pages of `user-guide/simulation/` that moved there keep their
  old addresses, which lead to them.
- The example [Shock and spall in copper](../examples/shock.md): a piston at 1 km/s for
  5 ps through 320000 atoms on a GPU, then no piston: the wave diagram of the stress
  along z in fixed slabs, the shock, its release and the spall where the releases meet,
  the velocity of the free surface with its pull-back signal, and slices of the copper
  from the stacking faults behind the front to the voids that open and tear it apart.

### Changes and fixes

- Along a box vector that is not periodic, the box that MDAPY's own dynamics gives grows
  to hold the atoms that left it, never smaller than the box given, as LAMMPS's
  boundary `m` grows it, which the LAMMPS dynamics already did: in `system`, the frames,
  and the volume and pressure of `thermo`. It stayed as given, with the atoms outside
  it. See [Running molecular dynamics](../simulation/running.md#parameters).
- In LAMMPS, atoms held along some directions by `Hold` and pushed by an `AddForce`
  given after it moved along the held directions: LAMMPS applies its fixes in the
  order they are defined, and the added force came after the `setforce`. The added
  forces are now defined first, so that the order of the controls does not matter, as
  in MDAPY. See [Groups and controls](../simulation/controls.md).

## 2.1.0

MDAPY 2.1: lattice dynamics beyond the harmonic phonons, from force constants of any
calculator or of DFT to the thermal conductivity; elastic constants along directions, of
polycrystals and from the fluctuations of the stress; the dislocation analysis, no longer
experimental, with OVITO's CA files; sheets in every thermal method; `mdapy.fitting` for
splines, least squares and equations of state; and fixes. What 2.1 holds is in the notes of
2.1.0rc1 and 2.1.0rc2 below. Code written for 2.0 keeps working: the API of 2.0.0 holds,
and from here on that of 2.1.0, its additions included, holds in every later 2.x release.
Since 2.1.0rc2:

- `PolynomialFit(coefficients, covariance, residuals, r_squared)`,
  `SurfaceFit(powers, coefficients, covariance, residuals, r_squared)` and
  `EquationOfState(form, parameters, covariance, residuals, r_squared)` are made of the
  values they hold, such as a polynomial of known coefficients or an equation of state of
  published parameters. In 2.1.0rc1 and rc2 the first two took the scaled form that the fits
  evaluate in, and `EquationOfState` its bulk modulus in eV/Å³ and its errors.
  `EquationOfState.covariance` gives the covariance of `e0`, `v0`, `b0` and `b0_prime`,
  as each fit gives its own.
- The documentation says in words what each symbol of a formula stands for, and the
  [cheat sheet](../getting-started/learn/cheat-sheet.md) holds the additions of 2.1: fitting,
  lattice dynamics from elastic constants to the thermal conductivity, dislocations and CA
  files, and NEP with LAMMPS. The page of [EAM](../simulation/potentials/eam.md) says that
  an average atom needs a potential of the eam/alloy form, as `EAM.average` refuses an
  `eam/fs` one.
- `md_elastic_constants` takes `method=None` by default: the strains for a crystal, the
  fluctuations for a sheet, which wrinkles under a strain that compresses it. Strains of
  ±1 % on 16 × 16 cells of graphene with LCBOP at 100 K gave C11 217 N/m along x and
  176 N/m along y, against 274 N/m for both from the fluctuations. A new example,
  [Elastic constants of graphene](../examples/graphene-elastic.md), compares molecular
  dynamics with the quasi-harmonic approximation from 100 to 1000 K and on sheets of 128
  to 2048 atoms.
- `MolecularDynamics` keeps the atoms of a system outside its box along a direction that is
  not periodic: the box grows to them. LAMMPS left them out without a word, and a sheet on
  the face of its box, as `build_crystal("graphene")` makes it, loses the atoms that a run
  takes below it. `md_elastic_constants` of graphene by fluctuations at 10 K started from
  such a box and gave C11 243 N/m with LCBOP; it now gives 329 N/m, against 331 N/m
  static. If LAMMPS holds fewer atoms than the system, `MolecularDynamics` raises
  `InvalidParameter`.
- Under MPI, `md_elastic_constants` with `method="fluctuation"`, `green_kubo` and
  `free_energy` read the values that LAMMPS writes to a file on its main process, which sends
  them to the others. Each process looked for them in a temporary folder of its own, where
  only the main process's had them, and stopped. `md_elastic_constants` averages 50 boxes of
  its run into the mean box, as `free_energy` and `melting_point` do, rather than one every
  `every` steps, each kept with all its atoms on every process: 20 000 steps of 6912 atoms
  took about 800 MB on each.
- The example [LAMMPS on many processes with MPI](../examples/mpi.md) is two scripts: one
  started by `mpirun` builds the system on the main process and runs it, LAMMPS writing the
  frames with a dump as it runs; the other analyses the files with every core. The frames of
  `save_every` stay in the memory of every process, about 60 bytes per atom each; see
  [Frames in files](../simulation/records.md#frames-in-files).
- `quasi_harmonic` compares the jump of the free energy where a pair of atoms crosses the
  cutoff with its change over an eighth of the range of the volumes, the spacing of the
  default nine, whatever their number. It compared it with the change between neighbouring
  volumes, so that more volumes over the same range were refused although the results did
  not change: 13 volumes of `EAM.zhou` copper from 0.97 to 1.07 at 400 K had a jump of 3.5 %
  and were refused, 7 had 0.9 %; both now have 1.6 % and give the same results within 1 %.
  See [Crossing the cutoff](../properties/quasi-harmonic.md#crossing-the-cutoff).
- `plot.parity` draws several sets on the same axes: their range and one diagonal hold them
  all, where each call had set them to its own set.
- `plot.rdf`, `plot.structure_factor`, `plot.bond_angles` and `plot.msd` show the points
  of a curve of 30 points or fewer as dots on its line, such as the MSD of a few frames.
  The pictures of the [quasi-harmonic approximation](../properties/quasi-harmonic.md),
  the [elastic constants at finite temperature](../properties/thermal-elastic.md)
  and the [thermal conductivity](../properties/thermal-conductivity.md) show the
  temperatures computed the same way.

## 2.1.0rc2

The second release candidate of MDAPY 2.1: since 2.1.0rc1, the check of the cutoff of the
quasi-harmonic methods measures how much the free energy jumps, so that potentials smooth
at their cutoff, `EAM.zhou` among them, are computed; `EAM` reads the `eam/fs` and funcfl
files of LAMMPS; and an example runs LAMMPS on many processes with MPI. The API of 2.0.0
holds. Until 2.1.0 only fixes follow.

- `quasi_harmonic` and `thermal_elastic_constants` with the quasi-harmonic method
  measure how much the free energy jumps where a pair of atoms crosses the cutoff, and
  raise `InvalidParameter` only when the jump is more than 2 % of its change between
  neighbouring volumes or over the strain, naming the jump and its part. 2.1.0rc1 raised
  it for every crossing, so that every range of volumes about the fcc crystal of
  `EAM.zhou`, whose cutoff is its fifth shell, was refused for a jump of 1 %. Potentials
  cut off without smoothing, or NEP, jump by 4 to 33 % and are refused as before. See
  [Crossing the cutoff](../properties/quasi-harmonic.md#crossing-the-cutoff).
- `EAM(path)` reads `eam/fs` files of LAMMPS, Finnis–Sinclair potentials in which each
  element gives each element an electron density of its own, such as those of Mendelev
  et al. for Cu–Zr, Al–Fe and Fe–P, and computes them as `pair_style eam/fs`; `write`
  writes them back as `eam/fs`. The format is told apart from `eam/alloy` by the number
  of values in the file. See
  [Finnis–Sinclair potentials](../simulation/potentials/eam.md#finnissinclair-potentials).
- `EAM(path)` reads the funcfl files of LAMMPS `pair_style eam`, one element each, such as
  the potentials of Foiles et al. (`Cu_u3.eam`), and `EAM([paths])` mixes several of them
  into an alloy as LAMMPS does: the tables interpolated onto one grid, the pairs from the
  effective charges. `EAM.path` is then the tuple of the files. See
  [Funcfl files](../simulation/potentials/eam.md#funcfl-files).
- A new example, [LAMMPS on many processes with MPI](../examples/mpi.md): a script started by
  `mpirun` builds and analyses on its main process and runs LAMMPS through MDAPY on every
  process, 12 times faster on 16 processes for 108 000 atoms.

## 2.1.0rc1

The release candidate of MDAPY 2.1: lattice dynamics beyond the harmonic phonons, from
force constants of any calculator or of DFT to the thermal conductivity; elastic constants
along directions, of polycrystals and from the fluctuations of the stress; the dislocation
analysis, no longer experimental, with OVITO's CA files; sheets in every thermal method;
and fixes. The API of 2.0.0 holds, and a test keeps it: each addition is named below. Until
2.1.0 only fixes follow.

### Lattice dynamics

- `mdapy.lattice_dynamics.ForceConstants(cell, supercell, second)` holds the second order
  force constants of a crystal in a supercell; `phonons()` gives their `Phonons`, and
  `write(path, *, full=False)` and `read_force_constants(path, cell, supercell)` write and
  read phonopy's `FORCE_CONSTANTS`, compact or full, for any supercell matrix: force
  constants of phonopy, from VASP for example, give MDAPY's phonons. See
  [Force constants](../properties/force-constants.md).
- `mdapy.lattice_dynamics.force_constants(cell, frames, *, symmetry=None)` fits the second
  order force constants of a crystal to the forces of displaced supercells from any
  calculator or from DFT, with the symmetry of the crystal, the exchange of the two atoms
  and the sum rule exact, and gives their number of free `parameters` and the relative
  `error` of the forces; `displaced_supercells(cell, *, supercell, method="finite",
  displacement=0.01, count=1, seed=None, symmetry=None)` makes the supercells, the moves of
  `phonons` or random patterns by plus and minus. The atoms of the frames are matched by
  position, so OUTCAR files of VASP serve as they are.
- `force_constants` takes a `cutoff`: the force constants of the pairs of the crystal no
  farther apart than it, under every operation of the crystal also in supercells of less
  symmetry, and zero beyond; `ForceConstants.cutoff` says which. The page gives how far
  the frequencies of copper move with the cutoff.
- `force_constants` takes a `cutoff_third`: third order force constants, of three atoms
  each within it of the others, under every operation of the crystal and every order of
  the atoms and summing to zero over the third, fitted with the second order from random
  patterns. `ForceConstants` holds them as `third`, (n, nS, nS, 3, 3, 3), with
  `cutoff_third` and `parameters_third`, and takes them as its fourth argument.
- `mdapy.lattice_dynamics.thermal_conductivity(constants, temperatures, *, mesh, sigma=None,
  symmetry=None)` gives the lattice thermal conductivity in the relaxation-time
  approximation from second and third order force constants, by three-phonon scattering
  with linear tetrahedra of every rotation of the crystal, or Gaussians of width `sigma`, on
  the irreducible wave vectors of a mesh. Its
  `ThermalConductivity` holds `kappa`, the `q` and `weights` of the irreducible wave
  vectors, and the `frequencies`, `group_velocities`, `gamma`, `lifetimes` and
  `heat_capacities` of their modes, the scattering computed in parallel in C++. See
  [Thermal conductivity](../properties/thermal-conductivity.md).
- `mdapy.lattice_dynamics.green_kubo(system, potential, temperature, ...)` gives the thermal
  conductivity from the heat flux of equilibrium molecular dynamics in LAMMPS by the
  Green–Kubo relation, with the centroid stress of each atom for many-body potentials;
  `green_kubo_from_flux` does it with a flux from any dynamics. Its `GreenKubo` holds the
  `temperature`, `volume`, the `times` of the correlation, the `running` integral,
  `kappa`, its `errors` from blocks and the `flux`. See
  [Green–Kubo conductivity](../properties/green-kubo.md).
- `Phonons.group_velocities(q, *, symmetry=None)` gives the group velocity of each mode in
  Å/ps, from the derivative of the dynamical matrix, with modes of equal frequency set
  apart along (1, 2, 3) and averaged over the rotations that keep the wave vector, as
  phonopy does.
- `Phonons.thermal_displacements(temperatures, *, mesh=20)` gives the mean products of the
  displacements of each atom along each pair of axes, with the zero point motion: the
  mean square displacements and the Debye–Waller factors.
- `Phonons.gruneisen(q, *, smaller, larger)` gives the mode Grüneisen parameters from the
  phonons of the crystal at a smaller and a larger volume, as phonopy does.
- `mdapy.lattice_dynamics.bond_stiffness(data, *, cutoff, degree=1)` fits springs along and
  across bonds, of stiffnesses polynomial in the length for each pair of elements in each
  shell, to the forces of displaced supercells of several crystals, after van de Walle and
  Ceder. Its `BondStiffness` holds the `pairs`, the `shells`, the `degree`, the
  `longitudinal` and `transverse` coefficients, the `lengths` of the bonds fitted and the
  `error`, and gives the `stiffness` of any bond and the `force_constants`, so the phonons
  and vibrational free energy, of any arrangement of the elements, such as a special
  quasirandom structure. See
  [Bond stiffness](../properties/bond-stiffness.md).
- A new example, [Lattice dynamics of solid argon](../examples/argon.md), follows argon from
  the forces of a few displaced supercells to its thermal conductivity: phonons, the files
  of phonopy, thermal displacements, Grüneisen parameters, springs along the bonds, third
  order force constants, and the conductivity of the phonons against that of molecular
  dynamics.
- `quasi_harmonic` and `thermal_elastic_constants` with the quasi-harmonic method raise
  `InvalidParameter` when a pair of atoms comes within `displacement` of the cutoff of the
  calculator between the volumes or the strained cells. The force constants of NEP and
  tabulated EAM jump there, and the results jumped with them: with a NEP model, C33 of hcp
  magnesium at 600 K came out 49 GPa at a strain of 2.5e-3 and 33 GPa at 5e-3, instead of
  54 GPa.

### Elastic constants

- Elastic constants along directions and in a polycrystal:
  `ElasticResult.young_modulus(direction=None, *, average="hill")` and
  `ElasticResult.linear_compressibility(direction)` along a direction or each of many,
  `ElasticResult.shear_modulus(average="hill", *, normal=None, direction=None)` on a plane
  along a direction, `ElasticResult.poisson_ratio(direction=None, transverse=None, *,
  average="hill")` for a stretch and a direction across it, the Young's modulus and the
  Poisson ratio of a polycrystal without directions, and
  `ElasticResult.universal_anisotropy()`. `plot.elastic_surface(result,
  quantity="young_modulus", *, ax=None, extreme=None, points=60, colormap="viridis")` draws
  a quantity along every direction as a surface in 3D, and `plot.elastic_section(result,
  quantity="young_modulus", normal=(0, 0, 1), *, ax=None, extreme=None, points=360,
  color=None, label=None)` along the directions of a plane. See
  [Elastic constants](../properties/elastic-constants.md#along-directions) and
  the example [Elastic anisotropy of copper and titanium](../examples/elastic-anisotropy.md).
- `md_elastic_constants(..., method="fluctuation")` gives the elastic constants from the
  fluctuations of the stress in one run at the mean box: the Born term, the
  fluctuations of the virial stress and the kinetic term, as stress-strain
  coefficients under the mean stress. For copper it agrees with the strains within
  their errors, with errors 1.5 to 25 times smaller at equal steps and independent
  of the size; for constants that relax strongly, as the shear of silicon, the
  strains stay better. See
  [From the fluctuations of the stress](../properties/md-elastic.md#from-the-fluctuations-of-the-stress).
- `md_elastic_constants` keeps the strained crystal at the temperature with a Langevin
  thermostat, whose noise the two runs of a component share; the Nosé–Hoover thermostat
  it had, being deterministic, did not bring all the vibrations back to the
  temperature after the strain: C11 and C12 of silicon with the Tersoff potential at
  300 K came out about 2 GPa, 2 %, too high, with errors four to six times larger. The
  constants are now symmetric, each entry off the diagonal the mean of its two
  estimates.
- `elastic_constants` relaxes the atoms under each strain until the forces left are
  10<sup>−4</sup> of those the strain makes, where that is below `max_force`: a fixed
  tolerance near those forces left the atoms half relaxed, most where they relax most.
  C44 of silicon with the Tersoff potential, 10.31 GPa, came out 10.20 GPa at the
  default strain of 10<sup>−3</sup> and 13.9 GPa at 10<sup>−4</sup>.

### Dislocations

- `DislocationAnalysis` is no longer experimental. Its page lists the
  [limits](../analysis/dislocations.md#limits), general grain boundaries
  first, and [where the results differ from OVITO](../analysis/dislocations.md#where-the-results-differ-from-ovito)
  and why. The stair-rods `1/6<310>` and `1/3<110>` of fcc have their own families, which
  were `other`.
- `DislocationResult.write(path)` writes the lines, the crystal clusters and the defect
  mesh of a dislocation analysis as a crystal analysis (CA) file of OVITO, which OVITO
  opens, and `mdapy.analysis.read_dislocations(path)` reads such files back, also those
  OVITO writes; see [CA files](../analysis/dislocations.md#ca-files).
- `DislocationAnalysis(..., core_atoms=True)` marks the atoms of the core of each
  dislocation line, the bad crystal its Burgers circuits enclose, as OVITO's option to
  mark the dislocation core atoms: `DislocationResult.core_atoms` holds the line of each
  atom, −1 for none, and is the column `dxa_core_atoms`. See
  [Core atoms](../analysis/dislocations.md#core-atoms).
- `DislocationAnalysis(..., low_ca_ratio=True)` finds the atoms of hcp of a low c/a,
  below some 1.15, stretched along their c axis to the ideal c/a, as OVITO's option of
  the name: a hot crystal is then hcp down to a c/a of some 0.75. See
  [Parameters](../analysis/dislocations.md#parameters).
- `DislocationResult.density` and `DislocationResult.densities()` give the length of
  the lines per volume of the box, in all and of each family of Burgers vectors. The
  page shows how to analyze some atoms only, such as one sublattice of an alloy, as
  OVITO's option to analyze the selected atoms does: see
  [Some atoms only](../analysis/dislocations.md#some-atoms-only).
- `DislocationLine.character()` gives the angle between a dislocation line and its
  Burgers vector at each point, 0° for screw and 90° for edge; see
  [Screw and edge](../analysis/dislocations.md#screw-and-edge).
- `DislocationAnalysis` and `SurfaceMesh` analyze every crystal: perfect fcc, hcp and
  diamond crystals from some 15 000 atoms on, built systems and hot crystals were refused
  at random, more often the larger they were, with a message to replicate the system. The
  tessellation under them left four atoms nearly on one sphere with an atom's Voronoi
  cell undecided; such atoms are now settled by their order, alike in every cell.
- `DislocationAnalysis`: a line traced in a sliver of crystal, such as the layer of
  crystal inside an extrinsic fault, gets its Burgers vector in the largest crystal
  cluster related to it, whose frame is fitted to many atoms; its spatial vector was off
  by up to 0.5 Å. Where one cluster holds two grains, the spatial Burgers vector of a
  line follows the lattice about it, not the mean orientation of the cluster; it was
  off by half the angle between the grains. Elsewhere the results are unchanged.
- `insert_dislocation` without `elastic`: an edge dislocation no longer leaves a fault
  from its core to the surface when a plane of atoms lies just below the plane of cut.
  The displacement lifted such atoms across the plane, and they were moved back as if
  they had been above it, as atomsk does; above and below are now where the atoms were.
- The normals of `DislocationResult.defect_mesh` point into the crystal, as the
  documentation says; the docstring said out of it.

### Sheets

- Sheets in the quasi-harmonic approximation, in elastic constants from molecular
  dynamics and under every barostat: `quasi_harmonic` of a sheet computes its phonons
  at several areas and returns a `SheetQuasiHarmonicResult`, with pressures in its
  plane in N/m: per atom its `area`, `gibbs_energy`, `entropy`, `area_modulus` in N/m,
  `thermal_expansion` of the area and `heat_capacity` at each temperature, and the
  `areas`, `energies` and `free_energies` of the phonons;
  `md_elastic_constants` of a sheet returns its `SheetElasticResult` in N/m, which
  gains `errors`; and `MolecularDynamics.run` changes a sheet in its plane with the
  barostats `"iso"`, `"aniso"` and `"tri"`, as with `"xy"`. See
  [Sheets](../properties/sheets.md).

### Other additions and changes

- `mdapy.fitting`, curves and surfaces through data: `Spline` and `GridSpline`, cubic
  splines along a line and on a grid, with derivatives, `Spline.integral` and the
  `BOUNDARIES` at their ends, periodic among them; `fit_polynomial` and `fit_surface`,
  least-squares polynomials of one and two variables, which give a `PolynomialFit` and a
  `SurfaceFit`; `fit_curve`, functions with parameters fitted by the Levenberg–Marquardt
  method into a `CurveFit`, from a `Model` (its `name`, `function`, parameters and
  `guess`) or a plain function, with the `MODELS` `exponential`,
  `stretched_exponential`, `gaussian`, `lorentzian`, `arrhenius` and `power_law`; and
  `fit_eos`, an `EquationOfState` of one of the `FORMS` Birch–Murnaghan, Vinet and
  Murnaghan, with its `energy` and `pressure` at any volume. Each fit gives its
  parameters with their errors and covariance, and each result can be made of given
  parameters, such as a polynomial of known coefficients. See
  [Interpolation](../analysis/fitting/interpolation.md),
  [Curve fitting](../analysis/fitting/curve-fitting.md) and
  [Equations of state](../analysis/fitting/equation-of-state.md).
- `mdapy.transform.orthogonal_cell(system, *, minimal=False, max_search=20, tolerance=1e-6)`
  puts a crystal in a box whose lattice vectors lie along x, y and z, as atomsk's
  orthogonal cell; see [Orthogonal cells](../structures/build/orthogonal-cell.md).
- `build_crystal` takes one `repeat` for every vector, as `replicate` does, and refuses
  `a` or `c` that are not numbers with `InvalidParameter`; text raised `TypeError`.
- `render(color=)` takes a component such as `"positions.z"` or an expression over the
  columns, as `color_coding` does, with its color bar in the legend.
- `write_png` writes RGB images too, as `write_movie` takes them.
- Reading a CIF file warns of partly occupied sites, whose atoms are all kept.
- `element_from_mass` recognizes Th, Pa and U, which have standard atomic weights.
- The example [A collision cascade in tungsten](../examples/radiation-cascade.md): a
  primary knock-on atom of 2 keV, a time step that adapts, a border kept at 300 K, and the
  Frenkel pairs over time; it holds the few lines of 1.x's `set_pka`.
- `PolyhedralTemplateMatching` without a neighbor list finds the 18 nearest neighbors of
  each atom as it needs them, rather than in a list first: 2 048 000 atoms of fcc copper
  take 293 MB beyond the system rather than 752 MB, in the same time, and its progress
  counts once from start to end.

### Fixes

- `melting_point` takes a run as the answer only when the mean temperatures of its last two
  stretches of coexistence agree, within `tolerance` or twice their statistical error, besides
  the drift within the last. Before, one stretch could pass while the temperature still rose:
  for copper from guesses of 1000, 1327 and 1700 K the answers spread by 4 to 17 K, now by 1
  to 7 K. `error` is the statistical error of one run, smaller than that spread.
- `CommonNeighborAnalysis` with adaptive cutoffs takes OVITO's factor 1.207 for bcc, so
  that hot bcc atoms at the edge of the cutoff get OVITO's structure; it took
  (1 + √2)/2.
- `SurfaceMesh` gives an atom on two sheets of the surface a vertex on each, and smooths
  each vertex over the faces about it, as OVITO: the smoothed area of porous solids is
  OVITO's; it was larger by up to a fifth.
- `Predictions.rmse()` and `Predictions.table()` average the errors of a virial over its
  six independent components, as GPUMD; the shear components counted twice.
- `EntropyFingerprint` counts every neighbor within the cutoff: those farther than about
  40 `sigma`, beyond 7.9 Å with the default `sigma=0.2`, added nothing before, as their
  Gaussians underflowed.
- `Box.minimum_image` gives the shortest vector in boxes of any tilt; with tilts beyond
  half a box length it could give a longer image.
- `PolyhedralTemplateMatching` finds the same structures in any unit of length; in metres
  or in units a billion times larger than Å most structures were lost.
- `read_trajectory(..., topology=)` keeps the periodicity a frame's file tells (LAMMPS
  dumps, extended XYZ, MDAPY files), as a LAMMPS data file cannot tell its boundaries: a
  slab read with its dumps stays a slab. Before, the frames were periodic as the
  topology, as in OVITO.
- `random_alloy`, `sqs_alloy` and `substitute` give the atoms they change the mass of
  their element, and keep types only where each element keeps one, so that a LAMMPS data
  file written after them tells the elements apart; it gave every atom the old type.
  `add_interstitials` gives the atoms it adds the mass and type of their element, and
  zero charges and velocities, rather than those of the first atom, and keeps the
  topology.
- `replicate` without image flags joins a bond, angle, dihedral or improper across a
  periodic boundary to the next copy, as LAMMPS `replicate ... bond/periodic`; it kept it
  in one copy, across the box.
- `write` of a LAMMPS data file is by default in the units the file was read in, as
  for its atom style; a file in real units with coefficients could not be written back
  without `units="real"`.
- `System.with_box` given lattice vectors keeps the origin and the periodicity of the
  box; it made the box periodic at the origin, so a slab became periodic.
- `MolecularDynamics` gives the time LAMMPS has run in `thermo` and in the info of frames,
  also after the time step changed, as with `fix dt/reset`; it gave the steps times the
  first time step.
- `combine` fills a column of arrays of more than one dimension, such as the
  `atomic_virials` a relaxation leaves, with zeros of their shape for the atoms of the other
  system; it raised a polars error.
- `combine` gives the atoms of a system without masses or types those of their
  elements, and numbers the atoms of a system without ids from 1; it gave zero masses,
  which were refused, and id 0.
- `add_graphene` takes a polycrystal with more columns than `build_polycrystal` gives,
  such as velocities, types or masses, and gives the carbon atoms those of
  `combine`; it raised `ColumnNotFoundError`.
- `create_bonds` makes one bond per pair of atoms in a small box, where several images
  of a pair are close.
- `from_ase` takes atoms without a cell, such as a molecule, and with cell vectors of
  zero along open directions, such as a slab without vacuum; `to_ase_calculator` gives
  them energies and forces, without stress.
- `StructureFactor` of the direct method refuses more than 10<sup>8</sup> wave vectors, which
  take 1.6 GB, rather than 10<sup>9</sup>, which took 16 GB.
- `RadialDistributionFunction` and `StructureFactor` keep at most 64 partial results in
  memory; with many elements and bins they took gigabytes.
- `RingStatistics` stops at once when cancelled, also inside the search from one atom, which for large rings in a dense network takes minutes: rings up to 14 in a random network of coordination 13 stopped after 128 s, now after 0.3 s.
- `render` refuses an `outline_width` above 100 pixels, which took minutes.
- `check_frames` finds an atom too close to its own periodic images in a frame of one
  atom.
- `io.write` writes beside the file and puts the new one in its place when complete: a
  write that fails leaves a file already there as it was; it removed it before.
- `Box.wrap` raises `InvalidParameter` for atoms so many boxes away that their image
  flags do not fit in int64; it gave wrong flags.
- Conditions such as `"element == 'cu'"` refuse texts that are not chemical symbols;
  they selected nothing. `System` names such symbols when it refuses them.
- `set_num_threads` takes NumPy integers; `atomic_numbers("Cu")` says to pass a sequence
  rather than complaining of the symbol `u`; `Topology` refuses atom indices that are
  not whole numbers, which it truncated; `Box.from_lengths_angles` refuses angles
  outside 0 to 180 degrees, which gave a mirrored box; `Box` says when its volume is
  beyond float64, which it called linearly dependent vectors.
- `plot.panel_label` labels axes in 3D too; it raised `TypeError` there.
- The progress of `EAM` and `NEP` counts once from start to end over their passes; it
  started again at each pass.

## 2.0.0

MDAPY 2.0, written anew, in its first stable release: from here on
[Compatibility](compatibility.md) holds, and code written for 2.0.0 keeps working, with the
same results, in every later 2.x release. What 2.0 holds is in the notes of 2.0.0a1 below
and of each release after it; [From MDAPY 1.x](../getting-started/from-1x.md) gives the
way from 1.x. The API is that of 2.0.0rc1, with the options of `plot.style` below.
Since then:

- `pip install mdapy` installs 2.0, without `--pre`; `pip install "mdapy<2"` keeps 1.x.
- [Installation](../getting-started/installation.md) names the systems officially
  supported, those with built packages on PyPI; on others, such as macOS on an Intel
  processor, MDAPY built from source should work, untested.
- `plot.style(*, font_size=None, line_width=None, colors=None, settings=None)` changes
  the size of the text, the width of the lines and the colors they take in turn without
  matplotlib's names, and takes any other setting of matplotlib by its name;
  [Figures with MDAPY](../examples/plotting.md) shows how.
- A fix of one's own, added with `MolecularDynamics.command`, works in `run` as in one
  run of LAMMPS: the setup of `run` now knows where the run ends, and a `fix deform`
  stretched nothing before, as fixes that plan the whole run at their setup planned
  one of 0 steps. [Molecular dynamics through LAMMPS](../examples/molecular-dynamics.md)
  stretches copper in this way.
- The documentation has versions: `latest`, the newest release, which readers see by
  default, each release by its minor version, and `dev`, the code of master. A menu at
  the top switches between them; links without a version, as before, go to `latest`.
- Extended XYZ files with both `force` and `forces`, as when one program adds its own
  to a file of another, are read: a property named as its column, here `forces`,
  gives it, and `force` keeps its name; they gave an error before. The same holds
  for `charge` beside `initial_charges`.
- A LAMMPS dump of several frames written from elements, without a `type` column or
  `elements=`, gives each element one type in every frame, in the order the elements
  first appear; the types followed the order of the atoms of each frame, so an
  element could change its type between frames.
- Pictures of large systems seen from far away have no rings: the intersections of the
  rays with atoms and bonds keep their digits however far the camera is, and the rays of
  shadows and occlusion leave a surface by more the farther it is from the camera. The
  rings showed on the GPU above some hundred Å from the eye, more faintly on the
  processor.

## 2.0.0rc1

The release candidate of MDAPY 2.0: its API is that of 2.0.0, and a test keeps it.
Until 2.0.0 only fixes follow.

- [Compatibility](compatibility.md) says what 2.x promises from 2.0.0 on: code that works
  keeps working, the API changes only with 3.0, a replaced name warns before it goes, and
  a result changes only to fix a bug, named here.
- Built packages for Linux on ARM (aarch64), tested like the others.
- Python 3.15 is tested and supported.
- The documentation is published from the tag of each release, so that it describes the
  version `pip` installs.
- `CITATION.cff` gives GitHub's "Cite this repository" the paper to cite.
- [Papers citing MDAPY](citations.md), by year.
- [From MDAPY 1.x](../getting-started/from-1x.md) gives the 2.0 way of each common 1.x
  call.
- The API of 2.0.0 is fixed, and a test keeps it: a name that goes away or a parameter
  that changes fails it, and so does an addition these notes do not name. Before that, one
  name for each concept and options given by name only. From 2.0.0b1:
    - `cutoff` for every cutoff radius: `RadialDistributionFunction(cutoff)` and
      `StructureFactor(..., cutoff=)` (were `r_max`), `SOAP(species, cutoff)` (was
      `r_cut`); `SOAP.reach` is the reach of its neighbors (was `SOAP.cutoff`).
    - `BondLengthDistribution(cutoff=None, bins=100)` in the order of
      `BondAngleDistribution`; `BondLengthResult.bond_lengths` (was `lengths`).
    - `sizes` of `GrainResult` and `CrystalClusters` (were `size`), as of the other
      results; `TimeAverageResult.num_frames` and `thermal_phonons(..., num_frames=)`
      (were `frames`); `MolecularDynamics.run(..., save_every=)` (was `frames`), as
      `minimize`.
    - `atom_colors(..., colormap=)` (was `colormap_name`), `atom_radii(system, kind=)`
      (was `radius`), `GrainResult.atom_colors(*, ungrouped=)` (was `none`).
    - `melting_point(..., num_atoms=)` and `check_calculator(..., num_atoms=)` (were
      `atoms`), `principal_components(points, count=)` (was `n`),
      `read_gpumd(directory)` (was `folder`), `EAM.average(fractions)` (was
      `concentrations`), as `random_alloy`; `SpatialBinning(column, bins)` (was
      `property`), as `Histogram`.
    - Given by name only: `scale_positions` of `System.with_box`, `seed` of
      `random_rotations`, `partial` and `core` of `Dislocation`, the options of
      `color_coding` and of `SOAP`, `atoms` of `CoordinationPolyhedra.compute` and of
      `trajectory_lines`, `by` of `Predictions.worst`, `tolerance` and `candidates` of
      `element_from_mass`, `name` of `freeze`, `mesh` of `Phonons.thermal`, `formats` of
      `plot.save`.
    - One path for each name: `mdapy.NeighborList` (no longer in `mdapy.neighbor`);
      `mdapy.core` holds `LammpsBox` and `Result` only, the others are at the top level.
- Plain XYZ files read: a comment line without `=` is free text, kept as
  `info["comment"]`, and each atom line then holds an element symbol and x, y, z.
- Every NaN is written as `nan` in text files; some systems wrote `-nan(ind)` or
  `nan(snan)`, which no reader takes back.
- An atom count too large for 64 bits in a damaged header gives a FileFormatError.
- Damaged files of every format are tested to give an error of MDAPY, and the text
  kernels are fuzzed in CI.

## 2.0.0b1

The beta of MDAPY 2.0: every feature planned for 2.0 is in, and until 2.0.0 only
documentation and bug fixes follow.

- `render` puts its legend in a column of its own at the left of the picture and frames
  the scene beside it, so that the legend never covers the atoms or the box. See
  [Rendering](../analysis/visualization/rendering.md).
- `render(line_color=...)` takes a color for each line, such as one for each atom whose
  path `trajectory_lines` gives.
- The ninth of `LABEL_COLORS` is brown: it was the orange of the first.
- Tests run with the lowest NumPy and polars that MDAPY accepts, and every week with their
  newest releases, the nightly wheels of NumPy and the pre-releases of polars.
- `render` and `Scene.render` no longer take `aperture` and `focal_distance`: the depth of
  field they gave only blurred a picture, and was easily set wrong.

Documentation:

- The README shows the examples as a gallery of pictures, each linked to its page.
- [Polyhedral template matching](../analysis/ptm.md) shows every structure and
  every chemical ordering it knows, the RMSD and orientations;
  [Voronoi analysis](../analysis/voronoi.md) draws cells as voro++ does;
  [Space group](../analysis/space-group.md) explains the point group with its
  axes and stereograms; [Slip systems](../structures/build/slip-systems.md) has the
  pyramidal systems of hcp; [Frozen values](../analysis/freeze.md) follows the
  atoms of a crystal into its melt.
- The pictures of stacking faults at finite temperature, of phonons at finite temperature
  and of phase diagrams come with the code that draws them, and every picture with a
  legend has it beside the scene.
- [The CrCoNi example](../examples/crconi.md) compares the elastic constants of molecular
  dynamics, run with `pair_style nep/kk` on a GPU, with the quasi-harmonic ones and the
  moduli of both with measurements.
- [Special quasirandom structures](../structures/build/sqs.md) plot their Warren–Cowley
  parameters shell by shell against those of a random alloy.
- The [performance](../performance/comparison.md) pages show for each case how many times
  faster MDAPY is at every size, the largest gains on top. The analyses are measured again
  with 2.0.0b1, Steinhardt parameters over Voronoi faces now at 2 million atoms too; the
  dislocation analysis, still experimental, is left out.
- [Reporting a problem](reporting.md) says which form of an issue to choose.

## 2.0.0a2

- `find_overlapping` and `build_polycrystal` delete as few atoms as they can: the atoms that
  overlap the fewest are kept first. `find_overlapping` used to delete the later atom of every
  pair, also when the earlier one was deleted too. See
  [Overlapping atoms](../structures/overlapping.md).
- `build_polycrystal` keeps molecules whole when the unit has a `molecule` column: a molecule
  belongs to the grain of its center, those too close go whole, and the topology is kept. It
  also keeps the other columns of the unit, such as charges. `find_overlapping` has an option
  `molecules`. See [A molecular polycrystal](../examples/molecular-polycrystal.md).
- `plot.warren_cowley` draws the Warren–Cowley parameters as a matrix with its values written
  in, as MDAPY 1.x did. See [Warren–Cowley parameters](../analysis/warren-cowley.md).
- `build_polycrystal` places only the atoms of each grain, on all threads, and gives the same
  atoms in the same order as before: 2 million atoms of copper in 20 grains, with `min_distance`
  0.01 Å, take 0.017 s instead of 1.9 s on 10 threads, and the process peaks at 182 MB instead
  of 1043 MB. See [Building structures](../performance/builders.md).
- `build_crystal` runs on all threads and gives the same atoms in the same order: nearly 10
  million atoms of copper take 0.017 s instead of 0.25 s on 10 threads, and the build takes
  300 MB instead of 750 MB.
- `Box.wrap` runs on all threads.
- Gzipped files are written on all threads, as one stream of blocks that every program reads,
  no larger than before: a LAMMPS dump of 2 million atoms takes 0.7 s instead of 4.4 s on 10
  threads. Use `.gz` to compress: the other formats compress on one thread. See
  [Compressed files](../structures/io.md#compressed-files).
- LAMMPS data files are read and written about as fast as dumps: their atoms are no longer
  sorted to check their IDs, and what depends on the type is found once for each type. On 40
  threads, 10 million atoms take 0.15 s instead of 0.62 s to read and 0.35 s instead of 0.52 s
  to write.
- Text files are written and read faster, with less memory and the same text and values: on
  10 threads, a LAMMPS dump of 10 million atoms and 5 columns takes 0.11 s instead of 0.30 s to
  write and 0.12 s instead of 0.37 s to read. A file on disk takes the text straight from the
  threads that format it, while they format the next part, and the lines of a file are found on
  all threads.

Documentation:

- Examples of [a gradient polycrystal](../examples/gradient-polycrystals.md) and of
  [a polycrystal of graphene](../examples/graphene-polycrystal.md).
- Issue forms for a bug, a feature request, performance, the documentation and a question, a
  template for pull requests, and the rules for them in
  [Contributing](contributing.md): an issue first, and a contribution is licensed under the
  Mozilla Public License 2.0.
- [Installation](../getting-started/installation.md#an-old-linux) says what an old Linux needs,
  and `show_versions` prints the glibc in use on Linux.

Continuous integration:

- A change of the documentation alone runs only ruff and the examples of the documentation,
  and does not stop a run of the tests of the code. A new workflow builds the documentation
  and publishes it to GitHub Pages.
- The coverage runs in parallel, and its report goes to Codecov.
- Direct3D 12 and Vulkan run their tests of pictures on drivers on the processor, asked for
  with `MDAPY_SOFTWARE_GPU`, as the runners of Windows and Linux have no GPU.
- The benchmarks predict at least the memory of the positions for more atoms.

## 2.0.0a1

MDAPY 2.0 is a complete rewrite and is not compatible with MDAPY 1.x. The name
is written MDAPY, with `mdapy` for the package, the imports and the commands,
and it has a new logo.

The top level of `mdapy` holds the foundations: `System`, `Box`, `Topology`,
`NeighborList`, the threads, the versions and the modules. Everything else comes from its
module, as `mdapy.io.read` or `from mdapy.build import build_crystal`.

Columns of results are named by their method and options, as `cna_structure`, `ptm_rmsd`
or `q6_average_voronoi`, so that several analyses stay side by side;
`with_columns(near=result)` gives a prefix, and two values for a column in one call are an
error.

### Structures

- `mdapy.System`: one atomic configuration with a polars table of per-atom
  properties, a box, global information and an optional topology. Systems
  are immutable: `with_*` methods return new systems that share the columns
  they do not change and check only the ones they do; arrays given to a
  system are copied, its table is handed out as a copy, it takes no new
  attributes, and `copy.deepcopy` returns the system itself; systems, boxes,
  topologies and triangle meshes pickle, for other processes. Every column,
  the positions too, is read by name and changed with `with_columns`; the
  positions are an (N, 3) array column read without copying,
  `system["positions"]`. A summary of a few lines
  shows the atoms, the box, the columns, the global information and the
  topology. `select`, `drop` and `rename` choose, remove and rename
  columns as polars does, and `with_info({})` clears the global
  information. See [Systems](../structures/system.md) and
  [Changing a system](../structures/changing.md).
- `System.filter`, `System.gather` and `System.sort` keep atoms by a
  condition, take them by index and order them, as polars does with rows.
  Conditions are Python expressions over the columns, such as
  `"positions.x**2 + positions.y**2 < 25 and element == 'Cu'"`, with the
  components of array columns by name or index, comparisons, logic,
  membership, arithmetic and common functions; keywords, masks and polars
  expressions work too. `System.where` gives the atoms of the same
  conditions as a boolean mask. `system["positions.z"]` gives the values of a
  column, a component or such an expression as a read-only NumPy array,
  without a copy for columns and components. See
  [Selecting and ordering atoms](../structures/selecting.md).
- `mdapy.Topology`: bonds, angles, dihedrals and impropers with types and
  labels, kept consistent when atoms are selected or reordered. See
  [Topology](../structures/topology.md).
- `mdapy.Box`: immutable simulation box with lattice vectors, origin and
  periodicity; fractional coordinates, wrapping with image flags, exact
  minimum images, and conversion to LAMMPS restricted triclinic form. See
  [Simulation box](../structures/box.md).

### Reading and writing

- `mdapy.io.read` and `mdapy.io.write` read one frame and write one or more
  frames, finding the format from the file name. Files compressed with gzip,
  bzip2, xz or zstd (Python 3.14) are read and written transparently.
  `mdapy.io.formats` and `mdapy.io.detect_format` list and identify formats. See
  [Reading and writing files](../structures/io.md).
- Extended XYZ with the conventions of ASE and GPUMD: velocities from `vel`
  (Å/fs) or ASE `momenta`, stress in GPa, any per-atom column and any global
  value, written so that they read back unchanged. See
  [Extended XYZ](../reference/formats/extxyz.md).
- LAMMPS data files of the atom styles atomic, charge, bond, angle, molecular
  and full, following LAMMPS stable_30Sep2026: type labels, masses with
  element guessing, bonds to impropers as the topology, force-field
  coefficients kept unchanged, image flags, velocities, metal and real units,
  and restricted and general triclinic boxes. See
  [LAMMPS data](../reference/formats/lammps-data.md).
- LAMMPS text dumps of the atom and custom styles, with any number of frames:
  units and time items, orthogonal, triclinic and general triclinic boxes,
  scaled and unwrapped coordinates, elements and type labels, and every other
  column, array columns such as `c_stress[1]` to `c_stress[6]` kept together.
  See [LAMMPS dump](../reference/formats/lammps-dump.md).
- VASP POSCAR and CONTCAR: scaling factors, POTCAR labels, selective
  dynamics as the `movable` column, Direct and Cartesian coordinates, and the
  velocity block of a CONTCAR. See [VASP POSCAR](../reference/formats/poscar.md).
- The MDAPY file format `.mdapy`: a ZIP archive of Parquet tables that keeps
  every column with its type, the box, the information and the topology of
  each frame, a table of frames with typed columns of the information, and
  recovery of files whose writing stopped early. See
  [MDAPY files](../reference/formats/mdapy.md).
- `mdapy.io.read_trajectory` opens the frames of any file lazily: frames are
  found and read when used, slices share the open file, and iteration starts
  at once; also the frames of several files, given as a pattern such as
  `dump.*.lammpstrj` or a list, each in the format of its name, and frames that
  move the atoms of a
  topology read from a data file, matched by id, with its bonds, charges
  and molecules, as OVITO's load trajectory; `Trajectory.map` gives the
  frames through a function, each computed when it is used, for the
  analyses of trajectories. See [Trajectories](../structures/trajectory.md). `Trajectory.file_of` gives the file that holds a frame.
- Reading CIF files, crystals expanded by their symmetry operations as
  pymatgen, ASE and OVITO read them, and PDB files, with atom names,
  residues, models as frames and the bonds of `CONECT`; VASP OUTCAR
  files, one frame per ionic step with the forces, the free energy TOTEN,
  the virial and whether the step converged, as ASE reads them. See
  [CIF](../reference/formats/cif.md), [PDB](../reference/formats/pdb.md) and
  [VASP OUTCAR](../reference/formats/outcar.md).
- Damaged files give a `FileFormatError` in every format: bytes that are not
  text, a `.mdapy` file cut or changed anywhere, a file without atoms that read
  as an empty system before.

### Neighbor search

- `mdapy.NeighborList.build(system, cutoff)` and
  `NeighborList.build(system, num_neighbors=k)`: every pair within a cutoff,
  or the k nearest neighbors of each atom, in any box, with periodic images
  enumerated so that small boxes work, in CSR form with int8 image shifts
  (15 bytes per pair); `within` and `sorted` derive lists without a new
  search. Distances are computed by one formula in both, nearest neighbors are
  ordered exactly with ties by atom and image, and results are the same for
  any number of threads. A k-d tree finds nearest neighbors in clusters and
  slabs as fast as in crystals. A list serves every system with the same
  positions in the same box (`fits`), so it outlives `with_columns`. A system
  whose atoms fill a tiny part of the space they span, which would take hours,
  is refused with an error.
  See [Neighbor lists](../structures/neighbor.md).
- `mdapy.neighbor.expand_selection`: a selection grown by the atoms within a
  cutoff, the nearest neighbors or the bonded atoms of the selected ones,
  step by step, as OVITO's expand selection. See
  [Expanding a selection](../structures/expand-selection.md).
- `mdapy.neighbor.find_overlapping`: the atoms closer than a distance to
  another, the later atom of each such pair so that deleting them leaves
  none that close, or all of them, as OVITO's find overlapping particles.
  See [Overlapping atoms](../structures/overlapping.md).
- Analyses given a list read it where it is, without a copy: those of the
  k nearest neighbors put the k nearest pairs of each atom first in the
  list itself, once, in parallel; those within a cutoff read the pairs
  closer than theirs and stop at the first sorted pair beyond it. One list
  within 5 Å serves every structure analysis of a metal; threads may share
  a list. A list keeps 15 bytes per pair: `i` and `vectors` are computed
  when asked for. See
  [Sharing neighbor lists](../examples/neighbor-lists.md).
- Atoms far apart, up to 1e9 box lengths: a search along a direction without
  periods puts its cells over the body of the atoms, so that an atom that flew
  off leaves the others as fast as before (0.03 s, not 12 s, for 200 000 atoms),
  and the number of cells no longer overflows, which could crash the process.
- A list of Voronoi neighbors finds its distances in parallel and, in a
  periodic box, keeps the arrays of the cells without a copy: Steinhardt
  parameters over Voronoi faces take a quarter less time and 40 % less memory.

### Calculators

- `mdapy.calculators.Calculator`, the interface of every calculator, and
  `CalculatorResult` with energies, forces, virials and stress.
  `mdapy.calculators.testing.check_calculator` tests any implementation. See
  [Calculators](../simulation/potentials/calculators.md).
- `mdapy.calculators.EAM` for potentials in the LAMMPS eam/alloy format,
  agreeing with LAMMPS.
- `mdapy.calculators.NEP` for neuroevolution potentials (nep4 and nep4_zbl
  files of GPUMD) with every form of ZBL and per-element cutoffs, agreeing
  with NEP_CPU in double precision; `NEP.descriptors` gives the descriptors.
- `EAM.write` writes potentials in the LAMMPS eam/alloy format;
  `EAM.zhou` builds the potentials of Zhou, Johnson and Wadley for 17
  elements, as the LAMMPS database tool tabulates them; `EAM.average` gives
  the average-atom potential of a random alloy.
- `mdapy.calculators.LAMMPS` makes any interaction of LAMMPS a calculator,
  through the LAMMPS Python module.
- `mdapy.calculators.VASP` runs VASP for each calculation with a command,
  as in the job script of a cluster: it writes the inputs, keeps the wave
  functions between calls and reads the OUTCAR. `CalculationFailed` reports
  a run that stopped. See [VASP](../simulation/potentials/vasp.md).

### Simulation

- `mdapy.simulation.minimize`: FIRE 2.0 minimization of the positions, step
  for step as LAMMPS `min_style fire`, and optionally of the box
  (`cell="isotropic"`, `"axes"` or `"full"`, at a `pressure`) to the minimum
  of LAMMPS `fix box/relax`; keeps a frame every `save_every` steps when
  asked, with the virial and the stress of each. Its steps use no BLAS, whose
  threads took the cores from the kernels under OpenBLAS (0.5 s against 3.5 s
  for 4000 atoms on 16 threads). See
  [Energy minimization](../simulation/minimize.md).
- `mdapy.simulation.free_energy`: the free energy of solids and liquids per atom from
  molecular dynamics in LAMMPS, by switching to springs or to the Uhlenbeck-Ford model
  and following the enthalpy to other temperatures; `crossing` gives where two phases
  meet. See [Free energy](../properties/free-energy.md).
- `mdapy.simulation.melting_point`: the melting point from a first guess, by the
  two-phase method. `MolecularDynamics.run` takes the ensemble `"nph"`. See
  [Melting point](../properties/melting-point.md).
- `mdapy.simulation.binary_phase_diagram` and `plot.phase_diagram`: the phase diagram
  of two elements from the free energies of their phases. See
  [Phase diagrams](../properties/phase-diagram.md).
- `mdapy.simulation.pressure_temperature_diagram` and `plot.pressure_temperature`: the
  phase diagram of one element against pressure and temperature, from the free energies of
  its phases at each pressure. See
  [Pressure-temperature diagrams](../properties/pressure-temperature.md).
- `mdapy.simulation.stacking_fault_free_energy`: the free energy of a stacking fault at
  each temperature, from two crystals in one box. See
  [Stacking faults at finite temperature](../properties/stacking-fault-temperature.md).
- `slip`: an atom outside the box moves as its image in the box does; a layer of a
  relaxed crystal at the bottom of the box was split by rounding, and gave a stacking
  fault energy far too large.
- `mdapy.lattice_dynamics.elastic_constants`: the (6, 6) elastic constants
  from the stress under small strains, with relaxed positions, and Voigt,
  Reuss and Hill moduli. See [Elastic constants](../properties/elastic-constants.md).
- `mdapy.lattice_dynamics.phonons`: harmonic phonons from the forces on
  displaced atoms with any calculator, the force constants made symmetric
  and free of translations; frequencies and polarization vectors at any
  wave vector, band structures along standard or given paths, densities of
  states by the tetrahedron method or Gaussians, projected on the atoms,
  and the free energy, energy, entropy and heat capacity of the vibrations;
  the same dynamical matrix as LAMMPS. `primitive_cell` finds the smallest
  cell of a crystal; supercells as integer matrices, by default the one
  nearest a cube; standard paths of any crystal with seekpath, and
  branches followed through crossings; imaginary frequencies in the density
  of states; band structures written and read as phonopy's band.dat;
  `plot.band_structure` and `plot.phonon_dos`. `units.PLANCK`.
  See [Phonons](../properties/phonons.md).
- `mdapy.lattice_dynamics.quasi_harmonic`: the quasi-harmonic
  approximation from phonons at several volumes: the equilibrium volume,
  Gibbs energy, entropy, bulk modulus, thermal expansion and heat capacity
  at constant pressure against temperature, at any pressure, the shape of
  the box relaxed at each volume. See
  [Quasi-harmonic approximation](../properties/quasi-harmonic.md).
- `mdapy.lattice_dynamics.thermal_elastic_constants`: isothermal and
  adiabatic elastic constants at finite temperature, quasi-harmonic or
  quasi-static. See [Elastic constants at finite temperature](../properties/thermal-elastic.md).
- Sheets: a box periodic along two vectors in the x-y plane makes a system a
  two-dimensional material. `elastic_constants` gives its constants in N/m as a
  `SheetElasticResult`, with Young's, shear and area moduli and Poisson's
  ratios; `phonons` takes supercells and meshes in the plane and band paths
  through it; `primitive_cell` takes it too; `MolecularDynamics.run` controls the
  pressure in the plane with `barostat="xy"`, and runs a flat sheet, which LAMMPS
  refused when its height shrank to nothing. See [Sheets](../properties/sheets.md).
- `mdapy.lattice_dynamics.thermal_phonons` and `phonons_from_frames`: phonons at a
  temperature, from the forces on atoms in molecular dynamics, by the force
  constants that best give them. See
  [Phonons at finite temperature](../properties/thermal-phonons.md).
- `mdapy.lattice_dynamics.md_elastic_constants`: isothermal elastic
  constants at a temperature from the mean stress of molecular dynamics in
  LAMMPS under small strains, with standard errors from block averages. See
  [Elastic constants from molecular dynamics](../properties/md-elastic.md).
- Symmetry with spglib (optional, the extra `symmetry`): `phonons`,
  `quasi_harmonic`, `elastic_constants` and `thermal_elastic_constants`
  skip the displacements and strains that the symmetry of the crystal
  relates to others, by default whenever spglib is installed: one
  computation of forces instead of 6 for the primitive cell of fcc, 12 of
  the 73 strains of the elastic constants of a cubic crystal at finite
  temperature. The elastic constants take the rotations alone, in
  milliseconds also for cells of hundreds of atoms. See
  [Space group](../analysis/space-group.md).
- `mdapy.simulation.MolecularDynamics`: molecular dynamics in LAMMPS with
  the interaction of a LAMMPS calculator: random velocities, runs at
  constant energy, temperature or pressure with ramps, the thermodynamic
  state as a polars table, frames and the final system back in the
  orientation of the box, any LAMMPS command in between; the same
  trajectory as the same LAMMPS input. See
  [Molecular dynamics](../simulation/running.md).

- `mdapy.simulation.vacancy_formation_energy`, `surface_energy` and
  `stacking_fault_energy` (the generalized stacking fault energy, relaxed
  along the normal), agreeing with LAMMPS; `minimize` keeps atoms still
  along the directions where a `movable` column is False. See
  [Defect energies](../properties/defect-energies.md).

### Analyses

- Analyses are classes whose `compute(system)` returns an immutable result;
  `System.with_columns(result)` adds its per-atom values. See
  [Analyses](../analysis/index.md).
- Structure identification in `mdapy.identify`:
  [`CommonNeighborAnalysis`](../analysis/cna.md), adaptive or with a fixed
  cutoff, and [`AcklandJonesAnalysis`](../analysis/ackland-jones.md), agreeing
  atom by atom with LAMMPS, for fcc, hcp, bcc and icosahedral atoms;
  [`DiamondStructure`](../analysis/diamond.md) for cubic and hexagonal
  diamond and their first and second neighbors, as OVITO;
  [`ChillPlus`](../analysis/chill-plus.md) for ice, hydrates and
  liquid water; and the [centro-symmetry](../analysis/csp.md) and
  [common neighbor](../analysis/cnp.md) parameters.
- [`ChemicalSpecies`](../analysis/species.md): molecules and their Hill
  formulas by the bond rule of Jmol (covalent radii, the default) or of VMD
  and OVITO (van der Waals radii), radii given by hand or bond lengths per
  pair of elements, and the number of each along a trajectory; the same
  molecules as ASE and as OVITO. `mdapy.elements` has the covalent
  and van der Waals radii, which pictures now read from it.
- [`SpaceGroup`](../analysis/space-group.md): the space group of a
  crystal, its symmetry operations and equivalent atoms, with spglib, for
  cells of up to 2000 atoms.
- [`PolyhedralTemplateMatching`](../analysis/ptm.md): the structure,
  orientation, elastic deformation and chemical ordering of each atom, for
  nine structures, implemented by MDAPY itself; the same as OVITO atom by
  atom.
- [`PlanarFaults`](../analysis/planar-faults.md): intrinsic and multilayer
  stacking faults and coherent twin boundaries of fcc crystals from the
  hcp-like atoms of polyhedral template matching, and their areas; the same
  as OVITO's Identify fcc planar faults atom by atom; optionally extrinsic
  stacking faults too.
- [`GrainSegmentation`](../analysis/grain-segmentation.md): the grains of a
  polycrystal from the lattice orientations of polyhedral template
  matching, by node pair sampling with an automatic threshold or along a
  minimum spanning tree, with stacking faults and twin boundaries joined to
  the grains around them and orphan atoms adopted; the grain of each atom,
  and the size, structure, mean orientation, center of mass and radii of
  each grain, the same as OVITO's Grain segmentation atom by atom.
- Distributions and order parameters in `mdapy.analysis`, agreeing with
  OVITO where it has them: the
  [`RadialDistributionFunction`](../analysis/rdf.md) and its partial
  functions; [`CoordinationNumber`](../analysis/coordination.md) with
  cutoffs per pair of elements; the
  [`StructureFactor`](../analysis/structure-factor.md), exact over the wave
  vectors of the box or by the Debye method, with Faber–Ziman partial
  factors; the [`SpatialCorrelation`](../analysis/spatial-correlation.md)
  function of two properties of the atoms, by fast Fourier transforms on a
  grid and by a direct sum over neighbors, the same as OVITO's spatial
  correlation function; the [`BondAngleDistribution`](../analysis/bond-angles.md) for
  each triplet of elements; the [`BondLengthDistribution`](../analysis/bond-lengths.md)
  of the bonds of a topology, in total and for each pair of elements; [`RingStatistics`](../analysis/rings.md), the
  shortest-path rings of a network of bonds up to 36 atoms, without the
  paths around the periodic box, drawn as polygons;
  [`WarrenCowley`](../analysis/warren-cowley.md)
  short-range order, over shells of neighbors by distance or by number; [`SteinhardtParameters`](../analysis/steinhardt.md) up
  to degree 20, optionally averaged, and with `solid=True` the solid-like
  bonds and atoms of ten Wolde, Ruiz-Montero and Frenkel, as freud's
  `SolidLiquid` (MDAPY 1.x `identify_liquid`); the
  [`EntropyFingerprint`](../analysis/entropy.md); and the
  [`VoronoiAnalysis`](../analysis/voronoi.md), computed by MDAPY's own code,
  with the volumes and coordination of the cells and, when asked for, their
  faces and Voronoi indices (`faces=True`), which otherwise are not kept,
  the face and edge thresholds of OVITO, boxes that are not periodic, and
  the shapes of the cells as polyhedra; `NeighborList.build(system,
  voronoi=True)` for the atoms that share a face, and Steinhardt parameters
  over them, optionally weighted by the face areas.
- Dynamics in `mdapy.analysis`: the
  [`MeanSquaredDisplacement`](../analysis/msd.md) of a trajectory, over
  every time origin or from the first frame, agreeing with LAMMPS and OVITO;
  the [`LindemannIndex`](../analysis/lindemann.md) of each atom and of the
  frames so far; both match the atoms of the frames by their ids and
  follow them through the periodic boundaries by their image flags or by
  the nearest image, unless the positions are already unwrapped. The
  [`AtomicTemperature`](../analysis/temperature.md) of each atom and its
  neighbors, relative to their center of mass.
  [`TimeAverage`](../analysis/time-average.md): the mean of a column of
  the atoms, of the box or of anything computed from a frame over a
  trajectory, the atoms matched by id and their positions unwrapped, as
  OVITO's time averaging. [`trajectory_lines`](../analysis/trajectory-lines.md):
  the paths of the atoms, unwrapped by their image flags or the nearest
  image, drawn by `render(lines=...)`.
  [`mdapy.transform.remove_drift`](../analysis/drift.md): the frames of a
  trajectory moved to keep the center of mass of all the atoms or of some
  where it is in a reference frame, read when they are used, as OVITO's
  center of mass correction. [`TimeSeries`](../analysis/time-series.md): a
  column reduced to one number, or anything computed, in every frame, as
  OVITO's time series; [`FrameDifference`](../analysis/frame-difference.md),
  the change of a column of each atom from a reference frame;
  [`mdapy.transform.freeze`](../analysis/freeze.md), the values of a column
  in a reference frame given to the atoms of another; and
  [`mdapy.transform.smooth_trajectory`](../analysis/smooth-trajectory.md),
  the positions and other real numbers averaged over a window of frames;
  each as OVITO's modifier of the same name, the atoms matched by id.
- Statistics of a column in `mdapy.analysis`, agreeing with OVITO:
  [`Histogram`](../analysis/histogram.md), the counts of the values of a
  column, a component or an expression in bins, of all atoms or of a mask;
  [`reduce`](../analysis/reduce.md), one number from them: mean, sum,
  extremes, median, variance, standard deviation, the count of those not
  zero, or the atom of the lowest or highest, NaN values left out.
- Defects and deformation in `mdapy.analysis`, agreeing with OVITO:
  [`ClusterAnalysis`](../analysis/clusters.md) for clusters of bonded atoms
  and whether they span the box, and on request their unwrapped positions,
  centers of mass and gyration tensors;
  [`AtomicDisplacement`](../analysis/displacement.md), the displacement
  of each atom from a reference matched by id, with the minimum image and
  the affine mapping of OVITO's displacement vectors;
  [`SpatialBinning`](../analysis/spatial-binning.md), a property in bins
  along one to three box vectors, its mean, sum, density, minimum or
  maximum, the values of OVITO's spatial binning; the
  [`isosurface`](../analysis/isosurface.md) of a grid of such values, by
  marching tetrahedra, across the periodic boundaries, and its cells as
  colors on the faces of the box by `mdapy.visualization.voxel_faces`;
  [`WignerSeitz`](../analysis/wigner-seitz.md) for vacancies and
  interstitials, the sites of the reference kept in a k-d tree for every
  configuration; and [`AtomicStrain`](../analysis/atomic-strain.md), the
  von Mises and volumetric strains against a reference, its atoms matched
  by id, and on request the
  Green–Lagrange strain tensor and $D^2_\text{min}$. As in OVITO, the
  results that cost more are computed only when asked for.
- [`ElasticStrain`](../analysis/elastic-strain.md) in `mdapy.analysis`: the
  elastic strain of each atom of an fcc, hcp, bcc or diamond crystal
  against the ideal crystal of given lattice constants, in the spatial
  frame, with the structures of the dislocation analysis; the same as
  OVITO's elastic strain calculation atom by atom.
- [`SurfaceMesh`](../analysis/surface-mesh.md) in `mdapy.analysis`: the
  surface of the solid of atoms by the alpha-shape method of OVITO's
  Construct surface mesh, from a Delaunay tessellation of MDAPY's own, with
  its area, the volume of the solid, the regions of solid and empty space
  and the voids among them, the atoms on the surface, and Taubin's
  smoothing; the same areas, volumes and atoms as OVITO. The surface is a
  `mdapy.analysis.TriangleMesh`, a mesh of triangles across periodic boundaries.
- [`DislocationAnalysis`](../analysis/dislocations.md) in `mdapy.analysis`,
  experimental: the dislocation lines of fcc, hcp, bcc, cubic and
  hexagonal diamond crystals by OVITO's dislocation extraction algorithm,
  written anew: Burgers vectors in the lattice frame and in space, partials
  of stacking faults, junctions, loops, the defect mesh around grain
  boundaries and surfaces; the same structures atom by atom as OVITO, the
  same lines and lengths within a per cent on straight dislocations and
  loops, within several per cent in networks and at grain boundaries.

### Structure builder

- `mdapy.build.build_crystal`: perfect crystals of fifteen structures,
  cubic and hexagonal, of one element or ordered on their sublattices,
  along any crystal directions, with the shortest period along each;
  the same atoms as atomsk, ordered plane by plane without sorting them
  (2 million atoms in some 0.05 s). See [Crystals](../structures/build/crystals.md).
- `mdapy.build.random_alloy`: elements at random in given fractions with
  exact counts. See [Random alloys](../structures/build/alloys.md).
- `mdapy.build.sqs_alloy`: special quasirandom structures, the pairs of the
  nearest shells those of a random alloy. See
  [SQS](../structures/build/sqs.md).
- Defects in `mdapy.build`: `add_vacancies`, `add_interstitials` and
  `substitute`; `slip` for stacking faults; `add_vacuum` for surfaces;
  `insert_dislocation`, the isotropic screw and edge dislocations of
  atomsk, and `edge_dislocation` of two crystals. See
  [Point defects](../structures/build/defects.md) and
  [Dislocations](../structures/build/dislocations.md).
- Dislocations in anisotropic elasticity in `mdapy.build`:
  `insert_dislocation(..., elastic=)`, the displacements of Stroh, the same
  as atomsk with an elastic tensor; `dislocation_cylinder`, a cylinder
  around a dislocation with a fixed outer shell (`movable`), and
  `dislocation_quadrupole`, a periodic quadrupole in a box tilted by the
  plastic strain of the dipole; `DISLOCATIONS`, the common dislocations of
  bcc, fcc and diamond (glide set), or a `Dislocation` of your own; fcc and
  diamond ones split into Shockley partials around an intrinsic stacking
  fault. Burgers vectors as the dislocation analysis and OVITO find them,
  the opposite of Hirth and Lothe's (and atomsk's). See
  [Dislocations](../structures/build/dislocations.md).
- `mdapy.build.add_graphene`: graphene on the grain boundaries of a
  polycrystal, one or more AB-stacked layers centered on each face between
  two grains, each face once, in a random orientation, cut to the face;
  a fraction of the boundary area covered by whole faces; the atoms of the
  grains too close to the carbon removed. `build_polycrystal` keeps the
  seeds in `info["seeds"]`. See [Graphene on grain boundaries](../structures/build/graphene.md).
- `mdapy.build.build_polycrystal`: Voronoi grains of any periodic unit,
  columnar when the box is thin, `twin_lamellae` for twinned grains,
  `rotations_about` for the turns of columns, and `gradient_seeds` for grains
  whose size changes along one direction, from one side or both. See
  [Polycrystals](../structures/build/polycrystals.md), which also builds grains
  of graphene, and [Gamma surfaces](../examples/gamma-surface.md).
- `mdapy.transform.replicate` copies a system along its periodic
  directions as LAMMPS `replicate` does, with the ids, molecules and
  topology of each copy and molecules kept whole through the image flags;
  `wrap` and `unwrap` move atoms into the box or to their unwrapped
  positions. See [Periodic copies and images](../structures/build/transform.md).
- `mdapy.transform.slice`: the atoms on one side of any plane or in a slab
  about it, as the Slice of OVITO: a normal in Cartesian coordinates or as
  Miller indices of the box, at a distance or through a point, acting on
  all atoms or some; `slice_mask` the same as a mask. See
  [Slices](../structures/build/slice.md).
- `mdapy.transform.affine`: moves, rotates, shears or scales the atoms, their
  velocities, forces and displacements, and the box, all atoms or a
  selection, as OVITO's affine transformation modifier. See
  [Affine transformation](../structures/build/affine.md).
- `mdapy.transform.combine`: the atoms of a second system added to a
  first, in its box, as OVITO's combine datasets: the columns of either,
  ids numbered on, molecules and topology terms offset. See
  [Combining systems](../structures/build/combine.md).
- `mdapy.transform.create_bonds`: bonds in the topology between the atoms
  closer than a cutoff, or covalent bonds, as OVITO's create bonds; drawn by
  `render(bonds="topology")`. See [Creating bonds](../structures/build/bonds.md).

### MLIP

- Training sets from VASP: the ionic steps of OUTCAR files, read as
  trajectories with energies, forces, virials and convergence, written to
  extended XYZ. See [Training sets from VASP](../mlip/vasp.md).
- `mdapy.mlip.SOAP`: the smooth overlap of atomic positions of each atom,
  the same values as DScribe's SOAP with Gaussian radial functions, in
  C++, for any structures whatever made them. See
  [SOAP descriptors](../mlip/soap.md).
- `mdapy.mlip.structure_descriptors`, `farthest_point_sampling` and
  `principal_components`: frames chosen far from a training set and from
  each other in the space of NEP descriptors, and their projection on a
  plane. See [Choosing frames](../mlip/selection.md).
- `mdapy.mlip.perturb`: copies of a structure with atoms displaced and the
  box strained at random. See [Perturbed structures](../mlip/perturbation.md).
- `mdapy.mlip.predict` and `read_gpumd`: errors of any model against the
  labels of a training set, frame by frame, or read from the outputs of
  NEP training in GPUMD and of torchnep. See [Errors of a model](../mlip/errors.md).
- `mdapy.mlip.committee` and `novelty`: the spread of the predictions of
  several models and the distance from a training set in the space of
  descriptors, to find frames worth labeling. See
  [Uncertainty and novelty](../mlip/uncertainty.md).
- `mdapy.mlip.check_frames`: atoms too close, net forces and missing
  labels in a training set. See [Checking frames](../mlip/checks.md).
- Training sets of many small frames: `predict`, `committee` and
  `structure_descriptors` compute NEP models and SOAP, and `check_frames`
  the closest pairs, many frames at a time in C++, a frame on a thread,
  each as it would be alone: for the 105,464 frames of UNEP16 on an Apple
  M5, the NEP descriptors in 15 s rather than 26 s, its predictions in 24 s
  rather than 35 s, and the checks in 2 s rather than 8 s. `novelty`
  screens the pairs in float32 on threads and computes the distances of
  the candidates exactly: their novelty in 5 s rather than 30 s.

### Visualization

- `mdapy.visualization.render`: pictures of systems by ray tracing, with
  ambient occlusion, shadows and outlines in four styles: fast, lit as the
  viewports of OVITO; matte, as the Tachyon renderer of OVITO (the
  default); shiny, a metallic sheen after its OSPRay renderer, with light
  bouncing between the atoms; flat, plain colors outlined as ASE draws
  atoms; colored by element,
  structure, values or by hand, with bonds, the box, Voronoi cells,
  surface meshes and dislocation lines with arrows of their Burgers
  vectors, cut at the periodic faces of the box;
  arrows of any vector of the atoms, such as displacements or forces,
  as OVITO's vector display draws them; polylines such as the paths of
  atoms; [coordination polyhedra](../analysis/visualization/polyhedra.md), the convex
  hulls of the neighbors of atoms with their volumes, as OVITO builds them;
  molecules as balls and sticks, licorice or space filling, with covalent
  bonds found from the elements; a `Scene` of spheres, cylinders and
  polygons; the scene framed, or a given focus and span; depth of field
  and soft shadows; every setting of a style can be changed, including the
  direction of the highlights, metals and lighting in sRGB; a million atoms
  in under 5 s on the processor in the matte style, or in under a second on
  the GPU, with Metal on macOS, Vulkan on Linux or Direct3D 12 on Windows, which
  use the ray tracing units of the GPU where it has them; `show_image` shows a picture in a
  notebook; `legend=True` says what the colors mean. See
  [Rendering](../analysis/visualization/rendering.md). A driver that runs on the processor does not count as a GPU.
- Colors of atoms in `mdapy.visualization`: `color_coding`, `color_by_type`
  and `assign_color` color all atoms or a mask and keep the colors in the
  `color` column, which `render` draws by default, as OVITO's modifiers of
  these names; `atom_colors` and `atom_radii` with colors and radii of
  elements chosen and a scale; colormaps rainbow, viridis, magma, jet, hot,
  blue_white_red and gray computed as OVITO computes them, besides plasma
  and coolwarm, and labels for discrete values. Atom types without elements, as in a LAMMPS dump of types
  only, are drawn each in a color of its own, those of OVITO (`TYPE_COLORS`),
  and all of one radius; `atom_names` gives the names these colors go by,
  and `read_trajectory(path, elements=[...])` names the types, so that files
  written afterwards hold the elements.
  See [Coloring atoms](../analysis/visualization/colors.md).
- `mdapy.visualization.plot`: matplotlib set up for journals, in notebooks too
  (widths of columns, Nature's artwork guide, Okabe–Ito colors, panel labels, saving
  as PDF, SVG and PNG) and plots of results: parity, g(r), S(q), bond
  angles, MSD with the diffusion coefficient, stacking fault energies,
  counts of structures, and two columns of the atoms against each other
  (`scatter`). See [Plots](../analysis/visualization/plots.md).

### Interoperability

- `mdapy.interop.to_ase` and `from_ase` convert to and from `ase.Atoms`,
  with velocities, charges, constraints, other numeric columns and the
  results of a calculation. See [ASE](../structures/interop/ase.md).
- `mdapy.interop.to_ase_calculator` makes any MDAPY calculator an ASE
  calculator, and `from_ase_calculator` any ASE calculator, such as that
  of torchnep, an MDAPY calculator. See
  [ASE calculators](../simulation/potentials/ase-calculators.md).
- `mdapy.interop.to_ovito` and `from_ovito` convert to and from OVITO data
  collections, with types, standard properties, the topology and the
  attributes, so that results of OVITO pipelines come back as columns.
  See [OVITO](../structures/interop/ovito.md).
- `mdapy.interop.to_pymatgen` and `from_pymatgen` convert to and from
  pymatgen structures and molecules. See [pymatgen](../structures/interop/pymatgen.md).
- `mdapy.interop.to_freud` gives the box and points of freud's analyses,
  for systems periodic in every direction, and `from_freud` takes them
  back. See [freud](../structures/interop/freud.md).
- Pages on exchanging files and calculators with
  [LAMMPS](../structures/interop/lammps.md), [VASP](../structures/interop/vasp.md) and
  [GPUMD](../structures/interop/gpumd.md).

### Performance

- `benchmarks/comparison.py` times the analyses that MDAPY shares with
  OVITO and freud, on the same systems, where each program gives the
  result of MDAPY, each program in a process of its own with limits of
  memory and time. See [MDAPY, OVITO and freud](../performance/comparison.md).
- Extended XYZ files of many small frames read faster: the comment line is
  split at once in its common form, the element column comes from the
  categories kept for the file, and the box and the columns are checked
  with less work. The 105,464 frames of UNEP16 read in 15 s rather than
  19 s on an Apple M5; small frames about 40 % faster.

### Tutorials

- Learn MDAPY: six short lessons that run on their own, from a crystal as a
  table to a nanoparticle that melts and your own LAMMPS dumps, and a cheat
  sheet. See [A crystal is a table](../getting-started/learn/table.md).
- Worked examples that combine several parts of MDAPY: a polycrystal of fcc
  and bcc grains, columnar grains on a hexagonal pattern with chosen
  misorientations, the defect energies of copper with checks of their
  convergence, when sharing neighbor lists pays, what a `System` shares
  and copies, a machine-learned potential for CrCoNi: the phonons of
  Cr, Co and Ni against DFT and the elastic constants of the alloy from 0 to
  1000 K against measurements, a high-throughput screen of alloys in many
  processes with the thread settings it needs, and a movie that flies through a crystal.
  See the Tutorials under Getting started.
- Pictures with the examples: the pages of the structure builders and of
  most analyses show what their example makes or finds, drawn by MDAPY's
  renderer or plotted with `mdapy.visualization.plot`, from code on the
  page that the documentation tests run.
- [Surfaces and slip systems](../structures/build/slip-systems.md): the orientations of
  the common surfaces and slip systems of fcc, bcc, hcp and diamond, how to
  build their slabs and faults, their surface energies and generalized
  stacking fault energies, and the shuffle and glide planes of silicon.

### Foundations

- Released under the Mozilla Public License 2.0: MDAPY may be used in any
  software, open or closed, and changes to its own files are shared under
  the same license. MDAPY 1.x is under the GPL 3.0 or later.
- Python 3.11 or newer; NumPy 2.3.1 or newer and polars 2 are the only
  required dependencies.
- All compiled code is one extension module, built as a single abi3 wheel per
  platform for Python 3.12 and newer, optimized for speed.
- Atom indices in results are 32-bit, `mdapy.index_dtype`; a build with
  `-Ccmake.define.MDAPY_INDEX64=ON` uses 64-bit indices for more than
  2,147,483,647 atoms. See [Installation](../getting-started/installation.md#64-bit-atom-indices).
- A thread pool of MDAPY's own replaces OpenMP, so MDAPY can run in the same
  process as PyTorch and LAMMPS. Results are identical for any number of
  threads. The calling thread works too, idle threads wait for the next
  step briefly before they sleep, and a step of a few pieces wakes only as
  many threads, so small systems are not slowed down by many cores. See
  [Parallelism](../structures/parallelism.md).
- `mdapy.show_versions` prints the versions of MDAPY, Python and the packages it
  depends on, and the processor, memory and GPU of the machine, to paste into an
  issue. The bug report form of the issue tracker asks for it and for the shortest
  code that shows the problem.
- `mdapy.set_num_threads`, `mdapy.get_num_threads`, `mdapy.num_threads` and
  the `MDAPY_NUM_THREADS` environment variable control the number of threads.
  The default is the logical CPUs the process may use, so that a job of a
  cluster on part of a node starts no thread for the rest of it (108 s against
  6 s for the same relaxations on 2 of 16 CPUs). A forked process gets a
  warning: polars hangs in it once its parent has used its threads, so start
  processes with `spawn`. See [Parallelism](../structures/parallelism.md#many-processes).
- `mdapy.CancelToken`, `progress` callbacks and Ctrl-C stop or follow long
  computations.
- `mdapy.visualization.write_movie` writes pictures as a movie with the FFmpeg of
  the user, taking them one by one from a generator. See
  [Movies](../analysis/visualization/movies.md).
- `render` refuses pictures above 8192 pixels on a side or 16384 subpixels, and
  `write_movie` movies above 8192 × 4320 pixels, as larger ones can use up the memory
  or play nowhere.
- `mdapy.units` defines every physical constant and conversion factor. See
  [Units and conventions](../reference/units.md).
- `mdapy.errors` defines the exception types. `FileFormatError` reports a
  malformed file with its name and line number.
- Text files are parsed and written by compiled kernels in parallel. Numbers
  are read correctly rounded and written in the shortest form that reads back
  to the same value, whatever the locale of the process; unit conversions by
  powers of ten are exact.
- macOS wheels need macOS 14 or newer.
- `mdapy.elements` holds chemical symbols and IUPAC standard atomic weights,
  and identifies elements from masses. See [Elements](../reference/elements.md).
