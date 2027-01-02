---
hide:
  - toc
---

# Properties

Here you compute the properties of a material: how stiff it is, how it vibrates and conducts
heat, what a defect costs, where it melts. Each property is one function. Most of them take
a structure and a [calculator](../simulation/potentials/calculators.md). Relax the crystal
first; the pages say which other inputs a function needs. Nearly every function works with
any calculator: a potential of MDAPY, a machine-learned model, the [DFT](../dft/index.md) or
LAMMPS.

Most properties are computed at rest, from relaxed structures and the forces on displaced
atoms. They hold at 0 K, or at a temperature in the quasi-harmonic approximation. The
functions marked *MD* below run [molecular dynamics](../simulation/index.md) themselves.
They take longer, but include all anharmonic effects.

**Start here:** [Elastic constants](elastic-constants.md) and [Phonons](phonons.md) are the
two properties used most. The properties of the electrons, such as bands, exchange and
magnetic anisotropy, are in [DFT](../dft/index.md).

<div class="grid cards overview" markdown>

-   [![A grain boundary of copper, a row of kites, colored by the centro-symmetry parameter](images/grain-boundary-energy.png)](#defects)

    **[Defects](#defects)**

    Compute what vacancies, surfaces, stacking faults and boundaries cost, also for charged
    defects.

-   [![The Young's modulus of copper and of titanium along every direction](images/elastic-surfaces.png)](#elasticity)

    **[Elasticity](#elasticity)**

    Compute the elastic constants of crystals and sheets, at rest, under pressure or at a
    temperature.

-   [![The phonon bands of copper beside their density of states](images/phonons.png)](#phonons)

    **[Phonons](#phonons)**

    Compute bands, densities of states and force constants, and how they change with
    temperature.

-   [![The thermal conductivity of copper against temperature, and the lifetimes of its phonons](images/thermal-conductivity.png)](#thermal-conductivity)

    **[Thermal conductivity and viscosity](#thermal-conductivity)**

    Compute how a material conducts heat, and how a liquid flows.

-   [![The intensity of neutrons scattered by the spin waves of manganese fluoride](images/spin-waves.png)](#magnetism)

    **[Magnetism](#magnetism)**

    Compute the spin waves of a magnet, and what neutrons see of them.

-   [![The phase diagram of copper and nickel, with the lens between solid and liquid](images/phase-diagram.png)](#thermodynamics)

    **[Thermodynamics](#thermodynamics)**

    Find thermal expansion, free energies, melting points and phase diagrams.

</div>

## Defects

<div class="features" markdown>

- **[Defect energies](defect-energies.md)** The energy of a vacancy, an interstitial, a
  surface or a stacking fault, or of every slip in a plane. `vacancy_formation_energy`,
  `interstitial_formation_energy`, `surface_energy`, `stacking_fault_energy`,
  `gamma_surface`
- **[Peierls–Nabarro model](peierls-nabarro.md)** How wide the core of a dislocation is, and
  roughly which stress moves it. `peierls_nabarro`
- **[Dislocation cores with few atoms](flexible-boundary.md)** Relaxes a core in a small
  cylinder as if it lay in an infinite crystal, for example with DFT. `relax_dislocation`
- **[Grain boundary energy](grain-boundary-energy.md)** Tries many structures of a boundary
  and finds the one of lowest energy. `grain_boundary_energy`
- **[Grain boundary structure search](grain-boundary-search.md)** Anneals random starts in larger
  cells, with more or fewer atoms at the boundary. `grain_boundary_search`
- **[Charged defects](charged-defects.md)** Formation energies and transition levels in
  semiconductors and insulators, corrected for the size of the cell.
  `finite_size_correction`, `defect_formation_energy`, `charge_transition_levels`
- **[Luminescence of defects](luminescence.md)** The light that a defect emits and absorbs,
  with its Huang–Rhys factors. `huang_rhys`, `configuration_coordinate`
- **[Positron lifetimes](positron-lifetimes.md)** How long a positron lives in a crystal, a
  vacancy or a void, as measured to identify defects. `positron_lifetime`,
  `positron_trapping`
- **[Elastic dipoles](elastic-dipole.md)** How a point defect strains the crystal around it,
  and its relaxation volume. `elastic_dipole`
- **[Activation volumes](activation-volume.md)** How a stress changes the barrier of an
  event. `activation_volume`
- **[Stacking faults at finite temperature](stacking-fault-temperature.md)** The free energy
  of a stacking fault. `stacking_fault_free_energy` · *MD*
- **[Rates from transition state theory](../simulation/transition-rates.md)** In Simulation:
  how often an event happens, such as the jump of a vacancy. `vineyard_rate`

</div>

## Elasticity

<div class="features" markdown>

- **[Elastic constants](elastic-constants.md)** At 0 K, with the moduli and the stiffness
  along every direction. `elastic_constants`
- **[Elastic constants under pressure](elastic-pressure.md)** With the pressure at which the
  crystal becomes unstable, and the constants of third order. `pressure_elastic_constants`,
  `third_order_elastic_constants`
- **[Elastic constants at finite temperature](thermal-elastic.md)** In the quasi-harmonic
  approximation. `thermal_elastic_constants`
- **[Elastic constants from molecular dynamics](md-elastic.md)** With all anharmonic
  effects, and with standard errors. `md_elastic_constants` · *MD*
- **[Two-dimensional materials](sheets.md)** What is different for a sheet such as graphene.
  `young_modulus`

</div>

??? note "Which elastic constants to use"

    | Call | Temperature | What it includes | Cost | Use it for |
    |---|---|---|---|---|
    | `elastic_constants` | 0 K | the relaxed crystal | a few relaxations | a first number, with any calculator, also DFT |
    | `pressure_elastic_constants` | 0 K | the crystal relaxed to each pressure | a few relaxations for each pressure | sound, moduli and stability under pressure or tension |
    | `third_order_elastic_constants` | 0 K | finite strains of the crystal at rest | 9 relaxations for a cubic crystal, 45 without symmetry | the nonlinear response, and how the constants change with pressure |
    | `thermal_elastic_constants` | any, quasi-harmonic | thermal expansion and harmonic vibrations | phonons at several strains | crystals well below their melting point |
    | `md_elastic_constants` | one, in MD | all anharmonic effects, with standard errors | long runs under small strains | high temperatures, alloys, and checks of the others |

    At rest and at low temperature, `elastic_constants`, `thermal_elastic_constants` and
    `md_elastic_constants` agree. Near the melting point the quasi-harmonic constants are too high, because they miss the anharmonic softening.

## Phonons

<div class="features" markdown>

- **[Phonons](phonons.md)** Harmonic bands, densities of states, thermodynamics and the
  symmetry of the modes. `phonons`
- **[Unfolded phonons](phonon-unfolding.md)** The phonons of an alloy or a crystal with a
  defect on the path of the small ideal cell. `Phonons.unfold`
- **[Force constants](force-constants.md)** Of second, third and fourth order, fitted to
  forces. `force_constants`
- **[Bond stiffness](bond-stiffness.md)** The stiffness of each kind of bond, from which you
  get the phonons of any arrangement of the elements. `bond_stiffness`
- **[Phonons at finite temperature](thermal-phonons.md)** From the motion of the atoms in
  molecular dynamics. `thermal_phonons` · *MD*
- **[Self-consistent phonons](self-consistent-phonons.md)** At a temperature with quantum
  statistics, also of crystals that are unstable at rest. `self_consistent_phonons`
- **[Line shapes of phonons](phonon-line-shapes.md)** How wide the line of each mode is, how
  far it shifts, and its spectral function, from the scattering of three phonons.
  `line_shapes`
- **[Free energy curvature](free-energy-curvature.md)** Whether a crystal is stable at a
  temperature, and where a second order transition happens. `SelfConsistentPhonons.curvature`

</div>

## Thermal conductivity and viscosity { #thermal-conductivity }

<div class="features" markdown>

- **[From phonons](thermal-conductivity.md)** From the scattering of three phonons, in the
  relaxation-time approximation. `thermal_conductivity`
- **[Masses, boundaries and the full solution](heat-transport.md)** Isotopes, alloys, grains,
  four phonons and polar crystals, the full Boltzmann equation and coherences. `thermal_conductivity`
- **[Green–Kubo](green-kubo.md)** From the fluctuations of the heat flux in a crystal or a
  liquid. `green_kubo` · *MD*
- **[HNEMD](hnemd.md)** From the heat flux of a crystal under a small driving field. `hnemd`
  · *MD*
- **[NEMD](nemd.md)** From the heat that flows between a hot and a cold bath. `nemd` · *MD*
- **[Viscosity of liquids](viscosity.md)** The shear and the bulk viscosity from the
  fluctuations of the stress. `viscosity` · *MD*

</div>

`green_kubo` and `hnemd` need a potential that gives the stress of each atom. These are EAM,
pair potentials, NEP, Stillinger–Weber, Tersoff and MIRAP models with at most one message
layer. `green_kubo` can also use LAMMPS.

??? note "Which thermal conductivity to use"

    | Call | What it includes | Cost | Calculators | Use it for |
    |---|---|---|---|---|
    | `thermal_conductivity` | scattering of three harmonic phonons, in the relaxation-time approximation or with the full Boltzmann equation | force constants of two orders, no dynamics | any | crystals at low and moderate temperature, and the part of each phonon |
    | `green_kubo` | all orders of anharmonicity, in equilibrium | long runs with many seeds, because the integral converges slowly | those listed above, and LAMMPS | crystals and liquids |
    | `hnemd` | all orders, under a field small enough for a linear response | one run for each direction, faster than Green–Kubo | those listed above | crystals |
    | `nemd` | all orders, over a finite length | a long box between two baths. The conductivity grows with its length | any | nanostructures and interfaces, and how the conductivity depends on the length |

    The three methods with molecular dynamics treat the atoms as classical particles. Below
    the Debye temperature the phonons follow quantum statistics, which only
    `thermal_conductivity` includes.

## Magnetism

<div class="features" markdown>

- **[Spin waves](spin-waves.md)** The magnons of a ferromagnet, an antiferromagnet, a canted
  structure or a spiral, with the intensity of neutrons. `spin_waves`
- **[Exchange interactions](../dft/exchange.md)** In DFT: how strongly the moments of a
  ferromagnet couple, and its Curie temperature. `exchange`
- **[Exchange between all magnetic atoms](../dft/pair-exchange.md)** In DFT: the same for antiferromagnets and
  other magnets with several magnetic atoms in the cell. `pair_exchange`
- **[Monte Carlo of magnetic moments](../simulation/spin-monte-carlo.md)** In Simulation: the
  mean moment and the anisotropy at a temperature. `spin_monte_carlo`

</div>

## Thermodynamics

<div class="features" markdown>

- **[Quasi-harmonic approximation](quasi-harmonic.md)** Thermal expansion, bulk modulus,
  heat capacity and Gibbs energy. `quasi_harmonic`
- **[Free energy](free-energy.md)** Of a solid or a liquid of classical atoms. `free_energy`
  · *MD*
- **[Chemical potential differences](chemical-potential.md)** Of two elements in an alloy,
  from configurations that you have. `chemical_potential_difference` · *MD*
- **[Phase boundaries of alloys](alloy-phase-boundaries.md)** The free energy of a phase against
  its composition, and the compositions of two phases in equilibrium along the temperature.
  `alloy_free_energy`, `follow_phase_boundary` · *MD*
- **[Chemical potentials by insertion](insertion.md)** Of atoms dissolved in a solid or a liquid, and of
  the gas they come from, for solubilities. `insertion_chemical_potential`,
  `gas_chemical_potential` · *MD*
- **[Melting point](melting-point.md)** From a box that holds the crystal and its liquid.
  `melting_point` · *MD*
- **[Hugoniot of a shock](shock-hugoniot.md)** From molecular dynamics runs that you have
  done at constant volume. `shock_hugoniot`
- **[Phase diagrams of two elements](phase-diagram.md)** From free energies at several
  compositions. `binary_phase_diagram`
- **[Pressure-temperature diagrams](pressure-temperature.md)** Of one element, from the free
  energies of its phases. `pressure_temperature_diagram`
- **[Stability of phases at 0 K](phase-stability.md)** Which compounds of any number of elements
  are stable, and at which chemical potentials. `phase_stability`

</div>

For a phase diagram, first compute the free energies at the temperatures and pressures that
you need, then pass them to the function of the diagram. The melting point does not need
free energies, so you can use it to check them.

## What comes out

The functions are in six modules, `mdapy.properties.defects`, `.elastic`, `.phonons`,
`.transport`, `.magnetism` and `.thermodynamics`. Each returns a result object with NumPy arrays and
polars tables, which you can [plot](../analysis/visualization/plots.md) or
[fit](../analysis/fitting/curve-fitting.md).

These examples compute several properties together: [elastic
anisotropy](../examples/elastic-anisotropy.md), [defect
energies](../examples/defect-energies.md) and [a potential from
DFT](../examples/dft-potential.md).
