---
hide:
  - toc
---

# Properties

This part computes the properties of a material, each in one call. A property is a
function of a structure and a calculator, and nearly every one takes any calculator: a
potential of MDAPY, a machine-learned model, the [DFT](../dft/index.md) or LAMMPS.

Some properties come from static calculations: relaxations and the forces on displaced
atoms, at 0 K or in the quasi-harmonic approximation. Others, marked *MD* below, run
[molecular dynamics](../simulation/index.md) themselves and hold every anharmonic effect
at a temperature; their pages say where they run.

**Start here:** [Elastic constants](elastic-constants.md) and [Phonons](phonons.md), the
two most used. The properties of the electrons, such as bands, exchange and magnetic
anisotropy, are in [DFT](../dft/index.md).

<div class="grid cards overview" markdown>

-   [![A grain boundary of copper, a row of kites, colored by the centro-symmetry parameter](images/grain-boundary-energy.png)](#defects)

    **[Defects](#defects)**

    Vacancies, surfaces, stacking faults, boundaries, charged defects.

-   [![The Young's modulus of copper and of titanium along every direction](images/elastic-surfaces.png)](#elasticity)

    **[Elasticity](#elasticity)**

    Elastic constants at rest and at temperatures, of crystals and sheets.

-   [![The phonon bands of copper beside their density of states](images/phonons.png)](#phonons)

    **[Phonons](#phonons)**

    Bands, densities of states, force constants, softening with temperature.

-   [![The thermal conductivity of copper against temperature, and the lifetimes of its phonons](images/thermal-conductivity.png)](#thermal-conductivity)

    **[Thermal conductivity](#thermal-conductivity)**

    From phonons, or from molecular dynamics in three ways.

-   [![The phase diagram of copper and nickel, with the lens between solid and liquid](images/phase-diagram.png)](#thermodynamics)

    **[Thermodynamics](#thermodynamics)**

    Expansion, free energies, melting points, phase diagrams, shocks.

</div>

## Defects

<div class="features" markdown>

- **[Defect energies](defect-energies.md)** Of vacancies, surfaces, stacking faults and
  every slip in a plane. `vacancy_formation_energy`, `interstitial_formation_energy`,
  `surface_energy`, `gamma_surface`
- **[Peierls–Nabarro model](peierls-nabarro.md)** The core of a dislocation from the energy
  of slip: its width, and the order of magnitude of the stress that moves it. `peierls_nabarro`
- **[Grain boundary energy](grain-boundary-energy.md)** The structure of lowest energy
  among many tried, in cubic and hexagonal crystals. `grain_boundary_energy`
- **[Charged defects](charged-defects.md)** Corrected for the size of the cell: formation
  energies and transition levels. `finite_size_correction`, `defect_formation_energy`,
  `charge_transition_levels`
- **[Luminescence of defects](luminescence.md)** The Huang–Rhys factors of an optical
  transition, and its luminescence and absorption bands. `huang_rhys`,
  `configuration_coordinate`
- **[Elastic dipoles](elastic-dipole.md)** The stress a point defect leaves in the
  crystal around it, and its relaxation volume. `elastic_dipole`
- **[Activation volumes](activation-volume.md)** How a stress changes the barrier of an
  event. `activation_volume`
- **[Stacking faults at finite temperature](stacking-fault-temperature.md)** Their free
  energy. `stacking_fault_free_energy` · *MD*
- **[Rates from transition state theory](../simulation/transition-rates.md)** In
  Simulation: how often an event happens, such as the jump of a vacancy. `vineyard_rate`

</div>

## Elasticity

<div class="features" markdown>

- **[Elastic constants](elastic-constants.md)** At 0 K, with the moduli and the stiffness
  along every direction. `elastic_constants`
- **[Elastic constants at finite temperature](thermal-elastic.md)** In the quasi-harmonic
  approximation. `thermal_elastic_constants`
- **[Elastic constants from molecular dynamics](md-elastic.md)** With every anharmonic
  effect and standard errors. `md_elastic_constants` · *MD*
- **[Two-dimensional materials](sheets.md)** What differs for a sheet such as graphene.
  `young_modulus`

</div>

??? note "Which elastic constants to use"

    | Call | Temperature | Holds | Costs | Use it for |
    |---|---|---|---|---|
    | `elastic_constants` | 0 K | the relaxed crystal | a few relaxations | a first number, any calculator, the DFT included |
    | `thermal_elastic_constants` | any, quasi-harmonic | the thermal expansion and harmonic vibrations | phonons at several strains | crystals well below their melting point |
    | `md_elastic_constants` | one, in MD | every anharmonic effect, with standard errors | long runs under small strains | high temperatures, alloys, and checks of the others |

    At low temperature the three agree. Near melting, the quasi-harmonic constants miss the
    anharmonic softening that molecular dynamics holds.

## Phonons

<div class="features" markdown>

- **[Phonons](phonons.md)** Harmonic bands, densities of states and thermodynamics.
  `phonons`
- **[Force constants](force-constants.md)** Of second and third order, fitted to forces.
  `force_constants`
- **[Bond stiffness](bond-stiffness.md)** Springs along the bonds that give the phonons of
  any arrangement of the elements. `bond_stiffness`
- **[Phonons at finite temperature](thermal-phonons.md)** From the moving atoms.
  `thermal_phonons` · *MD*

</div>

## Thermal conductivity

<div class="features" markdown>

- **[From phonons](thermal-conductivity.md)** In the relaxation-time approximation, with
  three-phonon scattering. `thermal_conductivity`
- **[Green–Kubo](green-kubo.md)** From the fluctuations of the heat flux, of a crystal or a
  liquid. `green_kubo` · *MD*
- **[HNEMD](hnemd.md)** Of a crystal under a small driving field. `hnemd` · *MD*
- **[NEMD](nemd.md)** Of a crystal between a hot and a cold bath. `nemd` · *MD*

</div>

The heat flux of `green_kubo` and `hnemd` needs a potential that gives the stress of each
atom: EAM, a pair potential, NEP, MIRAP of at most one message layer, Stillinger–Weber or
Tersoff (or LAMMPS for `green_kubo`).

??? note "Which thermal conductivity to use"

    | Call | Holds | Costs | Calculators | Use it for |
    |---|---|---|---|---|
    | `thermal_conductivity` | three-phonon scattering of harmonic phonons, the relaxation-time approximation | force constants of two orders, no dynamics | any, through its force constants | crystals at low and moderate temperature, by mode; quantum occupations |
    | `green_kubo` | every order of anharmonicity, at equilibrium | long runs and many seeds, a slowly converging integral | EAM, a pair potential, NEP, MIRAP of at most one message layer, Stillinger–Weber or Tersoff; LAMMPS | crystals and liquids |
    | `hnemd` | every order, under a field small enough to stay linear | one run per direction, faster than Green–Kubo | EAM, a pair potential, NEP, MIRAP of at most one message layer, Stillinger–Weber or Tersoff | crystals |
    | `nemd` | every order, across a finite length | a long box between baths; its conductivity grows with length | any | nanostructures and interfaces, length-dependent conductivity |

    The three dynamic methods treat the atoms as classical. Below the Debye temperature,
    where the occupations of the phonons are quantum, the relaxation-time conductivity holds
    them and the dynamics do not.

## Thermodynamics

<div class="features" markdown>

- **[Quasi-harmonic approximation](quasi-harmonic.md)** Thermal expansion, bulk modulus,
  heat capacity and Gibbs energy. `quasi_harmonic`
- **[Free energy](free-energy.md)** Of a solid or a liquid of classical atoms.
  `free_energy` · *MD*
- **[Chemical potential differences](chemical-potential.md)** Of two elements in an alloy, for
  the free energy of a solution with its short-range order. `chemical_potential_difference` · *MD*
- **[Melting point](melting-point.md)** By two phases in one box. `melting_point` · *MD*
- **[Hugoniot of a shock](shock-hugoniot.md)** From finished runs of molecular dynamics at
  constant volume. `shock_hugoniot`
- **[Phase diagrams of two elements](phase-diagram.md)** From free energies against the
  composition. `binary_phase_diagram`
- **[Pressure-temperature diagrams](pressure-temperature.md)** Of one element, from the
  free energies of its phases. `pressure_temperature_diagram`

</div>

The thermodynamics build on each other: free energies at the temperatures and pressures
wanted, then the diagrams from them. The melting point comes independently.

## What comes out

The calls live in `mdapy.properties.defects`, `.elastic`, `.phonons`, `.transport` and
`.thermodynamics`, named by what they give. Each returns a result object with arrays and
polars tables, ready for [figures](../analysis/visualization/plots.md) and
[fits](../analysis/fitting/curve-fitting.md).
The examples compute several properties together:
[elastic anisotropy](../examples/elastic-anisotropy.md),
[defect energies](../examples/defect-energies.md) and
[a potential from DFT](../examples/dft-potential.md).
