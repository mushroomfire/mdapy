# Properties

This part computes the properties of a material, each in one call: the energies of
defects, elastic constants, phonons, thermal conductivity, free energies, melting points
and phase diagrams. A property is a function of a structure and a calculator. Any
calculator will do: a potential of MDAPY, a machine-learned model, the
[DFT](../dft/index.md) or LAMMPS; but the heat flux of `green_kubo` and `hnemd` needs a
potential that gives the stress of each atom, EAM, a pair potential, NEP, MIRAP of at most one message layer, Stillinger–Weber or Tersoff (or LAMMPS for
`green_kubo`). The calls live in `mdapy.properties.defects`,
`.elastic`, `.phonons`, `.transport` and `.thermodynamics`, named by what they give;
those of the electrons, in `.electronic` and `.magnetism`, are in [DFT](../dft/index.md).

Some properties come from static calculations: relaxations and the forces on displaced
atoms, at 0 K or in the quasi-harmonic approximation. Others run
[molecular dynamics](../simulation/index.md) themselves and hold every anharmonic effect
at a temperature; their pages carry a **Runs on** line, as the pages of Simulation do.

**Start here:** [Elastic constants](elastic-constants.md) and [Phonons](phonons.md), the
two most used; the electronic properties are in [DFT](../dft/index.md).

## What it can do

"MD" marks the calculations that run molecular dynamics.

| To get | Use | MD | Page |
|---|---|:-:|---|
| **Defects** | | | |
| vacancy formation, surface and stacking fault energies | `vacancy_formation_energy`, `surface_energy`, `stacking_fault_energy`, `gamma_surface` | | [Defect energies](defect-energies.md) |
| dislocation cores from a gamma surface | `peierls_nabarro` | | [Peierls–Nabarro model](peierls-nabarro.md) |
| the structure and the energy of a grain boundary | `grain_boundary_energy` | | [Grain boundary energy](grain-boundary-energy.md) |
| the correction of a charged defect for its finite cell, its formation energy against the Fermi level and its transition levels | `finite_size_correction`, `defect_formation_energy`, `charge_transition_levels` | | [Charged defects](charged-defects.md) |
| the Huang–Rhys factors of an optical transition of a defect, and its luminescence and absorption bands | `huang_rhys`, `configuration_coordinate` | | [Luminescence of defects](luminescence.md) |
| the elastic dipole and relaxation volume of a point defect | `elastic_dipole` | | [Elastic dipoles](elastic-dipole.md) |
| how a stress changes the barrier of an event | `activation_volume` | | [Activation volumes](activation-volume.md) |
| the rate of a thermally activated event, such as the jump of a vacancy | `vineyard_rate` | | [Rates from transition state theory](../simulation/transition-rates.md) |
| the free energy of a stacking fault at temperatures | `stacking_fault_free_energy` | MD | [Stacking faults at finite temperature](stacking-fault-temperature.md) |
| **Elasticity** | | | |
| elastic constants at 0 K | `elastic_constants` | | [Elastic constants](elastic-constants.md) |
| elastic constants at temperatures, quasi-harmonic | `thermal_elastic_constants` | | [At finite temperature](thermal-elastic.md) |
| elastic constants at a temperature, with every anharmonic effect | `md_elastic_constants` | MD | [From molecular dynamics](md-elastic.md) |
| Young's modulus and the elastic constants of a sheet | `elastic_constants(sheet, potential).young_modulus()` | | [Two-dimensional materials](sheets.md) |
| **Phonons** | | | |
| harmonic phonons: band structures, densities of states, thermodynamics | `phonons` | | [Phonons](phonons.md) |
| second and third order force constants fitted to forces | `force_constants` | | [Force constants](force-constants.md) |
| springs along bonds that give the phonons of any arrangement | `bond_stiffness` | | [Bond stiffness](bond-stiffness.md) |
| phonons at a temperature, from the moving atoms | `thermal_phonons` | MD | [Phonons at finite temperature](thermal-phonons.md) |
| **Thermal conductivity** | | | |
| the lattice conductivity from phonons and their scattering | `thermal_conductivity` | | [From phonons](thermal-conductivity.md) |
| the conductivity from the fluctuations of the heat flux | `green_kubo` | MD | [Green–Kubo](green-kubo.md) |
| the conductivity under a small driving field | `hnemd` | MD | [HNEMD](hnemd.md) |
| the conductivity between a hot and a cold bath | `nemd` | MD | [NEMD](nemd.md) |
| **Thermodynamics** | | | |
| thermal expansion, bulk modulus, heat capacity and Gibbs energy | `quasi_harmonic` | | [Quasi-harmonic approximation](quasi-harmonic.md) |
| the free energy of a solid or a liquid | `free_energy` | MD | [Free energy](free-energy.md) |
| the melting point by two phases in one box | `melting_point` | MD | [Melting point](melting-point.md) |
| the Hugoniot of a shock, from runs at constant volume | `shock_hugoniot` | MD | [Hugoniot of a shock](shock-hugoniot.md) |
| the phase diagram of two elements | `binary_phase_diagram` | | [Phase diagrams of two elements](phase-diagram.md) |
| the phase diagram against pressure and temperature | `pressure_temperature_diagram` | | [Pressure-temperature diagrams](pressure-temperature.md) |

The thermodynamics build on each other: [free energies](free-energy.md) at the
temperatures and pressures wanted, then [phase diagrams](phase-diagram.md) and
[pressure-temperature diagrams](pressure-temperature.md) from them. The
[melting point](melting-point.md) comes independently, from two phases in one box.

## Which elastic constants

| Call | Temperature | Holds | Costs | Use it for |
|---|---|---|---|---|
| `elastic_constants` | 0 K | the relaxed crystal | a few relaxations | a first number, any calculator, the DFT included |
| `thermal_elastic_constants` | any, quasi-harmonic | the thermal expansion and harmonic vibrations | phonons at several strains | crystals well below their melting point |
| `md_elastic_constants` | one, in MD | every anharmonic effect, with standard errors | long runs under small strains | high temperatures, alloys, and checks of the others |

At low temperature the three agree. Near melting, the quasi-harmonic constants miss the
anharmonic softening that molecular dynamics holds.

## Which thermal conductivity

| Call | Holds | Costs | Calculators | Use it for |
|---|---|---|---|---|
| `thermal_conductivity` | three-phonon scattering of harmonic phonons, the relaxation-time approximation | force constants of two orders, no dynamics | any, through its force constants | crystals at low and moderate temperature, by mode; quantum occupations |
| `green_kubo` | every order of anharmonicity, at equilibrium | long runs and many seeds, a slowly converging integral | EAM, a pair potential, NEP, MIRAP of at most one message layer, Stillinger–Weber or Tersoff; LAMMPS | crystals and liquids |
| `hnemd` | every order, under a field small enough to stay linear | one run per direction, faster than Green–Kubo | EAM, a pair potential, NEP, MIRAP of at most one message layer, Stillinger–Weber or Tersoff | crystals |
| `nemd` | every order, across a finite length | a long box between baths; its conductivity grows with length | any | nanostructures and interfaces, length-dependent conductivity |

The three dynamic methods treat the atoms as classical. Below the Debye temperature,
where the occupations of the phonons are quantum, the relaxation-time conductivity holds
them and the dynamics do not.

## What comes out

Each call returns a result object with arrays and polars tables, ready for
[figures](../analysis/visualization/plots.md) and [fits](../analysis/fitting/curve-fitting.md).
The examples compute several properties together:
[elastic anisotropy](../examples/elastic-anisotropy.md),
[defect energies](../examples/defect-energies.md) and
[a potential from DFT](../examples/dft-potential.md).
