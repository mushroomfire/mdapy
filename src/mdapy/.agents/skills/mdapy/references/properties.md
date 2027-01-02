# Properties of materials

Read this before computing defect energies, elastic constants, phonons or thermal properties.
All take a calculator, potential or DFT, so check the potential first.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import (
    stacking_fault_energy,
    surface_energy,
    vacancy_formation_energy,
)
from mdapy.properties.elastic import elastic_constants
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu"])
cell = minimize(
    build_crystal("fcc", 3.6, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
a = cell.box.lengths[0]  # Å: build every other structure with this one
```

## Defects

```python
crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
vacancy = vacancy_formation_energy(crystal, potential)  # of the PERFECT crystal
vacancy.energy  # eV

layers = build_crystal(
    "fcc",
    a,
    elements="Cu",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(1, 1, 6),
)
surface = surface_energy(layers, potential)  # J/m², of (111), the plane normal to z

partial = [a / np.sqrt(6), 0.0, 0.0]  # Å, a/6[11-2]: it leads to the intrinsic fault
curve = stacking_fault_energy(layers, potential, partial, points=11)
intrinsic = curve.energy[-1]  # J/m², the end of the vector
unstable = curve.energy.max()  # the top on the way there
```

- These functions make the defect themselves: give them the perfect crystal, without vacuum.
- `stacking_fault_energy` takes a **slip vector in Å** in the plane normal to z, not a Miller
  direction, and returns the energy at `points` steps from 0 to that vector. In fcc with x along
  [11-2] and z along [111], +a/√6 along x is the intrinsic fault; −a/√6 puts atoms on top of
  each other, an energy some twenty times higher.
- J/m² × 1000 is mJ/m². Fault energies of metals are 10 to 200 mJ/m²; a result far outside
  has a wrong vector, plane or sign, or a potential not made for faults. Many are not.
- Repeat with more layers. With `EAM.zhou` for an fcc metal the value never settles: its cutoff
  lies on a shell of neighbors, so the crystal gains energy by a tiny strain, the more the larger
  the cell (24.5, 22.2 and 20.0 mJ/m² for 6, 14 and 30 cells of copper here). For defects and
  elastic constants of fcc metals take a smooth potential from a file.
- A defect with a charge needs corrections: `properties/charged-defects.md`.

## Elastic constants and phonons

```python
elastic = elastic_constants(cell, potential)
c = elastic.constants  # (6, 6) GPa; C11 = c[0, 0], C12 = c[0, 1], C44 = c[3, 3]
elastic.bulk_modulus(), elastic.young_modulus([1, 1, 1])
assert c[0, 0] > abs(c[0, 1]) and c[3, 3] > 0  # a stable cubic crystal

vibrations = phonons(primitive_cell(cell), potential)
vibrations.frequencies([0.5, 0.5, 0.5])  # THz; negative ones stand for imaginary
thermal = vibrations.thermal([300.0])  # free energy, entropy, heat capacity
```

- Both are of the crystal as given: relax it with `cell="full", max_stress=1e-4` first.
- The axes of the constants are x, y, z of the box. For those of the tables, build the crystal
  along its cube axes.
- An imaginary frequency means an unstable structure, an unrelaxed one or a supercell too
  small. Find out which before reporting it.
- Under pressure: `pressure_elastic_constants(cell, potential, [0, 20, 40])`, with
  `stability_limits()`; how the constants change with pressure, from the crystal at rest:
  `third_order_elastic_constants(cell, potential).pressure_derivatives()`.
- At a temperature: `md_elastic_constants` (dynamics, with errors), or `quasi_harmonic` and
  `thermal_elastic_constants`, which hold well below melting only.

## Temperature

- Equation of state: compute the energy at 7 or more volumes within some 6 % of the lowest, then
  `mdapy.fitting.fit_eos(volumes, energies)`: `v0` in Å³ and `b0` in GPa.
- `quasi_harmonic(cell, potential, temperatures)`: thermal expansion, bulk modulus, heat capacity.
- `melting_point(crystal, potential, guess)`: a solid and a liquid side by side. Heating a
  crystal until it melts gives a temperature some 20 % too high.
- `free_energy`, phase diagrams, `thermal_conductivity`, `green_kubo`, `nemd`: long runs; read
  their pages, linked from `properties/index.md`, and plan their cost before starting them.

## More properties

Phonons beyond the above and transport: [phonons.md](phonons.md). Electrons and magnetism:
[electrons.md](electrons.md). Positrons: [experiments.md](experiments.md).

| What | Function (`mdapy.properties.*`) | Page |
|---|---|---|
| self-interstitial; gamma surface | `interstitial_formation_energy`, `gamma_surface` | `properties/defect-energies.md` |
| fault free energy at T | `stacking_fault_free_energy` | `properties/stacking-fault-temperature.md` |
| grain boundary energy; search with annealing | `grain_boundary_energy`, `grain_boundary_search` | `properties/grain-boundary-search.md` |
| dislocation core: model; few atoms with a flexible boundary (DFT too) | `peierls_nabarro`; `relax_dislocation` | `properties/peierls-nabarro.md`, `properties/flexible-boundary.md` |
| elastic dipole, activation volume | `elastic_dipole`, `activation_volume` | `properties/elastic-dipole.md`, `properties/activation-volume.md` |
| charged defects (DFT) | `defect_formation_energy`, `finite_size_correction`, `charge_transition_levels`, `band_filling` | `properties/charged-defects.md` |
| light of defects (DFT) | `huang_rhys`, `configuration_coordinate`, `configuration_displacement` | `properties/luminescence.md` |
| elastic constants under pressure, of third order | `pressure_elastic_constants`, `third_order_elastic_constants` | `properties/elastic-pressure.md` |
| chemical potential of a dissolved element by insertion, for solubility (any calculator, fast with `EAM`, `NEP`, `MIRAP`) | `insertion_chemical_potential` | `properties/insertion.md` |
| chemical potential of an atom in H2, N2, O2, He, Ne, Ar gas | `gas_chemical_potential` | `properties/insertion.md` |
| chemical potential difference of an alloy (`EAM`, `NEP`, `MIRAP`; processor, GPU) | `chemical_potential_difference` | `properties/chemical-potential.md` |
| phase boundary of an alloy of two elements, both solid, started from a pure or ordered crystal of known free energy (`EAM`, `NEP`, `MIRAP`; processor, GPU) | `alloy_free_energy` of each phase, `crossing`, then `follow_phase_boundary` along the temperature | `properties/alloy-phase-boundaries.md` |
| phase diagrams | `binary_phase_diagram`, `pressure_temperature_diagram` | `properties/phase-diagram.md`, `properties/pressure-temperature.md` |
| stable phases at 0 K of any number of elements, energy above the hull, chemical potentials of a phase (`region.rich(element)` for `defect_formation_energy`) | `phase_stability` of Systems with `info["energy"]` or (composition, total energy) pairs, then `stability_region`; `plot.convex_hull`, `plot.stability_region` | `properties/phase-stability.md` |
| Hugoniot from equilibrium runs | `shock_hugoniot` | `properties/shock-hugoniot.md` |

- A gliding dislocation may leave the middle of the cylinder of `relax_dislocation`: check.
  The Peierls stress of `peierls_nabarro` is an order of magnitude only.
- Result classes: `GrainBoundaryStructure`, `ElasticResult`, `SheetElasticResult`,
  `MeltingAttempt`, `TieLine` and others, returned by these functions.
