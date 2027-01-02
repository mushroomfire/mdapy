# Monte Carlo, saddle points and rare events

Read this before arranging the elements of an alloy, finding events or crossing barriers that
molecular dynamics does not cross, and for radiation damage over years. Overview: `simulation/monte-carlo.md`.

| What | Function | Runs on | Page |
|---|---|---|---|
| equilibrium arrangement of the elements on fixed positions | `mdapy.simulation.monte_carlo.swap_monte_carlo` | processor, GPU; `EAM`, `NEP`, `MIRAP` without message layers | `simulation/swap-monte-carlo.md` |
| the same while the atoms move and the box expands | `mdapy.simulation.controls.SwapAtoms` | as above, in molecular dynamics | `simulation/swap-monte-carlo.md` |
| composition at given chemical potentials, or a fraction held and its chemical potential | `mdapy.simulation.monte_carlo.semi_grand_monte_carlo` | processor, GPU; `EAM`, `NEP`, `MIRAP` without message layers and experts | `simulation/semi-grand-monte-carlo.md` |
| the same while the atoms move and the box expands | `mdapy.simulation.controls.ChangeElements` | as above, in molecular dynamics | `simulation/semi-grand-monte-carlo.md` |
| magnetization, susceptibility, heat capacity, Binder cumulant of a magnet at rest | `mdapy.simulation.monte_carlo.spin_monte_carlo` | processor, GPU; `SpinHamiltonian` only | `simulation/spin-monte-carlo.md` |
| anisotropy of a magnet at a temperature | the same with `direction`, its `torque` | as above | `simulation/spin-monte-carlo.md` |
| number of atoms at a given chemical potential, adsorbed or dissolved in a rigid host | `mdapy.simulation.monte_carlo.grand_canonical_monte_carlo` | processor, GPU; any calculator without moments, fast with `EAM`, `NEP`, `MIRAP` | `simulation/grand-canonical-monte-carlo.md` |
| the same while the atoms move, such as hydrogen in a metal | `mdapy.simulation.controls.ExchangeAtoms` | processor, one GPU, one process; `EAM`, `NEP`, `MIRAP` without message layers and experts, in molecular dynamics | `simulation/grand-canonical-monte-carlo.md` |
| relax and mix at a temperature, moves drawn towards the forces | `mdapy.simulation.monte_carlo.force_bias_monte_carlo` | processor, GPU; any calculator without moments | `simulation/force-bias.md` |
| the same between the steps, as between arrivals on a film | `mdapy.simulation.controls.ForceBias` | as above, many processes too, in molecular dynamics | `simulation/force-bias.md` |
| events out of a state, with barriers | `mdapy.simulation.monte_carlo.find_events` | processor, GPU potential; any calculator | `simulation/kinetic-monte-carlo.md` |
| long times of rare jumps | `mdapy.simulation.monte_carlo.kinetic_monte_carlo` | as above | `simulation/kinetic-monte-carlo.md` |
| ordering or precipitation of an fcc, bcc or hcp alloy with time, by the jumps of one vacancy | `mdapy.simulation.monte_carlo.vacancy_monte_carlo`, barriers from `fit_vacancy_jumps` or `VacancyJumpModel` | processor, one thread; the fit with any calculator | `simulation/vacancy-monte-carlo.md` |
| replica exchange | `mdapy.simulation.ParallelTempering`, `mdapy.simulation.temperature_ladder` | processor, GPU potential, many processes; any calculator | `simulation/parallel-tempering.md` |
| saddle point from one state | `mdapy.simulation.dimer` | processor, GPU potential; any calculator | `simulation/dimer.md` |
| path between two states | `mdapy.simulation.neb` | any calculator | `simulation/neb.md` |
| rate of an event (harmonic) | `mdapy.properties.transport.vineyard_rate` | any calculator | `simulation/transition-rates.md` |
| voids and loops under irradiation or annealing, hours to years, without atoms | `mdapy.simulation.rate_theory.cluster_dynamics` | processor, no calculator | `simulation/cluster-dynamics.md` |
| the same with a place for each defect: annealing of cascades, thin films, seconds to hours | `mdapy.simulation.monte_carlo.object_monte_carlo`, events as `DamageEvents` | processor, one thread per run; no calculator | `simulation/object-monte-carlo.md` |

- Only kinetic Monte Carlo gives a time. Swaps, also between neighbors (`max_distance`), reach
  equilibrium on a way that is no path in time: never read swaps or moves as seconds.
- `swaps` counts swaps drawn; in large systems some are dropped, and `attempted` is the number computed.
- `chemical_potentials` are whole ones with the masses, as `free_energy` gives them; LAMMPS leaves
  the masses out. With `fractions` and `stiffness`, `measured_chemical_potentials` belongs to the
  fraction found, `fractions` of the result, not to the target.
- Elements of different size need `ChangeElements`: on fixed places the solubility is far off.
- `spin_monte_carlo`: give temperatures from high to low. J counts each pair twice, so a J that counts
  it once is halved. A Curie temperature comes from two box sizes with
  `mdapy.properties.magnetism.binder_crossing(samples, atoms=..., skip=0.0)`, `samples` being
  `{(size, temperature): moments}` from `result.magnetization`. With `direction`, trust no row whose
  `effective_share` is below 0.5.
- For atoms that come and go, `chemical_potential` is that of `gas_chemical_potential` or of
  `insertion_chemical_potential`, both in `mdapy.properties.thermodynamics`, with the energies of
  the same potential. `min_distance` must stay below the distances in equilibrium (hydrogen in
  metals 1.2 to 1.4 Å). Raise `trials` while `removal_acceptance` is a few percent.
- Force-bias moves sample a temperature above the one given: try some values of `max_move` for a
  few hundred moves and keep the largest whose `sampled_temperature` is acceptable. In copper at
  300 K, 0.05 Å gives 316 K and 0.15 Å 470 K. During a relaxation the value means nothing.
- `kinetic_monte_carlo` may miss an event that searches rarely find, whatever its confidence.
- When a walk jumps back and forth over a low barrier, give `basins=5`: groups of such states are left in one
  step, exactly. Then `states[i]` is not the state that step i left: use
  `walk.catalogs[walk.left[i]].events[int(walk.events[i])]`, and average over time with `walk.occupation`.
- `vacancy_monte_carlo` needs a whole periodic crystal with exactly one vacant site
  (`add_vacancies(alloy, atoms=[0])`). Its `time` is in seconds and inversely proportional to
  `vacancy_concentration`, vacancies per site of the alloy, or with `matrix="Al"` of the pure matrix
  of a dilute alloy. Look at `model.fit.error` first, and at `raised`, which must stay near 0. Fit
  at the composition, volume and c/a of the run. In hcp, barriers and prefactors are two numbers an
  element, for jumps in the basal plane and out of it. Pass a result in place of the system to go on.
  When the time and the energy hardly change over many jumps, as in Ni-Al below 600 K, give
  `basins=True`. `jumps` then counts steps and `jumps_Ni` and so on all jumps. Ordinary diffusion is
  slower with it.
- Parallel tempering needs more replicas as the system grows: tens to thousands of atoms.

```python
import numpy as np
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.identify import CommonNeighborAnalysis
from mdapy.simulation.monte_carlo import swap_monte_carlo

potential = EAM.zhou(["Cu", "Au"])
alloy = random_alloy(
    build_crystal("fcc", 3.9, repeat=(4, 4, 4)), {"Cu": 0.75, "Au": 0.25}, seed=1
)
done = swap_monte_carlo(alloy, potential, temperature=600.0, swaps=2000, seed=1)
ordered = done.system  # the composition and positions are those of alloy
done.attempted  # swaps whose energy was computed
```

```python
from mdapy.build import add_vacancies
from mdapy.simulation.monte_carlo import fit_vacancy_jumps, vacancy_monte_carlo

model = fit_vacancy_jumps(
    alloy, potential, temperature=600.0, jumps=20, shells=1
)  # 300 or more
aged = vacancy_monte_carlo(
    add_vacancies(alloy, atoms=[0]), model, temperature=600.0, jumps=10_000,
    vacancy_concentration=1e-8,
)  # fmt: skip
aged.time, aged.system  # s, and the atoms then
```

```python
from mdapy.simulation.monte_carlo import semi_grand_monte_carlo

held = semi_grand_monte_carlo(
    alloy, potential, temperature=1000.0, changes=50_000, equilibration=10_000,
    chemical_potentials={"Cu": 0.0, "Au": 0.0}, fractions={"Au": 0.3}, stiffness=5.0,
)  # fmt: skip
held.fractions["Au"], held.measured_chemical_potentials["Au"]  # eV, of Au minus Cu
```

```python
from mdapy.calculators import LennardJones
from mdapy.properties.thermodynamics import gas_chemical_potential
from mdapy.simulation.monte_carlo import grand_canonical_monte_carlo

pair = LennardJones({"Cu": (0.0155, 2.34), "Ar": (0.0103, 3.40)}, cutoff=8.5)
mu = gas_chemical_potential("Ar", 90.0, 1e-4, energy=0.0)  # 1 bar; energy: one alone
host = build_crystal("sc", 5.0, elements="Cu", repeat=(4, 4, 4))
filled = grand_canonical_monte_carlo(
    host, pair, element="Ar", chemical_potential=mu, temperature=90.0, rounds=20,
    trials=50, min_distance=2.5, seed=1,
)  # fmt: skip
filled.atoms, filled.atoms_error  # mean number of argon atoms
```

`find_events`, `kinetic_monte_carlo` and `dimer` start from a relaxed state. For free energies
and phase boundaries of an alloy use `alloy_free_energy` and `follow_phase_boundary`, which change
elements during molecular dynamics; `chemical_potential_difference` reads equilibrium
configurations: [properties.md](properties.md).

`cluster_dynamics` and `object_monte_carlo` need energies and barriers, not a potential. Time is in
**seconds**, dose in dpa, prefactors in Å²/ps, dislocation density in 1/Å² (1e14 m⁻² is 1e-6):

```python
from mdapy.simulation.rate_theory import (
    DefectClusters, Stage, capillary_law, cluster_dynamics,
)  # fmt: skip

vacancies = DefectClusters(
    energies=[1.73], law=capillary_law(1.656, 11.8), prefactors=10.0, barriers=[0.67],
    production=[1.0], largest=30_000_000,
)  # fmt: skip
interstitials = DefectClusters(
    [4.0], prefactors=10.0, barriers=[0.34], production=[1.0]
)
damage = cluster_dynamics(
    vacancies, interstitials, [Stage(1e4, 575.0, 1e-3), Stage(3600.0, (575.0, 900.0))],
    volume=11.8, contact=3.7, dislocation_density=5e-7, dislocation_efficiency=(1.36, 1.43),
)  # fmt: skip
damage.density("vacancies", 2)[-1], damage.swelling()[-1]  # voids per Å³; 0.01 is 1 %
```

- Sizes are signed: −n is n vacancies. `energies` are formation energies, not binding energies; results depend
  exponentially on them. Loops: `shape="loop"`, `burgers`, `mdapy.simulation.rate_theory.loop_law`. Voids grow only
  if dislocations prefer interstitials: the second `dislocation_efficiency` larger.
- `object_monte_carlo` takes the same clusters, stages and keywords, with `box=(Lx, Ly, Lz)` in Å or `thickness=`.
  `source=DamageEvents([(places, sizes)], displacements=20.0)` irradiates; `initial=(places, sizes)` and no dose anneal
  one cascade, and `ObjectMonteCarloResult.production` of it is the `production` for `cluster_dynamics`. Give sinks.
