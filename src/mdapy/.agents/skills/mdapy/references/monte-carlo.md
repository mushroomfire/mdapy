# Monte Carlo, saddle points and rare events

Read this before arranging the elements of an alloy, finding events or crossing barriers that
molecular dynamics does not cross. Overview: `simulation/monte-carlo.md`.

| What | Function | Runs on | Page |
|---|---|---|---|
| equilibrium arrangement of the elements on fixed positions | `mdapy.simulation.monte_carlo.swap_monte_carlo` | processor, GPU; `EAM`, `NEP`, `MIRAP` without message layers | `simulation/swap-monte-carlo.md` |
| the same while the atoms move and the box expands | `mdapy.simulation.controls.SwapAtoms` | as above, in molecular dynamics | `simulation/swap-monte-carlo.md` |
| composition at given chemical potentials, or a fraction held and its chemical potential | `mdapy.simulation.monte_carlo.semi_grand_monte_carlo` | processor, GPU; `EAM`, `NEP`, `MIRAP` without message layers and experts | `simulation/semi-grand-monte-carlo.md` |
| the same while the atoms move and the box expands | `mdapy.simulation.controls.ChangeElements` | as above, in molecular dynamics | `simulation/semi-grand-monte-carlo.md` |
| magnetization, susceptibility, heat capacity, Binder cumulant of a magnet at rest | `mdapy.simulation.monte_carlo.spin_monte_carlo` | processor, GPU; `SpinHamiltonian` only | `simulation/spin-monte-carlo.md` |
| anisotropy of a magnet at a temperature | the same with `direction`, its `torque` | as above | `simulation/spin-monte-carlo.md` |
| relax and mix at a temperature, moves drawn towards the forces | `mdapy.simulation.monte_carlo.force_bias_monte_carlo` | processor, GPU; any calculator without moments | `simulation/force-bias.md` |
| the same between the steps, as between arrivals on a film | `mdapy.simulation.controls.ForceBias` | as above, many processes too, in molecular dynamics | `simulation/force-bias.md` |
| events out of a state, with barriers | `mdapy.simulation.monte_carlo.find_events` | processor, GPU potential; any calculator | `simulation/kinetic-monte-carlo.md` |
| long times of rare jumps | `mdapy.simulation.monte_carlo.kinetic_monte_carlo` | as above | `simulation/kinetic-monte-carlo.md` |
| replica exchange | `mdapy.simulation.ParallelTempering`, `mdapy.simulation.temperature_ladder` | processor, GPU potential, many processes; any calculator | `simulation/parallel-tempering.md` |
| saddle point from one state | `mdapy.simulation.dimer` | processor, GPU potential; any calculator | `simulation/dimer.md` |
| path between two states | `mdapy.simulation.neb` | any calculator | `simulation/neb.md` |
| rate of an event (harmonic) | `mdapy.properties.transport.vineyard_rate` | any calculator | `simulation/transition-rates.md` |

- Only kinetic Monte Carlo gives a time. Swaps, also between neighbors (`max_distance`), reach
  equilibrium on a way that is no path in time: never read swaps or moves as seconds.
- `swaps` counts swaps drawn; in large systems some are dropped, and `attempted` is the number
  computed.
- `chemical_potentials` are whole ones with the masses, as `free_energy` gives them; LAMMPS leaves
  the masses out. With `fractions` and `stiffness`, `measured_chemical_potentials` belongs to the
  fraction found, `fractions` of the result, not to the target.
- Elements of different size need `ChangeElements`: on fixed places the solubility is far off.
- `spin_monte_carlo`: give temperatures from high to low. J counts each pair twice, so a J that counts
  it once is halved. A Curie temperature comes from two box sizes with
  `mdapy.properties.magnetism.binder_crossing(samples, atoms=..., skip=0.0)`, `samples` being
  `{(size, temperature): moments}` from `result.magnetization`. With `direction`, trust no row whose
  `effective_share` is below 0.5.
- Force-bias moves sample a temperature above the one given: try some values of `max_move` for a
  few hundred moves and keep the largest whose `sampled_temperature` is acceptable. In copper at
  300 K, 0.05 Å gives 316 K and 0.15 Å 470 K. During a relaxation the value means nothing.
- `kinetic_monte_carlo` may miss an event that searches rarely find, whatever its confidence.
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
from mdapy.simulation.monte_carlo import semi_grand_monte_carlo

held = semi_grand_monte_carlo(
    alloy, potential, temperature=1000.0, changes=50_000, equilibration=10_000,
    chemical_potentials={"Cu": 0.0, "Au": 0.0}, fractions={"Au": 0.3}, stiffness=5.0,
)  # fmt: skip
held.fractions["Au"], held.measured_chemical_potentials["Au"]  # eV, of Au minus Cu
```

`find_events`, `kinetic_monte_carlo` and `dimer` start from a relaxed state. For free energies
and phase boundaries of an alloy use `alloy_free_energy` and `follow_phase_boundary`, which change
elements during molecular dynamics; `chemical_potential_difference` reads equilibrium
configurations: [properties.md](properties.md).
