# Monte Carlo, saddle points and rare events

Read this before arranging the elements of an alloy, finding events or crossing barriers that
molecular dynamics does not cross. Overview: `simulation/monte-carlo.md`.

| What | Function | Runs on | Page |
|---|---|---|---|
| equilibrium arrangement of the elements on fixed positions | `mdapy.simulation.monte_carlo.swap_monte_carlo` | processor, GPU; `EAM`, `NEP`, `MIRAP` without message layers | `simulation/swap-monte-carlo.md` |
| the same while the atoms move and the box expands | `mdapy.simulation.controls.SwapAtoms` | as above, in molecular dynamics | `simulation/swap-monte-carlo.md` |
| events out of a state, with barriers | `mdapy.simulation.monte_carlo.find_events` | processor, GPU potential; any calculator | `simulation/kinetic-monte-carlo.md` |
| long times of rare jumps | `mdapy.simulation.monte_carlo.kinetic_monte_carlo` | as above | `simulation/kinetic-monte-carlo.md` |
| replica exchange | `mdapy.simulation.ParallelTempering`, `mdapy.simulation.temperature_ladder` | processor, GPU potential, many processes; any calculator | `simulation/parallel-tempering.md` |
| saddle point from one state | `mdapy.simulation.dimer` | processor, GPU potential; any calculator | `simulation/dimer.md` |
| path between two states | `mdapy.simulation.neb` | any calculator | `simulation/neb.md` |
| rate of an event (harmonic) | `mdapy.properties.transport.vineyard_rate` | any calculator | `simulation/transition-rates.md` |

- Only kinetic Monte Carlo gives a time. Swaps, also between neighbors (`max_distance`), reach
  equilibrium on a way that is no path in time: never read swaps as seconds.
- `swaps` counts swaps drawn; in large systems some are dropped, and `attempted` is the number
  computed.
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

`find_events`, `kinetic_monte_carlo` and `dimer` start from a relaxed state. For free energies
of an alloy, `chemical_potential_difference` reads equilibrium configurations:
[properties.md](properties.md).
