# Saddle points from one state

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) with a potential there · any calculator</p>

`mdapy.simulation.dimer(system, calculator, *, mode=None, seed=0, separation=0.01,
max_force=0.01, max_steps=1000, max_step=0.1, timestep=0.001, turns=4, callback=None,
log=None, log_every=10)` finds a saddle point of the energy near a configuration with
the dimer method of [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999),
from the forces alone. Unlike the [nudged elastic band](neb.md), it needs no final
state: started near a minimum, it climbs out of it along the direction in which the
energy rises most gently, and finds the saddle point of a way out that is not known
beforehand. Its saddle point and the minimum give the rate of the event with
[`vineyard_rate`](transition-rates.md).

A vacancy in copper, with one of its neighbors pushed a little toward the empty site:

```python
import numpy as np
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import dimer, minimize
from mdapy.visualization import plot

potential = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
relaxed = minimize(add_vacancies(crystal, atoms=[0]), potential, max_force=1e-4)
x = relaxed.system["positions"]

# a neighbor of the empty site at the origin, pushed a twentieth of the way into it
neighbor = np.argmin(np.linalg.norm(x - [a / 2, a / 2, 0.0], axis=1))
hop = np.zeros_like(x)
hop[neighbor] = -x[neighbor]
start = relaxed.system.with_columns(positions=x + hop / 20)

energies = []


def record(step, system, energy, curvature, max_force):
    energies.append(energy)


saddle = dimer(start, potential, mode=hop, max_force=1e-4, callback=record)
print(f"{saddle.energy - relaxed.energy:.3f} eV after {saddle.steps} steps")
# 0.551 eV after 109 steps
print(f"curvature {saddle.curvature:.2f} eV/Å²")  # curvature -1.08 eV/Å²

with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(np.arange(1, len(energies) + 1), np.array(energies) - relaxed.energy)
    ax.set_xlabel("Step")
    ax.set_ylabel("Energy above the minimum (eV)")
    plot.save(fig, "images/dimer", formats=("png",))
```

![The energy along the search of the dimer](images/dimer.png)

*The energy along the search, from the pushed neighbor to the saddle point where it
squeezes between the four atoms that neighbor both its site and the empty one:
0.551 eV with Zhou's EAM, the barrier of the [nudged elastic band](neb.md) of the same
hop. The dimer first steps up along itself, where the energy curves upward, then climbs
along it and relaxes across it.*

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the configuration to start from, usually a minimum with some atoms displaced; a `mass` or an `element` column; a `movable` column, (N, 3) bool, keeps each atom still along the directions where it is False |
| `calculator` | `Calculator` | | | computes energies and forces |
| `mode` | (N, 3) float64 | `None` | | the direction of the dimer to start from, of any length; the displacement that led away from the minimum is a good one; by default a random direction of `seed` |
| `seed` | int32 | 0 | | seed of the random direction to start from |
| `separation` | float64 | 0.01 | Å | distance between the middle of the dimer and its far image |
| `max_force` | float64 | 0.01 | eV/Å | converged when no force on an atom exceeds it and the curvature along the dimer is negative |
| `max_steps` | int32 | 1000 | | largest number of steps |
| `max_step` | float64 | 0.1 | Å | an atom goes at most this far along x, y or z in one step; where the curvature is positive, each step goes this far |
| `timestep` | float64 | 0.001 | ps | first time step of the FIRE dynamics |
| `turns` | int32 | 4 | | largest number of turns of the dimer at each step, each computing the forces once more |
| `callback` | callable | `None` | | called after each step as `callback(step, system, energy, curvature, max_force)`, with the middle of the dimer as a `System`; returning True stops it |
| `log` | str, path or stream | `None` | | writes the search to this file, which it overwrites, or to this stream, as the [log of molecular dynamics](records.md#log) does: a heading, then `step`, `max_force` (eV/Å), `energy` (eV), `curvature` (eV/Å²), `turns` and `wall` (s) every `log_every` steps and at the last, and how it ended |
| `log_every` | int32 | 10 | | writes a row to the log every this many steps |

It returns a `DimerResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the last configuration, on the saddle point when converged, with the `forces` of the calculator as a column and its `energy` in `info` |
| `energy` | float64 | its energy in eV |
| `mode` | (N, 3) float64 | the direction of the dimer, of unit length: the direction of lowest curvature of the energy, along which the saddle point is a maximum |
| `curvature` | float64 | curvature of the energy along `mode`, in eV/Å²; negative at a saddle point |
| `converged` | bool | whether no force on an atom exceeds `max_force` and the curvature is negative |
| `steps` | int32 | number of steps taken |
| `max_force` | float64 | largest force on an atom, in eV/Å |
| `computations` | int32 | number of energies and forces computed: of the middle and the far image of the dimer, and at the saddle point of both images |

## The dimer

The dimer is two images a `separation` apart: its middle, where the atoms are, and a
far image along its direction. From the forces on both, it turns toward the direction
in which the energy curves most gently upward, or most steeply downward, which is
the direction of lowest curvature: at each turn one more computation of the far
image, at a trial angle, and the curvature fitted as a function of the angle
([Heyden et al. 2005](../reference/references.md#heyden2005)), each turn conjugate to
those before it. Then the middle steps. Where the curvature along the dimer is
positive, still in the well of a minimum, it steps up along the dimer by `max_step`.
Where it is negative, past the inflection, it moves by FIRE on the force with its part
along the dimer reversed: up along the dimer and down in every other direction, to a
point where no force acts, a maximum along the dimer and a minimum across it. At that
saddle point the dimer turns once more with a near image computed too, so that its
direction and curvature are those of the saddle point to the second order in the
separation.

The dimer finds the saddle point nearest its start, along its first direction. Started
along the displacement that leads away from the minimum, as the hop above, it finds the
saddle point of that event. Started from random pushes of the atoms near a defect, each
search finds a way out, which is how the events of a state whose neighbors are not
known are found, and what [`find_events`](kinetic-monte-carlo.md) does by itself:

```python
# the twelve atoms around the empty site, each pushed at random
near = np.linalg.norm(relaxed.system.box.minimum_image(x), axis=1) < 3.0
for seed in range(4):
    push = np.random.default_rng(seed).normal(0.0, 0.1, x.shape) * near[:, None]
    found = dimer(relaxed.system.with_columns(positions=x + push), potential,
                  mode=push, max_force=1e-4)  # fmt: skip
    moved = np.linalg.norm(found.system["positions"] - x, axis=1)
    print(f"atom {moved.argmax()}: {found.energy - relaxed.energy:.3f} eV")
# atom 251: 0.551 eV
# atom 31: 0.551 eV
# atom 27: 0.551 eV
# atom 31: 0.551 eV
```

Each push led to a hop of a neighbor into the vacancy, three different neighbors among
the four searches. Several searches can find the same saddle point; a saddle point
whose `energy`, positions and `mode` match one found before is the same event.

A smaller `separation` gives the curvature and the direction more accurately, with an
error that falls as its square, until the rounding of the forces takes over. Each step
costs one computation of the middle and one more for each turn, at most `turns`; the
search above computed 461 times in 109 steps. Atoms held with `movable`, as those far
from a defect in a large cell, take no part in the dimer and stay where they are.

`dimer` raises `InvalidParameter` for a non-positive `separation`, `max_force`,
`max_step` or `timestep`, a negative `max_steps`, a `turns` or `log_every` that is not a
positive integer, a `mode` of another shape, not finite or with no part along the
directions the atoms may move, a calculator that does not compute energies and forces,
or a `log` that cannot be written;
[`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty) for a
system with neither masses nor elements; and
[`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) when
an energy or a force is not finite.

!!! quote "Please cite"
    [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999), and for the turns [Heyden et al. (2005)](../reference/references.md#heyden2005).
