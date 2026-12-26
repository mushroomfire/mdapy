# Saddle points from one state

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) with a potential there · any calculator</p>

To find the saddle point of an event, the [nudged elastic band](neb.md) needs the state
before and the state after it. Often you do not know where the event leads. `dimer` needs
only the initial state. It starts near a minimum, climbs out of it along the direction in
which the energy rises most gently, and stops at a saddle point. It uses the dimer method of
[Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999), which works with
the forces alone. From the saddle point and the minimum,
[`vineyard_rate`](transition-rates.md) computes the rate of the event.

The example is a vacancy in copper. One of its neighbors is pushed a little toward the empty
site, and the search starts from there:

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

*Energy above the minimum during the search. It ends at 0.551 eV, the barrier of the jump.*

In the first steps the energy still curves upward along the dimer, so the dimer goes
straight up. After that it climbs along its own direction and relaxes in all others. At the
saddle point, the atom squeezes between the four atoms that are neighbors of both its own
site and the empty one. The [nudged elastic band](neb.md) finds the same barrier of 0.551 eV
for this jump with Zhou's EAM.

## Finding several events

The dimer usually finds the saddle point closest to its start and to its first direction. If
you know which event you want, start along the displacement that leads to it, as in the
example above. If you do not, start from random pushes of the atoms near a defect. Each
search then finds one way out of the state:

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

Every search found a jump of a neighbor into the vacancy, and the four searches found three
different neighbors. Several searches can lead to the same saddle point. Two results
describe the same event when their `energy`, positions and `mode` agree.
[`find_events`](kinetic-monte-carlo.md) runs such searches and compares their results for
you.

## Parameters

`mdapy.simulation.dimer(system, calculator, *, mode=None, seed=0, separation=0.01, max_force=0.01, max_steps=1000, max_step=0.1, timestep=0.001, turns=4, callback=None, log=None, log_every=10)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the starting configuration, usually a minimum with some atoms displaced, with a `mass` or an `element` column. To keep atoms still along some directions, for example far from a defect in a large cell, add a `movable` column, (N, 3) bool, that is False there |
| `calculator` | `Calculator` | | | computes the energy and the forces |
| `mode` | (N, 3) float64 | `None` | | the starting direction of the dimer, of any length. The displacement that led away from the minimum is a good choice. `None` means a random direction |
| `seed` | int32 | 0 | | seed of the random starting direction |
| `separation` | float64 | 0.01 | Å | the distance between the middle of the dimer and its far image. The error of the direction and the curvature at the saddle point falls with its square, until the rounding of the forces dominates |
| `max_force` | float64 | 0.01 | eV/Å | the search has converged when the force on every atom is smaller than this and the curvature along the dimer is negative |
| `max_steps` | int32 | 1000 | | largest number of steps |
| `max_step` | float64 | 0.1 | Å | the largest distance that an atom moves along x, y or z in one step. While the curvature is positive, every step is this long |
| `timestep` | float64 | 0.001 | ps | the first time step of FIRE |
| `turns` | int32 | 4 | | the largest number of turns of the dimer in one step. Each turn computes the forces once more |
| `callback` | callable | `None` | | a function called after each step as `callback(step, system, energy, curvature, max_force)`, where `system` is the middle of the dimer. If it returns True the search stops |
| `log` | str, path or stream | `None` | | a file, which is overwritten, or a stream to write a log to, in the format of the [log of molecular dynamics](records.md#log). See [The log](#the-log) |
| `log_every` | int32 | 10 | | number of steps between two rows of the log |

### The log

The log starts with a heading and ends with a line that says how the search ended. Every
`log_every` steps, and at the last step, it has a row with `step`, `max_force` (eV/Å),
`energy` (eV), `curvature` (eV/Å²), `turns` and `wall` (s).

## Results

`dimer` returns a `DimerResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the last configuration, which is the saddle point if the search converged, with the `forces` of the calculator as a column and its `energy` in `info` |
| `energy` | float64 | the energy of this configuration in eV |
| `mode` | (N, 3) float64 | the direction of the dimer, of unit length. Along it the curvature of the energy is lowest, and at the saddle point the energy is at a maximum along it |
| `curvature` | float64 | the curvature of the energy along `mode` in eV/Å², negative at a saddle point |
| `converged` | bool | whether the force on every atom is below `max_force` and the curvature is negative |
| `steps` | int32 | number of steps taken |
| `max_force` | float64 | largest force on an atom, in eV/Å |
| `computations` | int32 | how many times the energy and the forces were computed, for all images of the dimer |

## The dimer

The dimer consists of two images. One is its middle, where the atoms are. The other is the
far image, which is a `separation` away along the direction of the dimer. Each step has two
parts.

**Turning.** From the forces on both images, the dimer turns toward the direction of lowest
curvature. This is the direction in which the energy curves upward most gently, or downward
most steeply. Each turn computes the far image once more at a trial angle and fits the
curvature as a function of the angle ([Heyden et al.
2005](../reference/references.md#heyden2005)). It is conjugate to the turns before it.

**Moving.** What happens next depends on the curvature along the dimer:

- If it is positive, the atoms are still in the well of the minimum. The dimer moves up
  along its direction by `max_step`.
- If it is negative, the dimer moves by FIRE, with the part of the force along the dimer
  reversed. It goes up along the dimer and down in every other direction, until no force
  acts any more. This point is a maximum along the dimer and a minimum across it, which is
  the saddle point.

After the search has converged, the dimer turns up to 20 times more, now with a near image
on its other side computed too. The direction and the curvature at the saddle point are
therefore accurate to second order in the `separation`.

**Cost.** Each step computes the forces at the middle, at the far image, and once for each
turn. The final turns after convergence compute two images each. The search of the first
example needed about 460 computations in 109 steps.

## Errors

`dimer` raises `InvalidParameter` when

- `separation`, `max_force`, `max_step` or `timestep` is not positive, or `max_steps` is
  negative;
- `turns` or `log_every` is not a positive integer;
- `mode` has the wrong shape, is not finite, or has no part along the directions in which
  the atoms may move;
- the calculator does not compute energies and forces;
- the log cannot be written.

It raises [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)
when the system has neither masses nor elements, and
[`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) when an
energy or a force is not finite.

!!! quote "Please cite"
    [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999), and for the
    turns [Heyden et al. (2005)](../reference/references.md#heyden2005).
