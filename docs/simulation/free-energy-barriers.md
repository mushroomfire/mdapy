# Free energy barriers

At high temperature the atoms vibrate so strongly that the barrier of a jump, and the vibrations
around it, are no longer those of 0 K. `mdapy.properties.transport.free_energy_barrier(path,
calculator, temperature)` computes the free energy along a path between two states at a
temperature, and the rate at which the event happens, without any harmonic approximation. Use
[`vineyard_rate`](transition-rates.md) for low temperatures, where it needs far fewer
computations. In a hot, expanded crystal it can be wrong by orders of magnitude, or the state at
rest may not even be stable.

You need the path first, from [`neb`](neb.md) at 0 K, and the size of the box at the
temperature, from a short run at constant pressure. The example is a vacancy in copper at 700 K:

```python
import numpy as np
import mdapy as mp
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.transport import free_energy_barrier
from mdapy.simulation import MolecularDynamics, minimize, neb

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=3)

# a vacancy at atom 0, and its neighbor along [011] that jumps into it
positions = crystal["positions"]
neighbor = np.argmin(np.linalg.norm(positions - positions[0] - [0, 1.81, 1.81], axis=1))
jumped = positions.copy()
jumped[neighbor] = positions[0]
first = add_vacancies(crystal, atoms=[0])
second = add_vacancies(crystal.with_columns(positions=jumped), atoms=[0])
first = minimize(first, copper, max_force=1e-4).system
second = minimize(second, copper, max_force=1e-4).system
path = neb(first, second, copper, images=7)
path.barrier  # eV, 0.55 at 0 K

# the box at 700 K, from a run at zero pressure
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(1400.0, seed=1)
    md.run(5000, ensemble="npt", temperature=700.0, pressure=0.0, thermo=10)
    volume = md.thermo["volume"][200:].mean()
box = mp.Box(np.cbrt(volume))

result = free_energy_barrier(
    path, copper, 700.0, box=box, planes=11, time=10.0, recrossing=50
)
result.barrier, result.barrier_error  # eV, 0.33 and 0.01
result.rate, result.rate_error  # 1/s, 4.4e9 and 0.8e9, of this one of the twelve jumps
```

The box is small and the averages are short, so that the example runs in less than a minute. For a
result to publish, take a larger cell and the default settings or longer times.

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    x, f, error = result.distances, result.free_energy, result.free_energy_error
    ax.fill_between(x, f - error, f + error, alpha=0.3, lw=0)
    ax.plot(x, f, label="free energy, 700 K")
    x, energy = path.profile()
    ax.plot(x, energy - energy[0], "--", label="energy, 0 K")
    ax.set_xlabel("distance along the path (Å)")
    ax.set_ylabel("energy (eV)")
    ax.legend()
    plot.save(fig, "images/free-energy-barrier", formats=("png",))
```

![Free energy along the jump of a vacancy in copper](images/free-energy-barrier.png)

*Free energy along the jump of a vacancy in copper at 700 K, with its standard error as a band,
and the energy of the same path at 0 K. The expansion of the crystal and the vibrations lower the
barrier from 0.55 eV to about 0.33 eV.*

!!! warning "Use `rate`, not the barrier with an attempt frequency"
    `barrier` is a free energy, which already contains the vibrations. Do not put it into
    ν<sub>0</sub> exp(−F / k<sub>B</sub>T) with an attempt frequency from `vineyard_rate` or a
    guess of 10 THz: that counts the entropy of the vibrations twice. Its value also depends on
    the plane through the initial state. The rate does not, and `rate` is the complete answer.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `path` | `NEBResult` or sequence of `System` | | the path from `neb`, or 3 or more images in order, the first the initial state. All need the same box and an `element` or a `mass` column. Components held by a `movable` column stay in place |
| `calculator` | `Calculator` | | computes the energy and the forces. It may compute them on a GPU; the steps are taken on the processor |
| `temperature` | float64 | | in K |
| `box` | `Box` | `None` | the box at the temperature. The path is strained into it. Without it, the box of the path is kept |
| `planes` | int32 | 20 | number of planes across the path where the mean force is computed |
| `time` | float64 | 40.0 | time of the average in each plane, in ps. Five runs of the initial state take as long each |
| `recrossing` | int32 | 200 | number of crossings of the top that are followed to see which of them are events. With 0, `rate` is that of transition state theory, which is too high |
| `tube` | float64 | `None` | how far an atom may be from its place on the path, in Å. By default half the distance of the closest two atoms: farther away, the atom has gone over to the place of a neighbor, and the system is in another state |
| `timestep` | float64 | 0.002 | time step in ps |
| `seed` | int32 | 0 | seed of the random numbers |
| `log` | path or stream | `None` | writes a line for each plane, and the results |
| `progress`, `cancel` | | `None` | see [Parallelism](../structures/parallelism.md) |
| `comm` | communicator of mpi4py | `None` | the processes that share the planes; by default all that MPI started. The result does not depend on their number |

The path does not have to be relaxed again at the temperature. The result is the same for every
path through the same pass. The path of 0 K in the expanded box is a good choice, because the
initial state may not be stable at rest in that box.

## Results

`free_energy_barrier` returns a `FreeEnergyBarrier`. The errors are standard errors.

| Attribute | Type | Meaning |
|---|---|---|
| `rate`, `rate_error` | float64 | the rate of this one event in 1/s |
| `barrier`, `barrier_error` | float64 | the free energy at the top minus that at the initial state, in eV |
| `temperature` | float64 | in K |
| `transition_state_rate` | float64 | the rate if every crossing of the top were an event, in 1/s |
| `transmission`, `transmission_error` | float64 or `None` | the part of the crossings that are events; `None` with `recrossing=0` |
| `top` | float64 | the distance along the path of the plane at the top, in Å |
| `start_density`, `start_density_error` | float64 | the density of the initial state at its plane, in 1/Å |
| `distances` | (M,) float64 | distances along the path in Å |
| `free_energy`, `free_energy_error` | (M,) float64 | the free energy at `distances` minus that at the initial state, in eV |
| `energy` | (M,) float64 | the potential energy of the path itself at `distances`, in eV |
| `planes` | (P,) float64 | the distances along the path of the planes, in Å |
| `mean_force`, `mean_force_error` | (P,) float64 | the slope of the free energy at the planes, in eV/Å |
| `refused` | (P,) float64 | the part of the steps in each plane that would have taken an atom out of the tube |
| `tube` | float64 | the radius of the tube in Å |

The rates of equivalent events add up. A vacancy in an fcc crystal can jump to any of its twelve
neighbors, so it jumps twelve times as often as `rate` says.

When the two states are equivalent, the free energy at the end of the path should be zero within
its error, which is a good check.

MDAPY warns when

- more than 0.2 % of the steps would take an atom out of the tube, usually because another atom
  jumps too. The rate then depends on `tube`: compute it with two values;
- the averages change so slowly that `time` is too short;
- the barrier is below 2 k<sub>B</sub>T, where a rate means little: count the jumps in a
  [molecular dynamics run](running.md) instead;
- fewer than 30 % of the crossings are events, so the path is far from the way the atoms take;
- more than 5 % of the trajectories from the top reach neither state within 4 ps. There may be
  another state between the two, as halfway between the sites of a vacancy in some potentials for
  bcc metals. Give the path up to that state.

The function knows only the path that you give it. It does not notice when the event happens in
another way at high temperature.

## Errors

`free_energy_barrier` raises

- `InvalidParameter` for invalid options, for images that differ in their atoms or their box, for
  atoms without an element or a mass, for a system that is periodic in fewer than two directions
  when no atom is held, and for a calculator that does not compute forces or that moves magnetic
  moments;
- `CalculationFailed` when the free energy is highest at an end of the path, when no trajectory
  through the top connects the two states, or when a force is not finite;
- `Cancelled` when cancelled.

## Definition

Let X(s) be the path after the length s over all atoms, **n** its direction and **κ** = d**n**/ds
its curvature, and **u** = **x** − X(s) the displacement of the atoms. In each plane **n** · **u** =
0, molecular dynamics at the temperature gives the slope of the free energy

$$
\frac{\mathrm{d}F}{\mathrm{d}s} =
\left\langle (\mathbf{n} \cdot \nabla V)\,(1 - \boldsymbol{\kappa} \cdot \mathbf{u}) \right\rangle_s ,
$$

where V is the potential energy ([Swinburne and Marinica
2018](../reference/references.md#swinburne2018)). The rate is

$$
k = \gamma \, \sqrt{\frac{k_\mathrm{B} T}{2 \pi} \sum_i \frac{n_i^2}{m_i}} \;\,
p(0) \, \exp\left(-\frac{F(s^*) - F(0)}{k_\mathrm{B} T}\right) .
$$

s\* is the plane that the atoms cross least often, and p(0) the density of the initial state at the
plane s = 0, `start_density`, from molecular dynamics without a plane. γ is the `transmission`.
Trajectories start from the plane at the top, forward and backward in time. An event is a
trajectory that comes from the initial state and reaches the final state without crossing the
plane again ([Bennett 1977](../reference/references.md#bennett1977)). At low temperature the
formula with γ = 1 becomes that of [harmonic transition state
theory](transition-rates.md#definition).

All averages are taken within the tube: a step that would take an atom out of it is refused and the
velocities are reversed. The runs of the initial state also stay before the plane at the top.

!!! quote "Please cite"
    [Swinburne and Marinica (2018)](../reference/references.md#swinburne2018).
