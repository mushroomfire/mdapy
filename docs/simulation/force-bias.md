# Force-bias Monte Carlo

<p class="runs-on" markdown>**Runs on** the processor and the [GPU](gpu.md), with any potential without magnetic moments</p>

Force-bias Monte Carlo moves all atoms at once, each by a random distance that is more likely
to point along the force on it than against it. No move is rejected, and there is no time
step and no velocity. After enough moves the atoms are in equilibrium at the temperature you
give. Use the method to relax and mix a structure at a temperature when the way to it does not
matter, for example between the atoms that [arrive on a film](#between-the-steps-of-molecular-dynamics).
It was introduced by [Mees et al. (2012)](../reference/references.md#mees2012); MDAPY uses it in
the form of [Bal and Neyts (2014)](../reference/references.md#bal2014), often called tfMC.

One move costs one computation of the forces, as much as a step of molecular dynamics. In
this example copper warms up from its perfect crystal to 300 K:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import force_bias_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))  # 256 atoms

result = force_bias_monte_carlo(
    crystal, potential, temperature=300.0, moves=2000, max_move=0.05, seed=1
)
result.system  # the atoms after the last move
result.records["energy"]  # rises from -906.2 eV to about -896 eV, then fluctuates
result.records["sampled_temperature"][5:].mean()  # 316 K
```

`max_move` is the longest distance, in Å, that an atom can move along x, y or z in one move.
It is the one parameter that you have to choose.

## Choosing the largest move { #choosing-the-largest-move }

Longer moves change the structure faster, but they sample **a temperature above the one you
give**. The excess grows at least with the square of `max_move` and is larger at low temperature, where
the atoms vibrate less. MDAPY therefore records a `sampled_temperature`, which it computes from
the forces.

To choose `max_move`, make a few hundred moves with several values, read
`sampled_temperature`, and take the largest value whose excess you accept:

```python
def excess(temperature, max_move):
    result = force_bias_monte_carlo(
        crystal, potential, temperature=temperature, moves=1000, max_move=max_move,
        record_every=10, seed=1,
    )  # fmt: skip
    # the first half, in which the crystal warms up, is left out
    sampled = result.records["sampled_temperature"][50:].mean()
    return 100 * (sampled / temperature - 1)


lengths = np.array([0.05, 0.1, 0.15, 0.2, 0.25])
with plot.style():
    fig, ax = plot.figure("single", 70)
    for temperature, mark in ((300.0, "o-"), (1000.0, "s-")):
        too_hot = [excess(temperature, length) for length in lengths]
        # at 300 K 5, 23, 57, 120 and 223 %; at 1000 K 2, 7, 17, 32 and 55 %
        ax.plot(lengths, too_hot, mark, label=f"{temperature:.0f} K")
    ax.set_xlabel("Largest move (Å)")
    ax.set_ylabel("Excess temperature (%)")
    ax.set_yscale("log")
    ax.legend()
    plot.save(fig, "images/force-bias", formats=("png",))
```

![The excess temperature against the largest move](images/force-bias.png)

*Sampled temperature of copper, in percent above the given temperature, for five lengths of the
largest move.*

!!! warning "The usual choice is too hot near room temperature"
    A common recommendation is a largest move of 5 to 10 % of the distance between neighbors.
    In copper this is 0.13 to 0.26 Å. At 300 K such moves store 40 to 265 % more potential
    energy in the crystal than it has at this temperature, as the table shows.

The table compares the sampled temperature with a direct measurement. It lists the mean
potential energy of 256 copper atoms above the perfect crystal, relative to the energy in
molecular dynamics at the same temperature:

| Temperature | `max_move` | Excess energy | Excess of `sampled_temperature` |
|---|---|---|---|
| 300 K | 0.05 Å | 5.3 ± 0.1 % | 5.4 % |
| 300 K | 0.1 Å | 23.0 ± 0.1 % | 22.8 % |
| 300 K | 0.128 Å | 40.4 ± 0.2 % | 39.5 % |
| 300 K | 0.255 Å | 265.3 ± 0.4 % | 235.5 % |
| 1000 K | 0.05 Å | 1.5 ± 0.1 % | 1.7 % |
| 1000 K | 0.1 Å | 6.8 ± 0.1 % | 7.1 % |
| 1000 K | 0.128 Å | 11.4 ± 0.1 % | 11.9 % |
| 1000 K | 0.255 Å | 56.8 ± 0.2 % | 58.9 % |

The errors are standard errors. The molecular dynamics used a time step of 1 fs, because at 4 fs
its own energy was 0.3 to 0.5 % too high. Up to an excess of 40 % the sampled temperature tells the
excess energy to within 1 percentage point. At 265 % it says too little, but still shows that the
moves are too long.

`sampled_temperature` has limits:

- It is meant for a solid **near equilibrium**, whose atoms vibrate about their places.
- **During a relaxation it means nothing.** In a region that was just hit, or in a structure far
  from its minimum, the forces are large for another reason than the length of the moves.
- It has not been tested in a liquid. It does not apply to an atom in flight, which feels no
  force.
- It tells whether the moves are short enough, not whether you made enough of them. Check that
  the energy no longer drifts, and start from two different structures if you can.

## Between the steps of molecular dynamics { #between-the-steps-of-molecular-dynamics }

`ForceBias` is a [control](controls.md) that makes such moves during [molecular
dynamics](running.md), once every so many steps. In this way a growing film gets some
relaxation that the short time between two arrivals does not allow: [`Deposit`](deposition.md)
lets an atom arrive, molecular dynamics follows its impact, and the moves then relax the
surface.

In this example, both have the same `every`. Each atom thus has 500 steps to land before the
moves are made. The moves leave out the held layer and the heat bath:

```python
import mdapy
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deposit, ForceBias, Hold, Langevin

slab = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 3))
matrix = slab.box.matrix.copy()
matrix[2, 2] = 24.0  # vacuum above the surface
slab = slab.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
z = slab["positions"][:, 2]
bottom, middle = z < 1.0, (z > 1.0) & (z < 5.0)

arrivals = Deposit("Cu", every=500, energy=0.25, seed=1)
moves = ForceBias(
    every=500, moves=100, max_move=0.05, temperature=300.0,
    mask=~(bottom | middle), seed=1, name="moves",
)  # fmt: skip
layers = [Hold(bottom), Langevin(middle, 300.0, seed=1)]

with MolecularDynamics(slab, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(10_000, thermo=500, controls=[*layers, arrivals, moves])
    md.thermo["moves_sampled_temperature"]  # 311 to 315 K
    md.thermo["moves_energy"][-1]  # the energy that all moves added, in eV
```

`ForceBias(*, every, moves, max_move, temperature=None, mask=None, seed=None, name=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `every` | int32 | | | steps between two rounds of moves, which are made at the end of a step |
| `moves` | int32 | | | number of moves in each round |
| `max_move` | float64 | | Å | the longest move along an axis of the lightest atom, [as above](#choosing-the-largest-move). The elements that a `Deposit` or a `ChangeElements` may bring count too |
| `temperature` | float64 or (float64, float64) | `None` | K | temperature of the moves, or its values at the start and the end of the run. By default it is the temperature of the thermostat of `"nvt"` or `"npt"`, also during a ramp; `"nve"` and `"nph"` need a value |
| `mask` | (N,) bool | `None` | | the atoms that move; by default all. Atoms that arrive later always move |
| `seed` | int32 | `None` | | seed of the random numbers, positive; `None` for an unpredictable one. Several runs with the same seed continue [one sequence](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | with a name, `thermo` records `<name>_energy` (eV), the potential energy that the moves added since the run began, and `<name>_sampled_temperature` (K), that of the last round |

- **Cost of a round.** Each move computes the forces once, so 100 moves cost as much as 100
  steps.
- **Velocities and time.** The moves change neither. In equilibrium the velocities do not depend
  on the positions, so the dynamics can go on with the old velocities from the new positions.
- **Exchange of heat.** The moves act as a heat bath. With `"nve"` they bring the atoms, and then
  also their velocities, to the sampled temperature, and the total energy is no longer constant.
- **Atoms in flight.** An atom that feels no force is moved at random, by about
  `max_move * sqrt(moves / 6)` along each axis in a round, and it keeps its velocity.
- **Atoms that are held.** Atoms of a `Hold` or a `Move`, and directions that a `movable` column
  closes, stay as they are.
- **With `SwapAtoms` and `ChangeElements`.** When they are due at the same step, the swaps come
  first, then the changes of element, then the moves. An atom that becomes of another element moves
  from then on as far as its new mass allows.
- **What it does not run with.** `ForceBias` needs MDAPY's dynamics, on one or on [many
  processes](processes.md). It does not run with `beads`, magnetic moments, `"nphug"`, `"msst"`,
  a `Switch`, a `Wall`, a `TwoTemperature`, the heat field of
  [`thermal_conductivity`](../properties/thermal-conductivity.md) or an `ElectronicStopping`. To
  relax a crystal after a cascade slowed by the electrons, make the moves in a second run or with
  `force_bias_monte_carlo`. In LAMMPS you can define its own `fix tfmc`, of the package MC, with
  `md.command`.

## No time { #no-time }

The moves are not a path in time, and MDAPY does not assign a time to them. [Bal and Neyts
(2014)](../reference/references.md#bal2014) show that how far a move takes a process depends on
the process. Use the moves to reach a state, and molecular dynamics or [kinetic Monte
Carlo](kinetic-monte-carlo.md) to learn how long it takes. Whether the moves reach equilibrium
sooner than molecular dynamics also depends on the system. Compare both for yours.

## On the GPU { #on-the-gpu }

When the potential is one of MDAPY's [on the GPU](gpu.md), such as
`EAM.zhou(["Cu"], device="cuda")`, the whole move is made there. With the same seed the
processor and the GPU draw the same random numbers. Their runs agree to the rounding of the
forces at first and part after some hundred moves, as two runs of molecular dynamics do. The
averages are the same.

## Parameters { #parameters }

`force_bias_monte_carlo(system, calculator, *, temperature, moves, max_move, mask=None, record_every=100, seed=0, log=None, progress=None, cancel=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with a `mass` or an `element` column; a `movable` column, (N, 3) bool, keeps atoms still along the directions where it is False |
| `calculator` | `Calculator` | | | any potential that computes energies and forces |
| `temperature` | float64 | | K | the temperature, positive |
| `moves` | int64 | | | number of moves, each of every atom |
| `max_move` | float64 | | Å | the longest move of the lightest atom along x, y or z. An atom of mass m moves at most `max_move * (m_min / m) ** 0.25` |
| `mask` | (N,) bool | `None` | | the atoms that move; by default all |
| `record_every` | int64 | 100 | | number of moves between two records |
| `seed` | int64 | 0 | | seed of the random numbers, not negative. The same seed makes the same moves with any number of threads |
| `log` | str, path or stream | `None` | | file or stream to which each record is written; a file is overwritten |
| `progress` | callable | `None` | | called as `progress(done, total)` with the moves |
| `cancel` | `CancelToken` | `None` | | stops the run, which then raises `Cancelled` |

The box does not change. To let it expand, use `ForceBias` in a run with a
[barostat](ensembles.md).

## Results { #results }

`force_bias_monte_carlo` returns a `ForceBiasResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the atoms after the last move, with their `energy` in `info` and the periodic images they crossed in the column `image`. Velocities stay as they were |
| `records` | `polars.DataFrame` | a row for the start, one every `record_every` moves and one for the last: `moves` (int64), `energy` (float64, eV) and `sampled_temperature` (float64, K) |

The center of mass is free to wander, as the moves of the atoms are independent. To compare
positions with a reference, subtract the mean displacement first.

## Errors { #errors }

`force_bias_monte_carlo` raises `InvalidParameter` for a parameter out of range, for a potential
without forces or with magnetic moments, and when no atom can move. It raises `MissingProperty`
if the system has neither masses nor elements, `CalculationFailed` if the energy or a force is
not finite, and `Cancelled` if you cancel it.

`ForceBias` raises `InvalidParameter` for a parameter out of range. `run` and `iterate` raise it
for [what `ForceBias` does not run with](#between-the-steps-of-molecular-dynamics).

## The method { #the-method }

**One move.** An atom with the force component $F$ moves by $\xi D$ along this axis, where $D$ is
its largest move and $\xi$ lies between −1 and 1. With $\gamma = F D / 2 k_\mathrm{B} T$ the
probability density of $\xi$ is

$$
p(\xi) = \frac{e^{\gamma (2\xi + 1)} - e^{-\gamma}}{e^{\gamma} - e^{-\gamma}} \quad (\xi < 0),
\qquad
p(\xi) = \frac{e^{\gamma} - e^{\gamma (2\xi - 1)}}{e^{\gamma} - e^{-\gamma}} \quad (\xi > 0).
$$

Without a force this is a triangle around zero. With a strong force nearly all moves point along
it. MDAPY draws $\xi$ directly from two random numbers, without rejection and for a force of any
strength.

**Equilibrium.** The same density results when a window of width $D$ is placed at random over the
atom and the new position is drawn inside it with the Boltzmann weight of a constant force. Under
a constant force the moves therefore keep the Boltzmann distribution exactly, whatever $D$ is. In
a crystal the force changes along the move, and this is where the error comes from. The moves are
all accepted, so nothing corrects it.

**The error.** Atoms that vibrate harmonically in moves of the length $D$ have a potential energy
that is too high by the relative amount

$$
\varepsilon \approx \frac{1}{15} \left( \frac{D}{\sigma} \right)^2 ,
$$

where $\sigma$ is the thermal width $\sqrt{k_\mathrm{B} T / k}$ of an atom that moves alone
against the stiffness $k$. The next orders in $D / \sigma$ make it larger.

**The sampled temperature.** In a harmonic crystal $\langle F^2 \rangle$ is $k$ times
$k_\mathrm{B} T (1 + \varepsilon)$. MDAPY averages over the atoms and axes that move,

$$
S = \frac{1}{15} \left\langle \left( \frac{F D}{k_\mathrm{B} T} \right)^2 \right\rangle
= \varepsilon (1 + \varepsilon), \qquad
T_\mathrm{s} = T (1 + \varepsilon) = \frac{T}{2} \left( 1 + \sqrt{1 + 4 S} \right) ,
$$

so it needs neither $k$ nor another run.

!!! quote "Please cite"
    [Mees et al. (2012)](../reference/references.md#mees2012) and
    [Bal and Neyts (2014)](../reference/references.md#bal2014).
