# Monte Carlo of magnetic moments

<p class="runs-on" markdown>**Runs on** the processor and the [GPU](gpu.md) (NVIDIA or AMD), with a [`SpinHamiltonian`](spin-lattice.md#parameters)</p>

At which temperature does a magnet lose its order, and how does its anisotropy weaken on the way?
`spin_monte_carlo` answers this from the exchange interactions. The atoms stay where they are, and
only the directions of their magnetic moments change, by random moves that lead to equilibrium at a
temperature. You obtain the mean moment, the susceptibility, the heat capacity and the Binder
cumulant, each with its error. With a `direction`, the total moment is held along it, and the torque
on it gives the anisotropy at that temperature.

The example is bcc iron with exchange interactions from the literature, those of the six nearest
shells of neighbors of [Pajda et al. (2001)](../reference/references.md#pajda2001). To find the Curie
temperature, cool two boxes of different size:

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian
from mdapy.properties.magnetism import binder_crossing
from mdapy.simulation.monte_carlo import spin_monte_carlo

a = 2.8665  # Å
distances = a * np.sqrt([0.75, 1.0, 2.0, 2.75, 3.0, 4.0])
couplings = [0.01948, 0.01109, -0.00022, -0.00171, -0.00199, 0.00084]  # eV
spins = SpinHamiltonian((distances, couplings), 5.8)


def iron(size):
    atoms = build_crystal("bcc", a, elements="Fe", repeat=(size, size, size))
    return atoms.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(atoms), 1)))


runs, samples = {}, {}
for size in (6, 10):  # 432 and 2000 atoms
    runs[size] = run = spin_monte_carlo(
        iron(size),
        spins,
        temperatures=np.arange(950, 700, -25),
        sweeps=2000,
        seed=1,
    )
    for temperature, moments in zip(run.averages["temperature"], run.magnetization):
        samples[size, temperature] = moments

curie = binder_crossing(samples, atoms={6: 432, 10: 2000}, skip=0.0, seed=1)
curie.crossing[0], curie.crossing_error[0]  # 806 and 5 K
```

In a small box the mean moment does not vanish at the Curie temperature, so its curve alone does not
show where the transition is. The Binder cumulant does: below the transition it is larger in the
larger box, above it is smaller, and the curves of the two boxes cross near the Curie temperature.

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("double", 60, nrows=1, ncols=2)
    for size, run in runs.items():
        t, label = run.averages, f"{2 * size**3} atoms"
        for ax, name in ((left, "magnetization"), (right, "binder")):
            ax.errorbar(
                t["temperature"], t[name], t[f"{name}_error"], fmt="o-", label=label
            )
    left.set(xlabel="Temperature (K)", ylabel="Mean moment ($\\mu_B$)", ylim=(0, None))
    right.set(xlabel="Temperature (K)", ylabel="Binder cumulant")
    right.axvline(curie.crossing[0], color="0.6", lw=0.8)
    left.legend()
    for ax, label in zip((left, right), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-monte-carlo", formats=("png",))
```

![The mean moment and the Binder cumulant of iron against temperature in two boxes](images/spin-monte-carlo.png)

*a: Mean moment per atom. The smaller box keeps more of it above the transition. b: Binder cumulant.
The gray line is the temperature where the two curves cross, 806 K.*

Six shells are too few for a prediction. With all ten shells of the paper the crossing moves to about
1050 K. The paper finds 1414 K in the mean field and 950 K in the random phase approximation, and
iron has 1043 K in experiment.

To use your own exchange interactions, pass the result of [`exchange`](../dft/exchange.md) or of
[`pair_exchange`](../dft/pair-exchange.md) directly: `SpinHamiltonian(result, cutoff)`.

## Anisotropy at a temperature

A magnet with an easy axis resists when you turn its moment away from it. At 0 K the energy is
$-K \cos^2\theta$ per atom, where θ is the angle to the axis. At a higher temperature the moments
spread around their mean direction, and the anisotropy $K(T)$ that is left is smaller. To measure it,
hold the total moment at 45° to the axis with `direction` and read the torque:

```python
K = 1e-4  # eV per atom
easy = SpinHamiltonian((distances, couplings), 5.8, anisotropy=K, axis=(0, 0, 1))
held = spin_monte_carlo(
    iron(8),
    easy,
    temperatures=[100, 200, 300, 400, 500, 600, 700],
    sweeps=2000,
    direction=(1, 0, 1),
    seed=1,
)
turn = np.array([0.0, 1.0, 0.0])  # the axis about which z turns to the direction
torque = held.averages["torque"].to_numpy() @ turn  # eV per atom
remaining = -torque / np.sin(2 * np.pi / 4)  # K(T), at 45 degrees
m = held.averages["magnetization"].to_numpy() / 2.2

with plot.style():
    fig, ax = plot.figure("single", 60)
    ax.plot(held.averages["temperature"], remaining / K, "o", label="K(T) / K(0)")
    ax.plot(held.averages["temperature"], m**3, "-", label="(M(T) / M(0))³")
    ax.set(xlabel="Temperature (K)", ylabel="Relative to 0 K", ylim=(0, 1))
    ax.legend()
    plot.save(fig, "images/spin-monte-carlo-anisotropy", formats=("png",))
```

![The anisotropy of iron falls with temperature like the cube of its moment](images/spin-monte-carlo-anisotropy.png)

*Anisotropy that is left at each temperature (points), and the cube of the mean moment (line). The K of
this example is a round number and not that of iron, which is cubic.*

For an axis that acts on each atom alone, [Callen and Callen
(1966)](../reference/references.md#callen1966) predict that $K(T)$ falls as the cube of the moment at
low temperature. The run follows this up to 700 K.

**Any angle, any energy.** If the anisotropy has another form, for instance with several kinds of
atoms, hold the moment at several angles. The free energy changes by

$$
F(\theta) - F(0) = -\int_0^\theta \langle \mathbf T \rangle \cdot \mathbf u \, d\theta' ,
$$

where **T** is the torque on all moments and **u** the axis about which the direction turns. The
exchange alone exerts no torque on the total moment. A field and a Dzyaloshinskii–Moriya interaction
do.

!!! warning "Only below the Curie temperature"
    There must be a moment to hold. Above the Curie temperature, and in an antiferromagnet, it is
    only noise. The column `effective_share` of `averages` then falls well below 1, and MDAPY warns
    when it is below one half. Do not read an anisotropy from such a run.

## Antiferromagnets, ferrimagnets and helices

The moment of an antiferromagnet is zero, and its order shows in the moments of its sublattices. Give
each atom the label of its sublattice with `sublattices`:

```python
chromium = build_crystal("bcc", 2.88, elements="Cr", repeat=(6, 6, 6))
corner = np.rint(chromium["positions"][:, 0] / 1.44).astype(int) % 2
up = np.where(corner == 0, 1.0, -1.0)
chromium = chromium.with_columns(magmoms=up[:, None] * [0.0, 0.0, 1.0])
run = spin_monte_carlo(
    chromium,
    SpinHamiltonian(([2.494], [-0.01]), 2.7),
    temperatures=[600, 400, 200],
    sweeps=500,
    sublattices=corner,
)
run.averages["magnetization"]  # of all atoms: small at each temperature
run.averages["magnetization_0"]  # of sublattice 0: grows on cooling
run.averages["binder_0"]  # its cumulant, for the Néel temperature
```

In a crystal without inversion symmetry, the Dzyaloshinskii–Moriya interaction turns neighboring
moments by a small angle and makes a helix. Give its vectors **D** for the bonds with `dmi`. The box
must hold whole turns of the helix:

```python
J, turns_in = 0.01, 12  # eV, cells in a turn
D = np.sqrt(3) * J * np.tan(2 * np.pi / turns_in)
bond = 3.0 * np.eye(3)  # Å, the bonds along x, y and z
helix = SpinHamiltonian(([3.0], [J]), 3.1, dmi=(bond, D * np.eye(3)))
magnet = build_crystal("sc", 3.0, elements="Fe", repeat=(turns_in,) * 3)
magnet = magnet.with_columns(magmoms=np.tile([0.0, 0.0, 1.0], (len(magnet), 1)))
run = spin_monte_carlo(
    magnet, helix, temperatures=[250, 200, 150, 100, 50], sweeps=500, equilibration=500
)
run.systems[-1]  # a helix along a diagonal of the cube
```

[Draw the moments as arrows](../analysis/visualization/vibrations-and-moments.md#magnetic-structures)
to see it, or compute the [spin structure factor](../analysis/spin-structure-factor.md).

## Parameters

`spin_monte_carlo(system, hamiltonian, *, temperatures, sweeps, equilibration=None, over_relaxation=None, direction=None, sublattices=None, record_every=1, blocks=8, seed=0, log=None, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | System | | | the atoms, with their moments in the column `magmoms` (μ<sub>B</sub>). The run starts from these directions and keeps the sizes. An atom with a zero moment takes no part |
| `hamiltonian` | SpinHamiltonian | | | the energy of the moments. With `device="cuda"` they move on the GPU |
| `temperatures` | float64 or sequence | | K | the temperatures, positive. Each starts from the moments at the end of the one before, so go from high to low |
| `sweeps` | int64 | | | the sweeps at each temperature that are measured |
| `equilibration` | int64 | a quarter of `sweeps` | | the sweeps before them at each temperature, which are not measured |
| `over_relaxation` | int32 | `2` | | how often a sweep turns each moment about its field, see [below](#the-moves). Not with a `direction` |
| `direction` | (3,) float64 | `None` | | the direction in which the total moment is held, of any length. The moments start turned together so that their total lies along it |
| `sublattices` | (N,) int64 | `None` | | a label for each atom; the moment of each label is measured too |
| `record_every` | int64 | `1` | | the sweeps between two measurements |
| `blocks` | int32 | `8` | | the blocks into which the measurements are cut for the errors, 2 at least |
| `seed` | int64 | `0` | | the seed of the random numbers. The same seed gives the same moments, for any number of threads |
| `log` | str, path or stream | `None` | | where to write a line for each measurement, with the share of accepted moves of each kind |
| `progress`, `cancel` | | `None` | | as in [other runs](running.md) |

The bonds, tensors, **D** vectors and anisotropies of a `SpinHamiltonian` are described with [its
parameters](spin-lattice.md#parameters).

### Choosing them

- **Temperatures.** Start above the transition and cool in steps. If you start ordered at a high
  temperature, the order is lost quickly. If you start disordered at a low one, domains may form and
  stay.
- **Sweeps.** Near the transition the moments change slowly. Double `sweeps` and compare. If the
  errors do not fall by about 1.4, the blocks were too short and the errors too small.
- **Size.** Boxes of a few thousand moments suffice for a Curie temperature from the crossing. For a
  helix the box must fit its turns, otherwise it is strained.
- **An antiferromagnet with a `direction`** is possible only if it has a total moment, as a
  ferrimagnet does. The moment of a compensated one cannot be held.

## Results

`spin_monte_carlo` returns a `SpinMonteCarloResult`. `averages` has one row for each temperature, in
the order you gave. Each average has its standard error in a column with `_error` at the end of the
name.

| Column of `averages` | Unit | Meaning |
|---|---|---|
| `temperature` | K | the temperature |
| `energy` | eV | the mean energy per moment |
| `heat_capacity` | k<sub>B</sub> | the heat capacity of the moments alone, per moment |
| `magnetization` | μ<sub>B</sub> | the mean size of the mean moment; with a `direction`, the mean moment along it |
| `susceptibility` | μ<sub>B</sub>²/eV | N (⟨M²⟩ − ⟨M⟩²) / k<sub>B</sub>T, where M is the size of the mean moment and N the number of moments |
| `binder` | | the Binder cumulant 1 − ⟨M⁴⟩ / (3 ⟨M²⟩²): 2/3 in perfect order, about 4/9 without order |
| `torque` | eV | (3,) float64, with a `direction` only: the mean torque of the energy on the moments, per moment |
| `effective_share` | | with a `direction` only: how many equally weighted samples the run is worth, divided by their number |
| `acceptance` | | the share of accepted moves |
| `magnetization_L`, `susceptibility_L`, `binder_L` | | the same for the atoms of each label L; with a `direction`, only the first |

With a `direction`, `heat_capacity`, `susceptibility` and `binder` are left out.

| Name | Type | Meaning |
|---|---|---|
| `records` | polars.DataFrame | a row for each measurement: `temperature`, `sweep`, `energy` (eV, of the whole system), `magnetization` ((3,) float64, μ<sub>B</sub> per moment), `magnetization_L`, and `torque` with a `direction` |
| `magnetization` | tuple of (F, 3) float64 | the column `magnetization` of each temperature, which `binder_crossing` takes |
| `systems` | tuple of System | the atoms and moments at the end of each temperature |

`binder_crossing(samples, *, atoms=None, skip=0.5, blocks=8, resamples=1000, seed=None)` of
`mdapy.properties.magnetism` takes the moments of runs as a dictionary from `(size, temperature)` to an
array, and returns a [`BinderCrossing`](../reference/api/properties/magnetism.md) with `crossing` and
`crossing_error` for each size and the next. Pass `skip=0.0`, because `spin_monte_carlo` has already
left out the equilibration. It also takes the moments recorded by [spin-lattice MD](spin-lattice.md),
for which `sample_magnetization` runs many simulations at once.

## On the GPU

Million moves per second, two over-relaxations in a sweep, no anisotropy:

| Crystal | Moments | 1 thread | 4 threads | NVIDIA V100 |
|---|---:|---:|---:|---:|
| simple cubic, 6 neighbors, 2 colors | 4,096 | 9.7 | 34 | 430 |
| | 32,768 | 9.7 | 34 | 2763 |
| | 262,144 | 9.6 | 35 | 3292 |
| | 2,097,152 | 9.5 | 34 | 3848 |
| bcc, 50 neighbors, 8 colors | 3,456 | 6.3 | 17 | 32 |
| | 27,648 | 6.2 | 21 | 136 |
| | 221,184 | 5.9 | 21 | 522 |

The threads are those of an Intel Xeon E5-2698 v4.

- **Small boxes with many neighbors** belong on the processor. Only moments of one color move at once
  on the GPU ([below](#the-moves)), and with a long cutoff there are many colors with few moments each.
  With 50 neighbors the GPU is only twice as fast as 4 threads at 3,456 moments, and 6 times at 27,648.
- **An anisotropy** adds a pass and makes each move 15 to 20 % slower.
- **With a `direction`** a sweep takes longer. For the simple cubic crystal of 262,144 moments it is 13
  ms on 4 threads of an Intel Xeon Gold 6134 and 0.5 ms on a V100. For bcc with 3,456 moments the
  processor is the faster one, with 0.5 ms against 1.1 ms.

## What is missing

- The moments keep their sizes. For sizes that change with temperature, use [spin-lattice
  MD](spin-lattice.md#moments-of-free-sizes) with `longitudinal`.
- The moments are classical. At low temperature a real magnet follows quantum statistics and loses its
  order more slowly.
- There is no dipole-dipole interaction, and the anisotropy is along one axis. A cubic anisotropy is
  not available.
- The atoms do not move, and there is no time. For both, use [spin-lattice MD](spin-lattice.md).

## Errors

| Raised | When |
|---|---|
| `MissingProperty` | the system has no column `magmoms`, or no `type` although the Hamiltonian goes by type |
| `InvalidParameter` | an option is out of range, the calculator is not a `SpinHamiltonian`, no atom has a moment, there are fewer measurements than `blocks`, or `over_relaxation` is given with a `direction` |
| `InvalidParameter` | no pair of atoms has a bond of the Hamiltonian, or the box is so thin that an atom is its own neighbor by a tensor |
| `InvalidParameter` | with a `direction`: there is only one moment, or all moments add up to zero at the start |
| `CalculationFailed` | the energy is not finite |
| `UserWarning` | with a `direction`: `effective_share` is below one half |

## How it works { #the-moves }

**The energy** is that of the [`SpinHamiltonian`](spin-lattice.md#the-energy). The field on moment *i*
is $\mathbf h_i = 2 \sum_j J_{ij} \mathbf e_j + \mu_B m_i \mathbf B$, and turning it alone changes the
energy by $-\mathbf h_i \cdot \Delta \mathbf e_i$ and by its anisotropy. A sweep makes these moves of
every moment:

- **Heat bath.** The new direction is drawn from the equilibrium distribution of the moment in its
  field, whatever the old one was ([Miyatake et al.
  1986](../reference/references.md#miyatake1986)).
- **Over-relaxation.** The moment turns by half a turn about its field. This leaves the energy as it
  is and carries changes far through the crystal
  ([Creutz 1987](../reference/references.md#creutz1987)).
- **Metropolis**, only with an anisotropy: a small step, or the mirror image across the plane normal to
  the axis.

With an anisotropy, the first two are accepted with the probability that it demands. Without one they
are always accepted. Each move keeps the equilibrium distribution.

**Many moments at once.** MDAPY gives each moment a color, so that no two moments with a bond have the
same color. The moments of one color do not act on each other, so they move at the same time. A simple
cubic crystal with nearest neighbors needs two colors.

**Holding the moment.** With a `direction`, two moments move together. The first makes a small step,
and the second takes up the change of the total across the direction. Pairs are formed within a color
and between colors, and pairs that act on each other do not move at once. The idea is that of
[Asselin et al. (2010)](../reference/references.md#asselin2010). They put a factor M² into the
acceptance, which couples every move to the whole magnet. MDAPY puts it into the averages instead: each
measurement counts with the weight M². The averages are the same, and the pairs can move in parallel.
`effective_share` tells how unequal the weights are. Without a field, a measurement whose moment points
against the direction counts turned over. With a field it has no weight.

**The errors** come from leaving out one block at a time and forming each average again.

!!! quote "Please cite"
    [Miyatake et al. (1986)](../reference/references.md#miyatake1986) for the heat bath and [Creutz
    (1987)](../reference/references.md#creutz1987) for the over-relaxation, and with a `direction`
    [Asselin et al. (2010)](../reference/references.md#asselin2010).
