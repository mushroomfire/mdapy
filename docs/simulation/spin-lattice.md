# Spin-lattice MD

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md), when the potential of the atoms is there too · in one process · not in LAMMPS</p>

!!! tip "With a LAMMPS potential"
    The LAMMPS engine does not move the magnetic moments. Add their energy to the
    potential of LAMMPS instead: `Overlay([LAMMPS(...), SpinHamiltonian(...)])`. An
    `Overlay` always runs in MDAPY's dynamics, with or without `engine="mdapy"`. LAMMPS
    then computes the forces on the atoms, and the moments move as described here.

In a magnetic metal the moments of the atoms and the vibrations of the lattice influence
each other. Spin-lattice MD simulates both together. It is [molecular dynamics](running.md)
with a potential that also computes the fields acting on the moments.

`SpinHamiltonian` is such a potential. Each moment precesses about its field, which comes
from the exchange with its neighbors, an easy axis and an applied magnetic field. The
exchange changes with the distance of a pair, so it also exerts forces on the atoms. In this
way the moments and the lattice exchange energy.

`SpinLangevin` is a [control](controls.md) that acts as a heat bath for the moments, as a
thermostat does for the atoms. The moments are classical vectors of fixed size, unless you
give the bath a value of `longitudinal`: then [their sizes change
too](#moments-of-free-sizes).

You do not switch the motion of the moments on. They move whenever the potential computes
`mforces`, the fields of the moments, and the system then needs a column `magmoms` with the
moments in Bohr magnetons. A `SpinHamiltonian` computes `mforces`, alone or in an `Overlay`.
So does any calculator that lists `mforces` in `implemented`, such as a machine-learned
potential of atoms and moments.

The first example starts from iron with aligned moments. A thermostat heats the atoms and a
bath heats the moments, both to the same temperature:

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import EAM, Overlay, SpinHamiltonian
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SpinLangevin

iron = build_crystal("bcc", 2.8665, elements="Fe", repeat=(4, 4, 4))  # 128 atoms
iron = iron.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(iron), 1)))
exchange = SpinHamiltonian(
    (0.01363, 0.2171, 1.841), 3.5
)  # a (eV), b and d (Å) of J(r); cutoff (Å)
potential = Overlay([EAM.zhou(["Fe"]), exchange])

runs = {}
for temperature in (200, 500, 800):  # K
    with MolecularDynamics(iron, potential, timestep=0.001) as md:
        md.velocities(2 * temperature, seed=1)
        md.run(
            1200,
            ensemble="nvt",
            temperature=temperature,
            thermo=10,
            controls=[SpinLangevin(temperature, 0.1, seed=2)],
        )
        runs[temperature] = md.thermo
```

`thermo` records the mean moment, the energy of the moments and their temperature, next to
the quantities of the atoms:

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    for temperature, thermo in runs.items():
        mean = np.linalg.norm(np.array(thermo["magnetization"].to_list()), axis=1)
        a.plot(thermo["time"], mean, label=f"{temperature} K")
    a.set(xlabel="Time (ps)", ylabel="Mean moment ($\\mu_B$)", ylim=(0, 2.3))
    a.legend()
    thermo = runs[500]
    b.plot(thermo["time"], thermo["spin_temperature"], label="Moments")
    b.plot(thermo["time"], thermo["temperature"], label="Atoms")
    b.set(xlabel="Time (ps)", ylabel="Temperature (K)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-lattice", formats=("png",))
```

![The mean magnetic moment of iron over time at three temperatures, and the temperatures of the moments and of the atoms at 500 K](images/spin-lattice.png)

*a: Mean moment of the atoms over time at three temperatures. It falls from the 2.2
μ<sub>B</sub> of aligned moments as the bath turns them, and it falls further at a higher
temperature. b: Temperatures of the moments and of the atoms at 500 K. The moments start
aligned, at 0 K. Both reach the temperature of their baths.*

`md.system` and the frames of a run contain the current moments in `magmoms`. You can [draw them
as arrows](../analysis/visualization/vibrations-and-moments.md#magnetic-structures), and
`spiral_supercell` sets up a [spiral or a spin
wave](../analysis/visualization/vibrations-and-moments.md#spin-waves) to start from.

## Moments of free sizes

When a metal warms, the moment of an atom changes not only its direction but also its size.
To simulate this, give the `SpinHamiltonian` an energy of the size with `landau`, and let
the bath change the sizes with `longitudinal`:

```python
well = (-0.2, 0.02)  # A (eV/μB²) and B (eV/μB⁴) of A m² + B m⁴, lowest at 2.24 μB
soft = SpinHamiltonian((0.01363, 0.2171, 1.841), 3.5, landau=well)
potential = Overlay([EAM.zhou(["Fe"]), soft])

sizes = []
with MolecularDynamics(iron, potential, timestep=0.001) as md:
    md.velocities(2000, seed=1)
    bath = SpinLangevin(1000, 0.0, longitudinal=100.0, seed=2)  # μB²/(eV ps)
    for _ in range(40):
        md.run(50, ensemble="nvt", temperature=1000, thermo=10, controls=[bath])
        sizes.append(np.linalg.norm(md.system["magmoms"], axis=1))
    free = md.thermo
```

The exchange of a `SpinHamiltonian` depends only on the directions of the moments. The sizes
should therefore follow the distribution of a single moment in the well, with the density m²
exp(−(A m² + B m⁴) / k<sub>B</sub>T):

```python
m = np.linspace(1.2, 3.2, 400)  # μB
weight = m**2 * np.exp(-(well[0] * m**2 + well[1] * m**4) / (8.617333e-5 * 1000))
weight /= weight.sum() * (m[1] - m[0])

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    a.hist(np.concatenate(sizes[10:]), bins=40, density=True, label="Run")
    a.plot(m, weight, label="One moment in the well")
    a.set(xlabel="Size of a moment ($\\mu_B$)", ylabel="Density (1/$\\mu_B$)")
    a.legend()
    b.plot(free["time"], free["spin_temperature"], label="Moments")
    b.plot(free["time"], free["temperature"], label="Atoms")
    b.set(xlabel="Time (ps)", ylabel="Temperature (K)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-lattice-sizes", formats=("png",))
```

![The sizes of the moments of iron at 1000 K beside those of one moment in its well, and the temperatures of the moments and of the atoms](images/spin-lattice-sizes.png)

*a: Sizes of the moments during the last 1.5 ps, and the density of a single moment in the
well at 1000 K. b: Temperatures of the moments and of the atoms. The moments start aligned
and smaller than the size of lowest energy. Their temperature scatters because there are
only 128 of them.*

## Averages without precession

!!! warning "The time of the moments has no meaning here"
    Use `SpinLangevin(..., precession=False)` only for averages at a temperature, such as
    a magnetization, a Curie temperature or the sizes of the moments. The bath alone
    moves the moments. It brings them to the distribution of that temperature, but not
    along the way they would move in time. Spin waves, relaxation times and everything
    else that happens in time are then not those of the magnet. The atoms move as usual,
    but among moments that do not, so use only averages of the lattice too.

The precession does not change how the moments are distributed at a temperature. Following
it is expensive, however, when all moments turn together, as they do with `longitudinal` or
with the fields of another calculator. In bcc iron with a time step of 1 fs, each step then
needs about five or six more computations of their fields, and the fastest precession limits
the time step. Without precession a step needs only one computation, the one of the forces,
and you can use the time step of the atoms:

```python
bath = SpinLangevin(1000, 0.0, longitudinal=100.0, precession=False, seed=2)
with MolecularDynamics(iron, potential, timestep=0.001) as md:
    md.velocities(2000, seed=1)
    md.run(500, ensemble="nvt", temperature=1000, thermo=10, controls=[bath])
    still = md.thermo
```

With `precession=False` and `longitudinal`, the bath moves the moments as vectors, so their
sizes change, and `damping` must be 0. With `precession=False` alone, the Gilbert damping
moves each moment on a sphere and keeps its size.

The mean size of the moments is recorded in the column `mean_moment` of `thermo`. With
`"npt"` the box follows the pressure of the atoms and the moments together, so you obtain
the lattice constant of a magnet at a temperature. For moments of fixed sizes on a lattice at
rest, [`spin_monte_carlo`](spin-monte-carlo.md) computes these averages directly. To simulate
them here, hold all atoms with a [`Hold`](controls.md).

## Parameters

`SpinHamiltonian(exchange, cutoff, *, offset=True, dmi=None, anisotropy=0.0, axis=(0, 0, 1), field=(0, 0, 0), landau=None, device="cpu", precision=None)`
is a calculator of `mdapy.calculators`. Alone it computes the energy of moments on atoms.
`Overlay([potential, spins])` adds this energy to the potential of the atoms.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `exchange` | (3,) float64, two (S,) float64, bonds or an `Exchange` | | eV, Å | the exchange J of a pair at the distance r. `(a, b, d)` is the curve J(r) = 4a (r/d)² (1 − b (r/d)²) exp(−(r/d)²), with a in eV and d in Å. `(distances, couplings)` lists shells of neighbors, their distances in Å and their J in eV, for atoms that do not move. [Bonds](#bond-by-bond) give J for each vector, and the [`Exchange`](../dft/exchange.md) or [`PairExchange`](../dft/pair-exchange.md) of a DFT calculation is taken as it is |
| `cutoff` | float64 | | Å | the largest distance of pairs that interact |
| `offset` | bool | `True` | | whether the exchange energy of a pair is counted from aligned moments, −J (e<sub>i</sub>·e<sub>j</sub> − 1) |
| `dmi` | bonds | `None` | eV, Å | the vectors **D** of the Dzyaloshinskii–Moriya interaction, [bond by bond](#bond-by-bond) |
| `anisotropy` | float64 or (S,) float64 | `0.0` | eV | the constant K of an easy axis, with the energy −K (e·n)² for each atom; negative for an easy plane. (S,) values are those of the `type` 1 to S |
| `axis` | (3,) or (S, 3) float64 | `(0, 0, 1)` | | the axis n, of any length, or one for each `type` |
| `field` | (3,) float64 | `(0, 0, 0)` | T | the magnetic field B |
| `landau` | (2,) or (3,) float64 | `None` | eV/μ<sub>B</sub>², eV/μ<sub>B</sub>⁴, eV/μ<sub>B</sub>⁶ | the coefficients A, B and optionally C of the energy A m² + B m⁴ + C m⁶ of the size m of each moment. The last one that is not 0 must be positive. `None` for no such energy |
| `device` | str | `"cpu"` | | with `"cuda"`, molecular dynamics turns the moments on the [GPU](gpu.md), together with the potentials of an `Overlay` that are there. `compute` itself always runs on the processor |
| `precision` | str | `None` | | the same as for the other calculators on the GPU, and the same for all of an `Overlay`. The moments are always computed in double precision |

### Bond by bond

For atoms that do not move, `exchange` and `dmi` also take a list of bonds, as arrays `(vectors, values)`
or `(vectors, values, types)`:

| Array | Type | Unit | Meaning |
|---|---|---|---|
| `vectors` | (B, 3) float64 | Å | the vector from an atom to its neighbor. A pair takes the bond whose vector is its own within 0.1 Å, and has no interaction if there is none |
| `values` of `exchange` | (B,) or (B, 3, 3) float64 | eV | J of the bond, as a number or as a tensor |
| `values` of `dmi` | (B, 3) float64 | eV | the vector **D** of the bond |
| `types` | (B, 2) int32 | | the `type` of the atom and of its neighbor, 1 or more. Without them the bonds hold for all atoms |

The energy of these bonds is

$$
E = -\sum_{i \ne j} \mathbf e_i \cdot J_{ij}\, \mathbf e_j
  - \sum_{i \ne j} \mathbf D_{ij} \cdot (\mathbf e_i \times \mathbf e_j) .
$$

Give a bond from one of its atoms or from both. Seen from the other atom the vector is reversed, J is
transposed and **D** changes its sign. MDAPY adds the reversed bond where you leave it out. The bonds
must fit the crystal: the same lattice constant and the same orientation. A bond that no pair of atoms
has is refused. With `offset`, −1 goes with J, and for a tensor with the mean of its diagonal.

!!! note "Converting from other codes"
    The sums count every pair twice. If a code counts each pair once, its J is twice that of MDAPY. If
    it writes the energy as $+\mathbf D_{ij} \cdot (\mathbf e_i \times \mathbf e_j)$, its **D** has the
    opposite sign. For a code with both, $\mathbf D_\mathrm{MDAPY} = -\mathbf D / 2$.

In molecular dynamics, hold every atom with a [`Hold`](controls.md), so that the vectors of the pairs stay
those of the bonds. The moments then move, here in a magnet with a Dzyaloshinskii–Moriya interaction:

```python
from mdapy.build import build_crystal
from mdapy.simulation.controls import Hold

a = 3.0  # Å
magnet = build_crystal("sc", a, elements="Fe", repeat=(8, 4, 4))
magnet = magnet.with_columns(magmoms=np.tile([0.6, 0.0, 2.1], (len(magnet), 1)))
bonds = a * np.eye(3)  # along x, y and z
chiral = SpinHamiltonian(
    (bonds, [0.010, 0.010, 0.010]), 3.1, dmi=(bonds, 0.002 * np.eye(3)), anisotropy=5e-4
)
still = Hold(np.ones(len(magnet), dtype=bool))
with MolecularDynamics(magnet, chiral, timestep=0.001) as md:
    md.run(200, thermo=50, controls=[still, SpinLangevin(50, 0.05, seed=1)])
```

An `anisotropy` and an `axis` for each type also work while the atoms move, if the exchange is a curve. With
bonds or `dmi`, the box must be thick enough that no atom is its own neighbor by a tensor.

### The bath of the moments

`SpinLangevin(temperature, damping, *, longitudinal=None, precession=True, seed=None)` of
`mdapy.simulation.controls` is passed to `run` or `iterate` as `controls`. A run accepts one
of them.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `temperature` | float64 or (2,) float64 | | K | the temperature of the bath, 0 or higher, or its values at the start and the end of the run |
| `damping` | float64 | | | the Gilbert damping α, positive, or 0 with `longitudinal`. For the moments of metals it is 0.01 to 0.1 |
| `longitudinal` | float64 | `None` | μ<sub>B</sub>²/(eV ps) | the constant γ of the bath of Ma and Dudarev, positive. This bath acts on the whole vector of each moment, which moves by γ times its field, with random motion that corresponds to the temperature. The part along the moment changes its size. The part across it damps the precession like a Gilbert damping of γ ħ / (g m), which is 0.015 for 100 μ<sub>B</sub>²/(eV ps) and 2.2 μ<sub>B</sub>. With `None` the sizes stay fixed |
| `precession` | bool | `True` | | whether the moments precess about their fields. With `False` the bath alone moves them, for [averages](#averages-without-precession), with one computation of the potential in a step. With `longitudinal`, `damping` must then be 0 |
| `seed` | int32 | `None` | | the seed of the random fields, positive; `None` for a random one. Several runs with the same seed continue [one sequence](ensembles.md#seeds-over-several-runs) |

## Results

A run with moving moments adds these columns to `thermo`:

| Column of `thermo` | Type | Unit | Meaning |
|---|---|---|---|
| `magnetization` | (3,) float64 | μ<sub>B</sub> | the mean moment, as a vector, of the atoms that have one |
| `mean_moment` | float64 | μ<sub>B</sub> | the mean size of those moments |
| `magnetic_energy` | float64 | eV | the energy of the `SpinHamiltonian`, which is part of `potential_energy`; null when another calculator computes fields of the moments |
| `spin_temperature` | float64 | K | the temperature of the moments at this step, computed [from their directions or, when the sizes change, from the vectors](#the-temperature-of-the-moments); null for moments of fixed sizes when another calculator computes fields |

Without moving moments `thermo` does not have these columns.

`compute` of a `SpinHamiltonian` gives the energy, the forces and the virial, and `mforces` if
you ask for them. This is an (N, 3) float64 array, minus the derivative of the
energy with respect to the moment of each atom, in eV per Bohr magneton. It is the field
that turns the moment.

## How it acts

### The energy

Let e<sub>i</sub> be the direction of the moment of atom i and m<sub>i</sub> its size. The
energy is

$$
E = -\sum_{i \ne j} J(r_{ij})\,(\mathbf e_i \cdot \mathbf e_j - 1)
- K \sum_i (\mathbf e_i \cdot \mathbf n)^2 - \mu_B \sum_i m_i\, \mathbf e_i \cdot \mathbf B
+ \sum_i (A m_i^2 + B m_i^4 + C m_i^6).
$$

- The sum counts every pair twice, as is usual for the exchange of shells from spin spirals.
  With `offset=False` the −1 is left out. The last sum is the energy of `landau`. An atom
  whose moment is zero takes no part.
- The exchange of shells and the terms of bonds exert no forces on the atoms. Every atom must
  then be held by a [`Hold`](controls.md), so only the moments move.
- The first vector of the box must be along x and the second in the xy plane, so that the
  axis and the field have the directions you gave.
- The moments are classical. At low temperature they lose their order faster than the
  moments of a real magnet, whose spin waves follow Bose–Einstein statistics.

### The motion and the time step

A moment turns as $d\mathbf e_i / dt = \boldsymbol\omega_i \times \mathbf e_i$ with
$\boldsymbol\omega_i = -(g / \hbar)\, \partial E / \partial \mathbf m_i$ and g = 2. This is
the Larmor precession, at 27.99 GHz in a field of one tesla, whatever the size of the
moment. In a ferromagnet, a spin wave of wave vector q has the angular frequency 4 (J(0) −
J(q)) / (m ħ), where J(q) is the sum of J cos(q·r) over the neighbors.

- **Time step.** The exchange fields in iron turn a moment by one radian in a few
  femtoseconds. A time step of 0.1 to 1 fs follows this. With the fields of another
  calculator, or with `longitudinal`, use 0.5 fs near the Curie temperature.
- **With a `SpinHamiltonian`** and moments of fixed sizes, the moments turn one after the
  other. Each turns about the field of the others as they are at that moment, in the middle
  of the step of the atoms [(Omelyan, Mryglod and Folk
  2001)](../reference/references.md#omelyan2001). `fix nve/spin` of LAMMPS does the same
  [(Tranchida et al. 2018)](../reference/references.md#tranchida2018). The GPU turns the
  moments in another order, cell by cell. The dynamics and its accuracy are the same, but
  the trajectory differs from that on the processor, and also after a restart on the GPU.
- **With the fields of another calculator, or with `longitudinal`**, all moments turn
  together, about the field at the middle of their turn [(Mentink et al.
  2010)](../reference/references.md#mentink2010). MDAPY finds this field iteratively, with
  the mixing of [Anderson (1965)](../reference/references.md#anderson1965). In
  addition to the one of the forces, a step of 1 fs in bcc iron takes about five or six
  computations of the fields, and a step of 0.1 fs two or three. A warning tells you when 20
  are not enough.
- **What is conserved.** A turn keeps the size of the moment. The total energy of the atoms
  and the moments is conserved to second order in the time step, and so is the sum of the
  moments if only the exchange acts. The exchange can therefore pass energy between the
  moments and the atoms, but it cannot change the sum of the moments. Aligned moments lose
  their order only through a bath or an easy axis.

The thermostats, barostats and controls of the atoms act as they do without moments.

### The bath

- **`damping`** turns each moment about
  $(\boldsymbol\omega - \alpha\, \boldsymbol\omega \times \mathbf e + \boldsymbol\eta) / (1 + \alpha^2)$,
  and so toward its field. The random field η has the variance 2α (1 + α²) k<sub>B</sub>T g
  / (m ħ) over the time of a turn and keeps the moments at the temperature T [(Brown
  1963)](../reference/references.md#brown1963). At 0 K the bath only damps, and the moments
  settle into a state of low energy.
- **`longitudinal`** moves each moment as
  $d\mathbf m_i / dt = \gamma\, \mathbf h_i + \boldsymbol\xi_i$, in addition to its turn.
  Here $\mathbf h_i = -\partial E / \partial \mathbf m_i$, and ξ is a random motion of
  variance 2γ k<sub>B</sub>T per unit of time along each direction [(Ma and Dudarev
  2012)](../reference/references.md#ma2012). The moment vectors then have the probability
  density exp(−E / k<sub>B</sub>T), in which a size m has the weight m² of its spherical
  shell. The averages do not depend on γ. It only sets how fast the sizes and the directions
  settle. For iron, Ma and Dudarev fitted 59 μ<sub>B</sub>²/(eV ps) to the loss of
  magnetization of films after a laser pulse.
- **Without `precession`** the bath alone moves the moments, with one computation of the
  potential in a step. With `longitudinal` the averages are correct to second order in the
  time step: the temperature of the moments is 1.5 % too high at 4 fs with γ = 600
  μ<sub>B</sub>²/(eV ps). With `damping` the moments are too cold by about α g
  k<sub>B</sub>T Δt / (2 ħ m), which is 0.2 % for α = 0.1, 1 fs, 2 μ<sub>B</sub> and 300 K.
- **For averages with moments that turn together**, such as a magnetization at a
  temperature, use `longitudinal` alone or with a small `damping`. The damping shifts these
  averages in proportion to α and the time step, by 1 to 2 % of the energy of the moments at
  α = 0.1 and 1 fs. A `SpinHamiltonian` with moments of fixed sizes has no such shift.

### The temperature of the moments

- **Fixed sizes.** `spin_temperature` is the mean square of the torques divided by the mean
  curvature of the energy on the spheres of the moments [(Nurdin and Schotte
  2000)](../reference/references.md#nurdin2000). Without magnetic order the values of single
  steps scatter widely around the temperature and can even be negative. In iron at 1500 K
  their standard deviation was 5200 K with 128 atoms, 190 K with 1024 and 77 K with 8192. In
  a small system the average over a run does not repair this, so use a larger one.
- **Free sizes.** It is the mean of $\mathbf m_i \cdot \partial E / \partial \mathbf m_i$
  divided by 3 k<sub>B</sub>. This needs an energy that rises with the sizes, such as
  `landau`.

### Comparison with LAMMPS { #against-lammps }

The SPIN package of LAMMPS counts each pair once, so the a of its `spin/exchange` is twice
the a used here. `offset` corresponds to its `offset yes`.

LAMMPS turns unit spins of angular momentum ħ, which correspond to moments of 2
μ<sub>B</sub>. With such moments, and without an easy axis or damping, its runs agree with
those of MDAPY step by step.

LAMMPS evaluates the torque of an easy axis and the damping at the start of each turn, which
loses energy in proportion to the time step. MDAPY evaluates them at the middle of the turn,
which conserves the energy.

## Errors

| Raised | When |
|---|---|
| `MissingProperty` | the potential computes fields of the moments, but the system has no `magmoms` column |
| `InvalidParameter` | a parameter of `SpinHamiltonian` is invalid: `exchange` has none of its forms, a number is not finite, `d` or the cutoff is not positive, the distances of the shells are not positive and different, bonds are given twice, differ from their reverse or fit no pair of atoms, the axis is zero, or `landau` is not two or three numbers of which the last that is not 0 is positive |
| `InvalidParameter` | a parameter of `SpinLangevin` is invalid: `damping` is negative, or 0 without `longitudinal`; `longitudinal` is not positive; the temperature is negative; `precession` is not a bool, or is `False` with `longitudinal` and a damping that is not 0 |
| `InvalidParameter` | a run has a `SpinLangevin` although its potential computes no fields of the moments, or in the LAMMPS engine, or it has two of them |
| `InvalidParameter` | an `Overlay` contains two `SpinHamiltonian`, the atoms or the box move with the exchange of shells, bonds or `dmi`, the box is so thin that an atom is its own neighbor by a tensor, or the first vector of the box is not along x or the second not in the xy plane |
| `InvalidParameter` | moments are combined with `beads`, many processes, `"msst"`, a [`Switch`](switching.md), a [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics), a [`Deposit`](deposition.md) or a heat field for the thermal conductivity |

## See also

- [Monte Carlo of magnetic moments](spin-monte-carlo.md) computes averages at a temperature for
  atoms at rest.
- [Spin structure factor](../analysis/spin-structure-factor.md) computes the spin waves of a
  run.
- LAMMPS has [`fix nve/spin`](https://docs.lammps.org/fix_nve_spin.html),
  [`pair_style spin/exchange`](https://docs.lammps.org/pair_spin_exchange.html) and
  [`fix langevin/spin`](https://docs.lammps.org/fix_langevin_spin.html).
- [Omelyan, Mryglod and Folk (2001)](../reference/references.md#omelyan2001) split the steps
  of the moments and the atoms.
- [Tranchida et al. (2018)](../reference/references.md#tranchida2018) describe the same
  splitting in LAMMPS, whose order of turns MDAPY follows, and the exchange curve.
- [Ma, Woo and Dudarev (2008)](../reference/references.md#ma2008) simulate the spin-lattice
  dynamics of iron, with the exchange counted from aligned moments.
- [Brown (1963)](../reference/references.md#brown1963) derives the random field of a moment
  at a temperature.
- [Ma and Dudarev (2012)](../reference/references.md#ma2012) introduce the bath of moments
  whose sizes change.
- [Mentink et al. (2010)](../reference/references.md#mentink2010) turn all moments together
  about the field at the middle of the turn.
- [Leimkuhler and Matthews (2013)](../reference/references.md#leimkuhler2013) share the
  random motion of a step between two steps.
- [Nurdin and Schotte (2000)](../reference/references.md#nurdin2000) derive the temperature
  of a configuration of moments.
