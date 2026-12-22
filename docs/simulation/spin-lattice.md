# Spin-lattice dynamics

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) with the potential of the atoms there · in one process · not in LAMMPS</p>

!!! tip "With a LAMMPS potential"
    The LAMMPS engine does not move the moments. Add their energy to the potential of
    LAMMPS, `Overlay([LAMMPS(...), SpinHamiltonian(...)])`: an `Overlay` runs in MDAPY's
    dynamics, with or without `engine="mdapy"`, LAMMPS computing the forces of the atoms
    and the moments moving as on this page.

With a potential that gives the fields of magnetic moments,
[molecular dynamics](running.md) moves the moments of the atoms together with the atoms.
`SpinHamiltonian` is such a potential: each moment precesses about the field that the
exchange with its neighbors, an easy axis and a magnet make, and the exchange, which
changes with the distance of a pair, pushes the atoms: the moments and the lattice trade
energy. `SpinLangevin`, a [control](controls.md), is the bath of the moments, as a
thermostat is that of the atoms. The moments are classical vectors, of fixed sizes
unless the bath is given `longitudinal`: then
[their sizes change too](#moments-of-free-sizes).

The moments move whenever the system has the column `magmoms` and the potential gives
`mforces`, the fields of the moments: there is no switch. A `SpinHamiltonian` does, alone
or in an `Overlay`, and so does any calculator whose `implemented` lists `mforces`, such
as a machine-learned potential of atoms and moments.

The moments are the column `magmoms` of the system, in Bohr magnetons. Iron with its
moments aligned, warmed by a thermostat on the atoms and a bath on the moments, both at
the same temperature:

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

`thermo` records the mean moment, the energy of the moments and their temperature beside
those of the atoms:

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

*a: The mean moment of the atoms falls from the 2.2 μ<sub>B</sub> of aligned moments as
the bath turns them, further at a higher temperature. b: At 500 K the moments, which
start aligned at 0 K, and the atoms reach the temperature of their baths.*

`md.system` and the frames of a run hold the moments as they are, in `magmoms`.

## Moments of free sizes

The moment of an atom of a metal changes its size as well as its direction when the
metal warms. `landau` gives each moment an energy of its size, and `longitudinal` of the
bath lets the sizes move in it at the temperature:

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

The exchange of a `SpinHamiltonian` holds the directions of the moments only, so that
the sizes are those of one moment in the well, of density m² exp(−(A m² + B m⁴) /
k<sub>B</sub>T):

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

*a: The sizes of the moments of the last 1.5 ps beside the density of one moment in the
well at 1000 K. b: The temperature of the moments, which start aligned and below the
size of lowest energy, and that of the atoms; that of 128 moments scatters.*

## Averages without precession

!!! warning "The time of the moments means nothing here"
    `SpinLangevin(..., precession=False)` is for the averages of moments at a
    temperature: a magnetization, a Curie temperature, the sizes of the moments. The bath
    alone moves the moments, to where they are found at the temperature and not as they
    move in time: no spin wave, no relaxation time and nothing else that happens in time
    is that of the magnet. The atoms move as ever, among moments that do not: of the
    lattice too, take the averages only.

The precession does not change where the moments are found at a temperature, and
following it costs four computations of the potential in a time step that their fastest
turns limit. Without it a step takes one computation, that of the forces, and the time
step of the atoms:

```python
bath = SpinLangevin(1000, 0.0, longitudinal=100.0, precession=False, seed=2)
with MolecularDynamics(iron, potential, timestep=0.001) as md:
    md.velocities(2000, seed=1)
    md.run(500, ensemble="nvt", temperature=1000, thermo=10, controls=[bath])
    still = md.thermo
```

With `longitudinal` the moments move as vectors and their sizes change, and the damping
is 0; without it the damping of Gilbert alone moves each moment on its sphere, its size
kept.

`thermo` gains `mean_moment`, the mean size of the moments. With `"npt"` the box
follows the pressure of the atoms and the moments together, which gives the lattice
constant of a magnet at a temperature; with every atom held by a
[`Hold`](controls.md) the moments move on a lattice at rest.

## Parameters

`SpinHamiltonian(exchange, cutoff, *, offset=True, anisotropy=0.0, axis=(0, 0, 1),
field=(0, 0, 0), landau=None, device="cpu", precision=None)` of `mdapy.calculators`, a calculator: alone it is the energy of moments
on atoms, and `Overlay([potential, spins])` adds it to the potential of the atoms.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `exchange` | (3,) float64, or two (S,) float64 | | eV, Å | the exchange J of a pair with its distance r: `(a, b, d)`, the curve J(r) = 4a (r/d)² (1 − b (r/d)²) exp(−(r/d)²), a in eV, d in Å; or `(distances, couplings)`, the J of shells of neighbors in eV at their distances in Å, for atoms that do not move |
| `cutoff` | float64 | | Å | the largest distance of pairs that interact |
| `offset` | bool | `True` | | the exchange energy of a pair counted from aligned moments, −J (e<sub>i</sub>·e<sub>j</sub> − 1) |
| `anisotropy` | float64 | `0.0` | eV | K of an easy axis, the energy −K (e·n)² of each atom; negative for an easy plane |
| `axis` | (3,) float64 | `(0, 0, 1)` | | the axis n, of any length |
| `field` | (3,) float64 | `(0, 0, 0)` | T | the magnetic field B |
| `landau` | (2,) or (3,) float64 | `None` | eV/μ<sub>B</sub>², eV/μ<sub>B</sub>⁴, eV/μ<sub>B</sub>⁶ | A, B and, when three, C of the energy A m² + B m⁴ + C m⁶ of the size m of each moment; the last that is not 0 positive. `None`, no such energy |
| `device` | str | `"cpu"` | | `"cuda"`: molecular dynamics turns the moments on the [GPU](gpu.md), with the potentials of an `Overlay` that are there; `compute` itself always runs on the processor |
| `precision` | str | `None` | | as for the other calculators on the GPU, of which an `Overlay` takes the same; the moments are computed in double precision with either |

`SpinLangevin(temperature, damping, *, longitudinal=None, precession=True, seed=None)` of
`mdapy.simulation.controls`, given to `run` or `iterate` by `controls`, one in a run.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `temperature` | float64 or (2,) float64 | | K | the temperature of the bath, 0 or more, or its values at the start and the end of the run |
| `damping` | float64 | | | the damping of Gilbert α, positive, or 0 with `longitudinal`; 0.01 to 0.1 for the moments of metals |
| `longitudinal` | float64 | `None` | μ<sub>B</sub>²/(eV ps) | the constant γ of the bath of Ma and Dudarev on the whole vector of each moment, positive: the moment moves by γ times its field, with a random motion of the temperature. Its part along the moment changes the size; its part across the moment damps the turn as a damping of Gilbert of γ ħ / (g m), 0.015 for 100 μ<sub>B</sub>²/(eV ps) and 2.2 μ<sub>B</sub>. `None`, the sizes stay |
| `precession` | bool | `True` | | whether the moments precess about their fields; `False`: the bath alone moves them, for [averages](#averages-without-precession), with one computation of the potential in a step, and with `longitudinal` the damping is 0 |
| `seed` | int32 | `None` | | the seed of the random fields, positive; `None`, a random one; the runs with a seed draw [one sequence](ensembles.md#seeds-over-several-runs) |

## Results

| Column of `thermo` | Type | Unit | Meaning |
|---|---|---|---|
| `magnetization` | (3,) float64 | μ<sub>B</sub> | the mean moment of the atoms that have one |
| `mean_moment` | float64 | μ<sub>B</sub> | the mean size of those moments |
| `magnetic_energy` | float64 | eV | the energy of the `SpinHamiltonian`, a part of `potential_energy`; null when another calculator gives fields too |
| `spin_temperature` | float64 | K | the temperature of the moments as they are: of their directions when the sizes stay, of the vectors when they change; null for moments of fixed sizes in the fields of another calculator |

They are null in runs without moments that move. `compute` of a
`SpinHamiltonian` gives `mforces` with the energy, the forces and the virial when asked:
(N, 3) float64, minus the derivative of the energy with the moment of each atom in eV per
Bohr magneton, the field that turns the moment.

## How it acts

- With e<sub>i</sub> the direction of the moment of atom i and m<sub>i</sub> its size,
  the energy is
  $E = -\sum_{i \ne j} J(r_{ij})\,(\mathbf e_i \cdot \mathbf e_j - 1)
  - K \sum_i (\mathbf e_i \cdot \mathbf n)^2 - \mu_B \sum_i m_i\, \mathbf e_i \cdot \mathbf B
  + \sum_i (A m_i^2 + B m_i^4 + C m_i^6)$,
  every pair counted twice, as the exchange of shells from spin spirals is given; without
  `offset` the −1 is left out, and the last sum is that of `landau`. An atom whose moment
  is zero takes no part.
- A moment turns as
  $d\mathbf e_i / dt = \boldsymbol\omega_i \times \mathbf e_i$ with
  $\boldsymbol\omega_i = -(g / \hbar)\, \partial E / \partial \mathbf m_i$, g = 2: the
  Larmor precession, 27.99 GHz in a field of a tesla whatever the size of the moment. A
  spin wave of wave vector q in a ferromagnet turns at 4 (J(0) − J(q)) / (m ħ), J(q) the
  sum of J cos(q·r) over the neighbors.
- A step takes half a step of the velocities, half a step of the moments, the step of
  the positions, half a step of the moments at the new positions, the forces, and half a
  step of the velocities [(Omelyan, Mryglod and Folk 2001)](../reference/references.md#omelyan2001).
  Half a step of the moments turns them one after the other in the order of the atoms for
  a quarter of the time step, then again in the opposite order, each about the field of
  the others as they are at that moment, as LAMMPS's `fix nve/spin`
  [(Tranchida et al. 2018)](../reference/references.md#tranchida2018). The thermostats,
  barostats and controls of the atoms act as without moments.
- On the GPU the moments turn cell by cell: the box is cut into cells wider than the
  cutoff and the skin of the neighbor list, of eight colors, the cells of a color are
  swept together and the colors one after the other, the atoms of a cell in their order;
  the order is found again whenever the neighbor list is built. It is another order of
  the same sweep, with the same accuracy and the same kept quantities, so that a run on
  the GPU and a run on the processor follow the same dynamics but not the same
  trajectory, and neither does a run on the GPU continued from a restart, whose first
  step builds the list anew.
- Each turn keeps the size of the moment and, with atoms that do not move, the energy.
  With atoms that move, the total energy of the atoms and the moments is kept to the
  second order of the time step. The sum of the moments, which the exchange alone keeps,
  is kept to the second order too. Exchange fields turn the moments of iron by a radian in
  a few femtoseconds: a time step of 0.1 to 1 fs follows them.
- The exchange alone passes energy between the moments and the atoms but leaves the sum
  of the moments as it is: the moments lose their order to a bath, or to an easy axis.
- The bath turns each moment about
  $(\boldsymbol\omega - \alpha\, \boldsymbol\omega \times \mathbf e + \boldsymbol\eta) / (1 + \alpha^2)$:
  the damping turns it toward its field, and the random field η, of variance
  2α (1 + α²) k<sub>B</sub>T g / (m ħ) over the time of a turn, keeps the moments at the
  temperature T [(Brown 1963)](../reference/references.md#brown1963). At 0 K it only damps,
  and the moments settle into a state of low energy.
- `spin_temperature` is the mean square of the torques over the mean curvature of the
  energy on the spheres of the moments
  [(Nurdin and Schotte 2000)](../reference/references.md#nurdin2000), which is the
  temperature of moments in equilibrium. In a small system without magnetic order its
  value of one frame scatters and its mean lies high: the mean torque and the mean
  curvature of many atoms give it.
- The moments are classical: at low temperature they lose their order faster than the
  moments of a real magnet, whose spin waves follow the statistics of Bose and Einstein.
  Without `longitudinal` their sizes do not change, which leaves out the change of the
  moments of metals near the Curie temperature.
- The sweeps above need the energy as pairs of moments, which a `SpinHamiltonian`
  gives. With the fields of another calculator, or with `longitudinal`, all the moments
  move together once in a step: half a step of the velocities, half a step of the
  positions, the step of the moments, half a step of the positions, the forces, and half
  a step of the velocities. The moments turn about the field at the middle of their
  turn, which a first turn about the field at its start finds
  [(Mentink et al. 2010)](../reference/references.md#mentink2010) and further turns
  about the field at the middle found so far settle, to 10⁻⁵ μ<sub>B</sub> of every
  moment: a computation of the fields for each, two to six in a step by how far the
  moments turn, besides that of the forces. Each starts from the last three middles mixed
  [(Anderson 1965)](../reference/references.md#anderson1965). Only the part of a field
  across its moment turns it. The total energy is kept to the second order of the time
  step. Moments without order turn fast, those of iron near its Curie temperature by a
  quarter of a radian in a femtosecond and some by twice that: take a time step of 0.5 fs
  there. A warning says when the turn does not settle in 20 computations.
- With `longitudinal` each moment moves as
  $d\mathbf m_i / dt = \gamma\, \mathbf h_i + \boldsymbol\xi_i$ besides its turn, with
  $\mathbf h_i = -\partial E / \partial \mathbf m_i$ and a random motion ξ of variance
  2γ k<sub>B</sub>T in a unit of time along each direction
  [(Ma and Dudarev 2012)](../reference/references.md#ma2012). It moves the three
  components of a moment alike, so that the moments are kept at exp(−E / k<sub>B</sub>T)
  in the volume of their vectors, in which a size m has the weight m² of its shell. The
  same γ sets how fast the sizes and the directions settle. For iron Ma and Dudarev took
  the damping that fits the loss of magnetization of films after a laser pulse, which is
  γ = 59 μ<sub>B</sub>²/(eV ps); averages at a temperature do not depend on it. The
  random motion of a step is shared between two steps
  [(Leimkuhler and Matthews 2013)](../reference/references.md#leimkuhler2013), which
  makes the averages right to the second order of the time step.
- Without `precession` a step is that of the bath alone: half a step of the
  velocities, the step of the positions with that of the moments at its middle, the
  forces and the fields, and half a step of the velocities. With `longitudinal` it is
  the motion above without the turn, whose averages are right to the second order of
  the time step: those of a well of curvature 0.3 eV/μ<sub>B</sub>² stay within their
  errors of 0.1 % at 1 and at 2 fs with γ = 600 μ<sub>B</sub>²/(eV ps), and the
  temperature of the moments is 1.5 % high at 4 fs. Without `longitudinal` each moment
  moves on its sphere by the damping of Gilbert, the constant α g m / ħ, along the great
  circle of its step; there the error is of the first order of the time step: the
  moments are colder by about α g k<sub>B</sub>T Δt / (2 ħ m), 0.2 % for α = 0.1, 1 fs,
  2 μ<sub>B</sub> and 300 K.
- `spin_temperature` of moments of free sizes is the mean of
  $\mathbf m_i \cdot \partial E / \partial \mathbf m_i$ over 3 k<sub>B</sub>, which is
  the temperature of moments in equilibrium; it needs an energy that rises with the
  sizes, as that of `landau`.
- For averages of moments that move together, as a magnetization at a temperature, take
  `longitudinal` alone or with a small `damping`: the damping of Gilbert shifts them in
  proportion to α and the time step in that scheme, by 1 to 2 % of the energy of the
  moments at α = 0.1 and 1 fs, and `longitudinal` does not. The sweeps of a
  `SpinHamiltonian` alone with moments of fixed sizes have no such shift.
- With the exchange of shells no force comes from the moments, and every atom must be
  held by a [`Hold`](controls.md): the dynamics is that of the moments alone.
- The box needs its first vector along x and its second in the xy plane, so that the
  axis and the field are those of the system.
- LAMMPS's SPIN package counts a pair once, so that its a of `spin/exchange` is twice
  this one; `offset` is its `offset yes`. It turns unit spins of angular momentum ħ,
  which are moments of 2 μ<sub>B</sub>: with those, and without an easy axis or damping,
  its runs are MDAPY's step by step. It takes the pull of an easy axis and the damping at
  the start of each turn, which loses energy in proportion to the time step; MDAPY takes
  them at the middle of the turn, which keeps it.

## Errors

| Raised | When |
|---|---|
| `MissingProperty` | the system has no `magmoms` column and the potential gives the fields of moments |
| `InvalidParameter` | the exchange is neither form, a number is not finite, `d` or the cutoff is not positive, the distances of shells are not positive and different, the axis is zero, `landau` is not two or three numbers whose last that is not 0 is positive |
| `InvalidParameter` | the damping is negative, or 0 without `longitudinal`; `longitudinal` is not positive; the temperature is negative; `precession` is not a bool, or is `False` with `longitudinal` and a damping that is not 0 |
| `InvalidParameter` | a `SpinLangevin` in a run whose potential gives no fields of moments, with the LAMMPS engine, or two in a run |
| `InvalidParameter` | two `SpinHamiltonian` in an `Overlay`; atoms that move with the exchange of shells; a box turned away from x and the xy plane |
| `InvalidParameter` | moments with `beads`, on many processes, with `"msst"`, a [`Switch`](switching.md) or thermal conductivity by a heat field |

## See also

- [Spin structure factor](../analysis/spin-structure-factor.md): the spin waves of a run.
- [`fix nve/spin`](https://docs.lammps.org/fix_nve_spin.html),
  [`pair_style spin/exchange`](https://docs.lammps.org/pair_spin_exchange.html) and
  [`fix langevin/spin`](https://docs.lammps.org/fix_langevin_spin.html) of LAMMPS
- [Omelyan, Mryglod and Folk (2001)](../reference/references.md#omelyan2001): the
  splitting of the steps of moments and atoms.
- [Tranchida et al. (2018)](../reference/references.md#tranchida2018): the same in
  LAMMPS, whose sweeps MDAPY follows, and the exchange curve.
- [Ma, Woo and Dudarev (2008)](../reference/references.md#ma2008): spin-lattice dynamics
  of iron, the exchange counted from aligned moments.
- [Brown (1963)](../reference/references.md#brown1963): the random field of a moment at
  a temperature.
- [Ma and Dudarev (2012)](../reference/references.md#ma2012): the bath of moments whose
  sizes change.
- [Mentink et al. (2010)](../reference/references.md#mentink2010): the turn of all the
  moments together about the field at its middle.
- [Leimkuhler and Matthews (2013)](../reference/references.md#leimkuhler2013): the
  random motion of a step shared between two.
- [Nurdin and Schotte (2000)](../reference/references.md#nurdin2000): the temperature of
  a configuration of moments.
