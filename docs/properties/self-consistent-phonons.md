# Self-consistent phonons

`self_consistent_phonons` computes the phonons of a crystal at a temperature with quantum
statistics, so it includes the zero point motion of the atoms. Use it when
[harmonic phonons](phonons.md) do not describe the crystal and molecular dynamics does not
either: for light atoms, for temperatures below the Debye temperature, and for crystals that
are unstable at rest but are held in place by the vibrations of their atoms. Harmonic phonons
of such a crystal have imaginary frequencies, which leave its free energy undefined.

The function looks for the harmonic crystal that describes the real one best at the
temperature. It displaces the atoms of a supercell at random, as they would move in the
harmonic crystal, computes the forces with your potential, and fits new force constants to
them. It repeats this until the force constants no longer change. The result has the lowest
free energy of all harmonic crystals.

The example is body-centered cubic magnesium with an EAM potential. At rest, this crystal is
unstable: a transverse wave with the wave vector N turns it into the hexagonal
close-packed structure. The calculation takes less than a second:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell, self_consistent_phonons
from mdapy.simulation import minimize

potential = EAM.zhou(["Mg"])
crystal = build_crystal("bcc", 3.57, elements="Mg")
cell = primitive_cell(minimize(crystal, potential, cell="isotropic").system)

cold = phonons(cell, potential)
hot = self_consistent_phonons(cell, potential, 300.0)

print(cold.frequencies([0, 0, 0.5])[0])  # THz, at N: -1.03, imaginary
print(hot.phonons.frequencies([0, 0, 0.5])[0])  # 1.27
print(hot.free_energy(), hot.free_energy_error)  # eV per atom
print(hot.pressure, hot.pressure_error)  # GPa
```

`hot.phonons` is a [`Phonons`](phonons.md#results), so you get band structures, densities of
states and all other results in the same way as for harmonic phonons:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    for result, name, color in (
        (cold, "at rest", "0.6"),
        (hot.phonons, "300 K", "#0072B2"),
    ):
        bands = result.band_structure("bcc")
        lines = ax.plot(bands.distances, bands.frequencies, color=color, lw=1.2)
        lines[0].set_label(name)
    ax.set_xticks([d for d, _ in bands.labels], [label for _, label in bands.labels])
    for d, _ in bands.labels:
        ax.axvline(d, color="0.8", lw=0.6)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xlim(bands.distances[0], bands.distances[-1])
    ax.set_ylabel("Frequency (THz)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    plot.save(fig, "images/self-consistent-phonons", formats=("png",))
```

![Phonons of bcc magnesium at rest and at 300 K](images/self-consistent-phonons.png)

*Phonon bands of bcc magnesium, harmonic (gray) and self-consistent at 300 K (blue), in the
same box. Imaginary frequencies are drawn as negative ones. At rest, one branch is imaginary
around N. At 300 K all frequencies are real.*

!!! warning "Real frequencies do not prove that the crystal is stable"
    The self-consistent force constants belong to a harmonic crystal that exists, so their
    frequencies are always real at the wave vectors of the supercell. In this example they are
    real at 100 K too, but in molecular dynamics at 100 K with the same potential the crystal
    leaves the bcc structure. From 200 K on, it stays bcc. To find out whether a crystal is
    stable against small shifts of its atoms, compute the [curvature of its free
    energy](free-energy-curvature.md). To find out whether another structure is more stable,
    compare the free energies, or run molecular dynamics where quantum effects are small.

## Parameters

`self_consistent_phonons(cell, potential, temperature, *, supercell=None, quantum=True, start=None, num_frames=100, max_rounds=30, tolerance=0.02, symmetry=None, seed=1, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cell` | `System` | | | the cell of the crystal, periodic in every direction, best its primitive cell. Each atom needs an element or a mass. The box does not change |
| `potential` | `Calculator` | | | any calculator of energies and forces |
| `temperature` | float64 | | K | the temperature. At 0 K only the zero point motion remains |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | the supercell in which the atoms are displaced, with the same default as in [`phonons`](phonons.md#parameters) |
| `quantum` | bool | `True` | | quantum statistics, or classical statistics with `False` |
| `start` | `Phonons` | | | the phonons to start from, of the same cell and supercell. The default is the harmonic phonons |
| `num_frames` | int32 | 100 | | the number of supercells in each round, an even number, at least 4 |
| `max_rounds` | int32 | 30 | | the largest number of rounds |
| `tolerance` | float64 | 0.02 | THz | the calculation stops when the change of the frequencies and their statistical error are both below this value. Both are root mean squares over the modes |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry of the crystal, found by [spglib](../analysis/space-group.md). `None` means `True` |
| `seed` | int32 | 1 | | the seed of the random displacements |
| `progress` | callable | `None` | | called as `progress(done, total)` with the supercells computed. `total` is the number for `max_rounds` |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which raises `Cancelled` |

**Many temperatures.** Pass the result of one temperature as the `start` of the next. This saves
rounds:

```python
start = None
for temperature in (200.0, 400.0, 600.0):
    result = self_consistent_phonons(cell, potential, temperature, start=start)
    start = result.phonons
    print(temperature, result.free_energy(), result.num_frames)
```

**How many frames.** The frames of all rounds count, each with a weight. A smaller `num_frames`
therefore costs more rounds but not much accuracy, and is a good choice for DFT. To make the
statistical error smaller, lower `tolerance`: the calculation then adds rounds until it is
reached. The error falls with the square root of the number of frames.

**Atoms with free places.** If the symmetry allows the atoms to shift inside the cell, their mean
places change with the temperature. The function finds them together with the force constants,
and `phonons.cell` has the atoms there.

**The volume.** The box is kept. To include the thermal expansion, repeat the calculation for
several volumes and take the one with the `pressure` you want.

## Results

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `phonons` | `Phonons` | | the phonons of the self-consistent force constants |
| `converged` | bool | | whether `tolerance` was reached. If not, raise `max_rounds` or `num_frames` |
| `free_energy(mesh=20)` | float64 | eV/atom | the free energy, including the energy of the crystal at rest. The harmonic part is summed over a mesh of wave vectors. With `mesh=None` it is summed over the wave vectors of the supercell only |
| `free_energy_error` | float64 | eV/atom | its standard error |
| `anharmonic_energy` | float64 | eV/atom | the mean potential energy minus the mean potential energy of the harmonic crystal |
| `frequency_error` | float64 | THz | the standard error of the frequencies, as a root mean square |
| `stress`, `stress_error` | (3, 3) float64 | GPa | the stress with the motion of the atoms, positive under tension, and its standard error. `None` if the calculator does not compute the virial |
| `pressure`, `pressure_error` | float64 | GPa | the pressure and its standard error |
| `temperature`, `quantum` | float64, bool | K | the temperature and the statistics |
| `num_frames` | int64 | | the number of supercells computed |
| `effective_frames` | float64 | | how many frames of equal weight would hold as much information |
| `curvature(cutoff_third, cutoff_fourth=None)` | `FreeEnergyCurvature` | | the phonons of the [free energy curvature](free-energy-curvature.md), which show whether the crystal is stable |
| `history` | dict of float64 arrays | | one value per round of `change` and `error` (THz), `lowest_frequency` (THz), `free_energy` and `free_energy_error` (eV/atom, with `mesh=None`), and `effective_frames` |

### What the frequencies mean

The self-consistent frequencies are those of the best harmonic crystal. They determine the
mean motion of the atoms and the free energy. The frequencies measured by neutron or X-ray
scattering are related to the curvature of the free energy when the mean places of the atoms
shift. This curvature contains two more terms, from the third and fourth derivatives of the
energy ([Bianco et al. (2017)](../reference/references.md#bianco2017)). The term from the third
derivatives lowers the frequencies. A phase transition of second order shows in the curvature and
not in the self-consistent frequencies. [`SelfConsistentPhonons.curvature`](free-energy-curvature.md)
computes it from the supercells of the calculation. MDAPY does not compute the lifetimes of the
phonons here.

[`thermal_phonons`](thermal-phonons.md) fits force constants to classical molecular dynamics.
Its frequencies include the softening by the third derivatives. They are therefore
lower than those of `self_consistent_phonons` with `quantum=False`, and the difference grows in
proportion to the temperature. In copper with an EAM potential, it is up to 0.03 THz at 75 K and
0.11 THz at 300 K.

| | `phonons` | `thermal_phonons` | `self_consistent_phonons` |
|---|---|---|---|
| Atoms | at rest | classical, in molecular dynamics | quantum or classical |
| Low temperatures | yes | no | yes |
| Crystals unstable at rest | no | if they are stable in the dynamics | yes |
| Free energy | harmonic | harmonic | with the anharmonic part, an upper bound of the real one |
| Density of the atoms | | the real one | a Gaussian |

## With forces from another program

The two steps of a round are also available on their own, for example to compute the forces with
DFT jobs. `Phonons.thermal_supercells(temperature, *, count=1, quantum=True, seed=None)` returns
`2 * count` supercells with random displacements: each pattern and its opposite. When they have
their forces, [`force_constants`](force-constants.md) fits the next force constants. Repeat both
steps until the frequencies no longer change. In a strongly anharmonic crystal, the frequencies can
swing from step to step, so go only half of the way to the new force constants:

```python
from mdapy.properties.phonons import ForceConstants, force_constants

# start from another temperature
start = phonons(cell, potential, supercell=4)
hotter = self_consistent_phonons(cell, potential, 600.0, start=start)
result = hotter.phonons
for step in range(6):
    frames = result.thermal_supercells(300.0, count=50, seed=step)
    frames = [potential.compute(f, ("energy", "forces")).attach(f) for f in frames]
    fitted = force_constants(cell, frames).second
    mixed = 0.5 * (result.force_constants + fitted)  # go half of the way
    result = ForceConstants(cell, result.supercell, mixed).phonons()
    print(result.frequencies([0, 0, 0.5])[0])
```

Here the EAM potential takes the place of the other program. Each step of this
loop uses only its own frames, and the loop does not compute the free energy. If you write a
calculator around the program, `self_consistent_phonons` uses all frames and computes the free
energy too. See [Writing a calculator](../simulation/potentials/writing.md).

## Errors

`self_consistent_phonons` raises

- `InvalidParameter` when the box is not periodic in every direction, the temperature is negative
  or is 0 K with classical statistics, `num_frames` is odd or below 4, another option is out of
  range, the potential does not compute energies and forces, `start` belongs to another crystal or
  supercell, or a round has too few frames for the free force constants;
- `Cancelled` when it is cancelled.

It does not raise an error when `max_rounds` is reached: look at `converged`. `free_energy` raises
`InvalidParameter` when the frequencies are imaginary between the wave vectors of the supercell.
A larger supercell helps then. `thermal_supercells` raises `InvalidParameter` for phonons with
imaginary frequencies.

## Definition

A harmonic crystal with the force constants $\Phi$ and the mean places $R$ of the atoms has a
Gaussian density of the displacements $u$. For the potential energy $V$, the free energy $F$ of
the real crystal satisfies

$$
F \le F_\Phi + \Big\langle V - \tfrac12\, u\,\Phi\,u \Big\rangle_{R,\Phi},
$$

where $F_\Phi$ is the free energy of the harmonic crystal and the average is over its density. The
right side is lowest when

$$
\langle f \rangle_{R,\Phi} = 0, \qquad
\Phi = \Big\langle \frac{\partial^2 V}{\partial R\,\partial R} \Big\rangle_{R,\Phi}
$$

([Hooton (1955)](../reference/references.md#hooton1955), [Errea et al.
(2014)](../reference/references.md#errea2014)). For a Gaussian density, this average of the second
derivatives is also the $\Phi$ that fits the forces $f$ of the displaced atoms best by least squares
([van Roekeghem et al. (2021)](../reference/references.md#vanroekeghem2021)). MDAPY therefore fits the
force constants, with the symmetry of the crystal and for all pairs of atoms in the supercell. The
covariance of the displacements is

$$
\langle u\,u^T \rangle = M^{-1/2} \sum_\mu e_\mu \frac{\hbar}{2\omega_\mu}
\coth\!\Big(\frac{\hbar\omega_\mu}{2 k_B T}\Big) e_\mu^T\, M^{-1/2},
$$

with the masses $M$, frequencies $\omega_\mu$ and polarization vectors $e_\mu$ of the modes. In the
classical case, $k_B T/\omega_\mu^2$ replaces the factor between the vectors.

The frames of earlier rounds have other densities. Each frame gets the weight
$\rho / \sum_k (n_k/N)\,\rho_k$, where $\rho$ is the present density and $\rho_k$ is the density of
round $k$ with its $n_k$ of the $N$ frames. The stress is the derivative of the free energy with
respect to the strain ([Monacelli et al. (2018)](../reference/references.md#monacelli2018)). The errors
come from ten groups of frames, by leaving out one group at a time.

!!! quote "Please cite"
    [Errea et al. (2014)](../reference/references.md#errea2014) for the method, and [van Roekeghem et al.
    (2021)](../reference/references.md#vanroekeghem2021) for the fit.
