# Green–Kubo conductivity

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there, EAM, a pair potential, NEP, MIRAP of at most one message layer, Stillinger–Weber or Tersoff · [LAMMPS](../simulation/in-lammps.md), with a many-body potential that gives LAMMPS the centroid stress of each atom</p>

Even in equilibrium, heat flows back and forth in a material at random. How strong these
fluctuations are and how long they last determine the thermal conductivity. `green_kubo`
runs [molecular dynamics](../simulation/running.md) without any temperature difference,
records the heat flux and computes the conductivity from its correlation in time. It works
for crystals and liquids.

Unlike the [relaxation-time approximation](thermal-conductivity.md), this method includes
all anharmonic effects and needs no force constants. The atoms are classical particles, so
it does not include quantum effects at low temperature.

The example is solid argon with the
[Lennard-Jones](../simulation/potentials/pair-potentials.md) potential. The 105 000 steps
with 256 atoms take about two minutes:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.transport import green_kubo

argon = LennardJones({"Ar": (0.0104, 3.405)}, 8.5)  # ε in eV, σ in Å, cutoff
crystal = build_crystal("fcc", 5.28, elements="Ar", repeat=4)  # 256 atoms

result = green_kubo(
    crystal,
    argon,
    40.0,
    timestep=0.004,
    equilibration=5000,
    production=100000,
    every=5,
    correlation=10.0,
)
result.kappa, result.errors  # W/(m K)
result  # GreenKubo(0.4546 ± 0.099 W/(m K) at 39.9926 K), the mean of x, y and z
```

Always look at the integral of the correlation against its upper limit. It grows during the
first picoseconds and then stays about constant. At longer times it wanders, because the
correlation contains only noise there:

<!-- skip-test -->
```python
import numpy as np
from mdapy.visualization import plot

mean = np.trace(result.running, axis1=1, axis2=2) / 3
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.times, mean)
    ax.set(xlabel="Correlation time (ps)", ylabel="κ (W/(m K))", ylim=(0, None))
    plot.save(fig, "images/green-kubo", formats=("png",))
```

![Running Green-Kubo integral of argon](images/green-kubo.png)

*Thermal conductivity of solid argon at 40 K from the integral of the heat flux correlation,
against the upper limit of the integral. The curve is the mean of x, y and z, from one run
of 400 ps with 256 atoms.*

## Parameters

`green_kubo(system, potential, temperature, *, timestep=0.001, equilibration=10000, production=100000, every=5, correlation=10.0, blocks=5, seed=1)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column, in a box periodic in every direction. The box is not changed, so it must have the size that belongs to the temperature |
| `potential` | `Calculator` | | | the potential. In MDAPY this can be [EAM](../simulation/potentials/eam.md), a [pair potential](../simulation/potentials/pair-potentials.md), [NEP](../simulation/potentials/nep.md), [MIRAP](../simulation/potentials/mirap.md) with at most one message layer (not MIRAP-X), [Stillinger–Weber](../simulation/potentials/stillinger-weber.md) or [Tersoff](../simulation/potentials/tersoff.md). For LAMMPS, see [The heat flux](#the-heat-flux) |
| `temperature` | float64 | | K | the temperature |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | int32 | 10000 | | the number of steps at constant temperature before the measurement |
| `production` | int32 | 100000 | | the number of steps at constant energy during which the heat flux is recorded |
| `every` | int32 | 5 | | the heat flux is recorded every so many steps |
| `correlation` | float64 | 10 | ps | the upper limit of the integral, which is the longest time difference in the correlation |
| `blocks` | int32 | 5 | | into how many parts the run is divided to estimate the error |
| `seed` | int32 | 1 | | the seed of the starting velocities |

The atoms are first brought to the temperature with a Nosé–Hoover thermostat. The heat flux
is then recorded at constant energy, because a thermostat would disturb it. `temperature` in
the result is the mean of this second part.

**How long to run.** `errors` comes from how much the results of the `blocks` differ. It
falls with the square root of the simulated time. Single runs can be far off. For argon at
40 K, runs of 200 ps with 256 atoms gave between 0.3 and 1.0 W/(m K). The mean of ten such
runs with different seeds is 0.67 ± 0.08 W/(m K) in MDAPY and 0.70 ± 0.06 W/(m K) in LAMMPS.

**How long to correlate.** `correlation` must be long enough for the integral to reach its
final value. Do not make it much longer, because the noise grows with it. A few times the
time over which the integral rises is a good choice.

**How large a box.** Phonons with wavelengths longer than the box are missing, so a small
box can give a conductivity that is too small. Compare boxes of increasing size. For argon
at 40 K, 500 atoms over 800 ps give 0.75 ± 0.14 W/(m K). The relaxation-time approximation
gives 0.81 W/(m K) with the same potential.

### The heat flux

The heat flux needs the energy of each atom and a virial for each atom. The virial can be
divided among the atoms in different ways, and not every way gives the correct heat flux of
a many-body potential.

**In MDAPY**, the virial of an atom comes from how the energies of its neighbors change with
its position, as in GPUMD ([Fan et al. (2015)](../reference/references.md#fan2015)). This
gives the correct heat flux for the potentials in the table above, and other potentials,
such as ADP and MEAM, are refused. For each record, MDAPY computes the forces once more.

**In LAMMPS**, `green_kubo` uses `compute heat/flux` with the [centroid
stress](https://docs.lammps.org/compute_stress_atom.html) of each atom ([Surblys et al.
(2019)](../reference/references.md#surblys2019)). Potentials for which LAMMPS has no
centroid stress, such as Stillinger–Weber and Tersoff, are refused. For pair potentials,
MDAPY and LAMMPS compute the same flux.

**Use MDAPY for EAM.** For EAM, LAMMPS divides the pair forces equally between the two
atoms, which does not give the correct heat flux. On the same trajectories of copper with
the EAM of Zhou, LAMMPS's flux gives a conductivity that is 9 % higher at 300 K, 7.55
against 6.94 W/(m K), and 12 % higher in the liquid at 1600 K.

### From a heat flux of your own

`green_kubo_from_flux(flux, *, interval, volume, temperature, correlation, blocks=5)` does
the same with a heat flux that you recorded in any molecular dynamics. `flux` is a (S, 3)
array of the heat flux times the volume in eV Å/ps, as `compute heat/flux` of LAMMPS writes
it in metal units. `interval` is the time between two records in ps, `volume` is in Å³ and
`temperature` in K.

## Results

`green_kubo` and `green_kubo_from_flux` return a `GreenKubo`. All arrays are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperature` | float64 | K | the temperature |
| `volume` | float64 | Å³ | the volume |
| `times` | (C,) float64 | ps | the time differences of the correlation, starting at 0 |
| `running` | (C, 3, 3) float64 | W/(m K) | the conductivity when the integral ends at each of these times |
| `kappa` | (3, 3) float64 | W/(m K) | the conductivity, which is the last value of `running` |
| `errors` | (3, 3) float64 | W/(m K) | the standard error of `kappa`, from the blocks |
| `flux` | (S, 3) float64 | eV Å/ps | the recorded heat flux times the volume |

## Errors

`green_kubo` raises `InvalidParameter` when

- the box is not periodic in every direction;
- the temperature or a number of steps is not positive;
- `potential` is not a calculator, or does not give the heat flux.

It also raises the errors of `green_kubo_from_flux` and of
[`MolecularDynamics`](../simulation/running.md).

`green_kubo_from_flux` raises `InvalidParameter` when

- `flux` is not (S, 3), or contains values that are not finite;
- `interval`, `volume`, `temperature` or `correlation` is not positive;
- `blocks` is not an integer of at least 2, or a block is shorter than `correlation`.

## Definition

The heat flux is

$$
\mathbf J = \frac{1}{V}\Big[\sum_i e_i \mathbf v_i + \sum_i \mathsf S_i \mathbf v_i\Big],
$$

where $V$ is the volume of the box, $\mathbf v_i$ the velocity of atom $i$, $e_i$ its
kinetic and potential energy, and $\mathsf S_i$ its virial, as described in [The heat
flux](#the-heat-flux). The thermal conductivity at the temperature $T$ is

$$
\kappa_{\alpha\beta} = \frac{V}{k_B T^2} \int_0^{\tau} \langle J_\alpha(0)\, J_\beta(t)
\rangle\, dt,
$$

where $\alpha$ and $\beta$ are the Cartesian directions x, y and z, and $k_B$ is the
Boltzmann constant. $\langle J_\alpha(0)\, J_\beta(t) \rangle$ is the correlation of the
flux at the time difference $t$, averaged over all starting times in the run and made
symmetric in $\alpha$ and $\beta$. The integral is computed with the trapezoidal rule up to
$\tau$, which is `correlation` ([Schelling et al.
(2002)](../reference/references.md#schelling2002)).

!!! quote "Please cite"

    [Schelling et al. (2002)](../reference/references.md#schelling2002), and [Surblys et al.
    (2019)](../reference/references.md#surblys2019) for the heat flux of many-body
    potentials.
