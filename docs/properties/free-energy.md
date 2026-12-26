# Free energy

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there · [LAMMPS](../simulation/in-lammps.md)</p>

`free_energy` computes the free energy per atom of a solid or a liquid from [molecular
dynamics](../simulation/running.md). At one temperature it changes the interaction gradually
into that of a system whose free energy is known. From there it follows the free energy to
other temperatures. The temperature at which the free energies of two phases are equal is
where they coexist, for example the melting point.

The example is solid argon at 40 K and zero pressure, with the
[Lennard-Jones](../simulation/potentials/pair-potentials.md) potential of MDAPY:

```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import free_energy

argon = LennardJones({"Ar": (0.0104, 3.4)}, 8.5, shift=True)
crystal = minimize(
    build_crystal("fcc", 5.26, elements="Ar", repeat=3),
    argon,
    cell="full",
    max_stress=1e-4,
).system
solid = free_energy(
    crystal, argon, 40.0, timestep=0.002, equilibration=4.0, switching=20.0
)
solid.free_energy, solid.dissipation  # about -0.0743 eV and 6e-5 eV per atom
```

For the same crystal LAMMPS gives −0.07428 eV per atom and MDAPY −0.07430. Both are means of
three seeds, with standard errors of 1e-5 eV.

## The melting point of copper

The free energies of solid and liquid copper cross at the melting point. This example uses
5324 atoms for each phase and the EAM potential of Mishin et al. on a
[GPU](../simulation/gpu.md):

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import free_energy

potential = EAM("Cu_mishin1.eam.alloy", device="cuda")  # the file of LAMMPS
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu", repeat=(11, 11, 11)),
    potential,
    cell="full",
    max_stress=1e-4,
).system

temperatures = np.arange(1000.0, 1601.0, 25.0)
options = dict(switching=100, scan=300, repeats=2)
solid = free_energy(crystal, potential, temperatures, **options)
liquid = free_energy(
    crystal, potential, temperatures[::-1], phase="liquid", equilibration=15, **options
)
solid.free_energy  # eV per atom at each temperature
melting = solid.crossing(liquid)
melting.temperature, melting.latent_heat  # 1327 K, 0.124 eV per atom
```

Plot the difference between the two free energies:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    difference = liquid.free_energy[::-1] - solid.free_energy
    ax.plot(solid.temperatures, 1e3 * difference)
    ax.axhline(0.0, color="0.75", lw=0.5, zorder=0)
    ax.axvline(melting.temperature, color="0.6", lw=0.8)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"$G_\mathrm{liquid} - G_\mathrm{solid}$ (meV/atom)")
    plot.save(fig, "images/free-energy", formats=("png",))
```

![Difference between the free energies of liquid and solid copper against temperature, crossing zero at 1327 K](images/free-energy.png)

*Free energy of the liquid minus that of the solid, for copper with the EAM potential of
Mishin et al. Above 1327 K the liquid has the lower free energy. LAMMPS gives 1328 K. An
error of 1 meV per atom shifts the crossing by 11 K. The calculation took 29 minutes on one
V100.*

The free energies are those of exactly these atoms in their periodic box. They depend a
little on the number of atoms, and so does the temperature at which the phases meet. The
same copper gives 1331 K with 2048 atoms and 1326 K with 16384. The [two-phase
method](melting-point.md) with 16000 atoms agrees with the latter.

## Before you start

!!! warning "A smooth potential"
    The energy must go to zero continuously at the cutoff, as it does in potentials that
    were fitted for metals. A Lennard-Jones potential needs `shift=True`, or
    `pair_modify shift yes` in LAMMPS. Otherwise the energies that are integrated jump at
    the cutoff, while the forces that move the atoms know nothing of the jump. In a crystal
    of argon at 60 K this gave an error of 1.6 meV per atom.

**Classical atoms.** The atoms move classically, so the free energy has no zero-point
energy. Well below the Debye temperature the [quasi-harmonic
approximation](quasi-harmonic.md) is better.

**The order of the temperatures.** Start a solid at the lowest temperature, where the
crystal is stable, and go up. Start a liquid at the highest temperature and go down. A
crystal that is heated too far melts, and a liquid that is cooled too far freezes.
`free_energy` recognizes this from the enthalpy, repeats the scan over a shorter range, and
leaves out the temperatures beyond it with a warning. In scans of 200 ps, crystals of
copper, aluminum and nickel kept their structure up to about 1.2 times their melting point.

**In LAMMPS.** With a [LAMMPS calculator](../simulation/potentials/lammps.md) the dynamics
run in LAMMPS. It needs the package `EXTRA-FIX` for solids and `EXTRA-PAIR` for liquids.

## Parameters

`free_energy(system, potential, temperatures, *, phase="solid", pressure=0.0, timestep=0.001, equilibration=10.0, switching=50.0, scan=100.0, repeats=1, mixing=False, melt_temperature=None, barostat=None, seed=1, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column, in a box that is periodic in every direction. For a solid they are at their places in the crystal, so relax them first. For a liquid they can be anywhere, because the system is melted first. In MDAPY the masses are those of the `mass` column if there is one, and otherwise the standard ones of the elements. LAMMPS takes the standard ones, or those of the potential's file, and a run with other masses in the column is refused |
| `potential` | `Calculator` | | | any calculator of energies, forces and virials, on the processor or the GPU. A liquid in LAMMPS needs a single pair style, not a hybrid |
| `temperatures` | float64 or (T,) float64 | | K | the free energy is computed at the first temperature and followed from there to the others. They must go up or down in order |
| `phase` | str | `"solid"` | | `"solid"` or `"liquid"` |
| `pressure` | float64 or `None` | 0 | GPa | the pressure, which gives the Gibbs energy. `None` keeps the box of `system` and gives the Helmholtz energy |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | float64 | 10 | ps | the duration of each equilibration |
| `switching` | float64 | 50 | ps | the duration of each change from one interaction to another |
| `scan` | float64 | 100 | ps | the duration of the run from the first temperature to the last, and of the run back |
| `repeats` | int32 | 1 | | how many independent calculations are made at the first temperature, two or more for an `error` |
| `mixing` | bool | `False` | | adds the ideal entropy of mixing of a random solid solution, because the atoms of a solid do not exchange places in the dynamics. A liquid has this entropy already, and `True` is refused for it |
| `melt_temperature` | float64 | twice the first temperature | K | the temperature at which the liquid is melted |
| `barostat` | str | `"aniso"`, `"iso"` for a liquid | | how the box may change, as in [`run`](../simulation/running.md#running). A liquid is always equilibrated with `"iso"`, so for a liquid this acts only on the runs over several temperatures |
| `seed` | int32 | 1 | | the seed of the random numbers, positive |
| `progress` | callable | `None` | | is called as `progress(done, total)` with the numbers of steps |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which then raises `Cancelled` |

## Results

`free_energy` returns a `FreeEnergyResult`. All quantities are per atom, and arrays are
read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | the temperatures |
| `pressure` | float64 or `None` | GPa | the pressure, `None` at constant volume |
| `free_energy` | (T,) float64 | eV | the Gibbs energy, or the Helmholtz energy at constant volume |
| `enthalpy` | (T,) float64 | eV | the enthalpy, or the energy at constant volume. Along a scan it is smoothed |
| `entropy` | (T,) float64 | eV/K | the entropy, $(H - G)/T$. It is that of classical atoms, and so becomes negative at low temperatures |
| `volume` | (T,) float64 | Å³ | the volume, smoothed along a scan as well |
| `phase` | str | | `"solid"` or `"liquid"` |
| `error` | float64 or `None` | eV | the standard error at the first temperature from the `repeats`, `None` with a single one |
| `dissipation` | (T,) float64 | eV | half the difference between the work on the way there and on the way back. It is close to zero when the switching and the scan are slow enough and the phase stays the same |
| `system` | `System` | | the atoms in the mean box at the first temperature |

`solid.crossing(liquid)` finds where two phases at the same pressure have the same free
energy. It returns a `PhaseCoexistence`, whose changes are those from the first phase to the
second:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperature` | float64 | K | the temperature |
| `latent_heat` | float64 | eV | the change of the enthalpy |
| `entropy` | float64 | eV/K | the change of the entropy |
| `volume` | float64 | Å³ | the change of the volume |

## Errors

`free_energy` raises `InvalidParameter` when

- an option is invalid, or the temperatures do not go in one direction;
- the box is not periodic in every direction;
- `potential` is not a calculator, or is a hybrid pair style for a liquid in LAMMPS;
- the atoms of a liquid do not move away from their neighbors, so that it is not liquid;
- the phase still changes after three shorter scans;
- the dynamics fail.

It raises `MissingProperty` for a system without an `element` column, and `Cancelled` when
it is cancelled. `crossing` raises `InvalidParameter` when the pressures differ, the
temperatures do not overlap, or the free energies do not cross in the range that both cover.

## Definition

**A solid** at volume $V$ is gradually changed into independent harmonic springs that hold
the atoms at their places, and back ([Frenkel and Ladd
(1984)](../reference/references.md#frenkel1984); [Freitas et al.
(2016)](../reference/references.md#freitas2016)). The spring constants $k_i$ are chosen so
that each element has the mean square displacement that it has in the crystal. The free
energy per atom of the $N$ atoms at temperature $T$ is

$$
F = F_\mathrm{springs} + F_\mathrm{cm} + \frac{1}{2N}
\left[ \int_0^1 (U - U_\mathrm{springs})\, d\lambda
- \int_1^0 (U - U_\mathrm{springs})\, d\lambda \right].
$$

Here $U$ is the potential energy of the crystal and $U_\mathrm{springs}$ that of the
springs. The coupling $\lambda$ goes from 0 to 1 in the first run and back in the second.
The atoms move under the forces of the crystal times $1-\lambda$ and those of the springs
times $\lambda$. The heat that is lost on the way has the same sign in both runs, so it
cancels in their mean when the switching is slow. The other two terms are the free energy of
the springs and a correction, because the center of mass is held fixed:

$$
F_\mathrm{springs} = \frac{3 k_B T}{N} \sum_i \ln\frac{\hbar\omega_i}{k_B T},
\qquad
F_\mathrm{cm} = \frac{k_B T}{N} \ln\left[ \frac{N}{V}
\left( 2\pi \sum_i \frac{m_i^2}{M^2} \frac{k_B T}{k_i} \right)^{3/2} \right],
$$

where $k_B$ is the Boltzmann constant, $\hbar$ the reduced Planck constant, $m_i$ the mass
of atom $i$, $\omega_i = \sqrt{k_i/m_i}$ the angular frequency of its spring, and $M$ the
mass of all atoms.

**A liquid** at volume $V$ is changed in the same way into the Uhlenbeck–Ford model ([Paula
Leite et al. (2016)](../reference/references.md#paulaleite2016)). In this model each pair of
atoms at a distance $r$ has the energy $-p\,k_B T \ln(1 - e^{-r^2/\sigma^2})$, here with the
strength $p = 50$ and the length $\sigma = 1.5$ Å. Their sum is $U_\mathrm{UF}$. The model
in turn is switched off to an ideal gas and on again, in runs four times as long as
`switching`:

$$
F = F_\mathrm{gas} + \frac{1}{N} \int_0^1 \langle U_\mathrm{UF} \rangle_\lambda\, d\lambda
+ \frac{1}{N} \int_0^1 \langle U - U_\mathrm{UF} \rangle_\lambda\, d\lambda,
$$

where $F_\mathrm{gas}$ is the free energy per atom of an ideal gas of the same atoms at the
same volume and temperature, and $\langle \cdot \rangle_\lambda$ is the mean at the coupling
$\lambda$.

**The pressure.** The Gibbs energy at pressure $P$ is $G = F + PV$, where $V$ is the mean
volume per atom at the first temperature and $P$.

**Other temperatures.** The temperature then changes slowly from the first value $T_0$ to
the last and back. The mean enthalpy $H$ per atom of the two runs gives the Gibbs energy at
every temperature in between:

$$
\frac{G(T)}{T} = \frac{G(T_0)}{T_0} - \int_{T_0}^{T} \frac{H(T')}{T'^2}\, dT'.
$$

In MDAPY the switching runs use a [`Switch`](../simulation/switching.md) to
[`Springs`](../simulation/switching.md#springs) or to
[`UhlenbeckFord`](../simulation/potentials/pair-potentials.md#the-uhlenbeckford-model). For
a solid the Langevin thermostat conserves the momentum with `keep_momentum`. In LAMMPS they
are `fix ti/spring`, and `pair_style hybrid/scaled` with `ufm`, and the thermostat of a
solid is `fix langevin` with `zero yes`.

!!! quote "Please cite"
    [Frenkel and Ladd (1984)](../reference/references.md#frenkel1984) and [Freitas et al.
    (2016)](../reference/references.md#freitas2016) for solids, and [Paula Leite et al.
    (2016)](../reference/references.md#paulaleite2016) for liquids.
