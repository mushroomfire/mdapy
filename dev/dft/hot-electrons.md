# Hot electrons

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#hot-electrons)</p>

A femtosecond laser pulse, or a fast ion, heats the electrons of a metal to tens of
thousands of kelvin while its atoms are still cold. `DFT(electron_temperature=T)`
computes a crystal whose electrons have a temperature of their own.

`hot_electrons` runs such calculations at a list of temperatures and collects what the
[two-temperature model](../simulation/two-temperature.md) needs: the heat capacity of
the electrons and their coupling to the atoms, both as tables of the electron
temperature. It also returns the free energy, the entropy, the chemical potential and the
pressure of the electrons:

<!-- skip-test -->
```python
import numpy as np

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import hot_electrons
from mdapy.properties.phonons import primitive_cell
from mdapy.simulation.controls import TwoTemperature
from mdapy.visualization import plot

aluminium = primitive_cell(build_crystal("fcc", 4.04, elements="Al"))
dft = DFT(500.0, kpoints=(12, 12, 12))  # the ground state
temperatures = np.array([1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0])
hot = hot_electrons(
    aluminium, dft, temperatures, coupling_moment=185.9, mesh=24
)  # meV²

hot.heat_capacity / units.BOLTZMANN  # per atom: 0.10 at 1000 K, 3.56 at 50 000 K
hot.electronic_pressure  # GPa: 3.2 at 10 000 K, 63 at 50 000 K
hot.coupling  # W/(m³ K): 2.9e17 at 1000 K, 3.2e17 at 20 000 K
hot.consistency  # at most 1e-4: the fields are converged and their bands enough

# the tables of the two-temperature model
electrons = TwoTemperature(
    (1, 1, 40), hot.table("heat_capacity"), 237.0, hot.table("coupling")
)

fixed = hot.fixed_dos  # the same at the density of states of the ground state
with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    kilo = temperatures / 1e3
    left.plot(kilo, hot.heat_capacity / units.BOLTZMANN, "o-", label="self-consistent")
    left.plot(kilo, fixed.heat_capacity / units.BOLTZMANN, "s--",
              label="fixed density of states")  # fmt: skip
    left.set_xlabel("electron temperature ($10^3$ K)")
    left.set_ylabel("heat capacity ($k_B$ per atom)")
    left.legend()
    right.plot(kilo, hot.coupling / 1e17, "o-")
    right.plot(kilo, fixed.coupling / 1e17, "s--")
    right.set_ylim(0.0, 4.0)
    right.set_xlabel("electron temperature ($10^3$ K)")
    right.set_ylabel("coupling ($10^{17}$ W m$^{-3}$ K$^{-1}$)")
    plot.save(fig, "images/hot-electrons-aluminium", formats=("png",))
```

![The heat capacity and the coupling of the electrons of aluminum](images/hot-electrons-aluminium.png)

*Heat capacity of the electrons of aluminum (left) and their coupling to the atoms (right)
against the electron temperature, with PBE. Solid lines come from a self-consistent
calculation at each temperature, dashed lines from the density of states of the ground
state.*

## The calculator with hot electrons

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `electron_temperature` | float64 | `None` | K | the temperature of the electrons, positive, at most 348 136 K (30 eV); with `None`, `smearing` and `sigma` set the occupations |

With an `electron_temperature`, the bands are occupied by the Fermi–Dirac distribution at
that temperature. This is `smearing="fermi-dirac"` with a `sigma` of k<sub>B</sub>T, so
leave `smearing` and `sigma` out. Whatever works with a smearing also works with an
`electron_temperature`, except [`hot_electrons`](#heat-capacity-pressure-and-coupling),
which starts from the ground state, and [electronic stopping](electronic-stopping.md).

The energy that `compute` returns is then the free energy of the electrons, E − TS
([Mermin 1965](../reference/references.md#mermin1965)), and the forces and the virial are
its derivatives ([Weinert and Davenport 1992](../reference/references.md#weinert1992)).
In [molecular dynamics](../simulation/index.md) with these forces, the conserved quantity
is therefore the free energy plus the kinetic energy of the atoms, and not the internal
energy plus the kinetic energy
([Wentzcovitch et al. 1992](../reference/references.md#wentzcovitch1992)), because
electrons held at a temperature exchange heat with their surroundings. The result also
contains −TS as `entropy_term`, and `thermo` contains the
[internal energy](warm-dense-matter.md#free-energy-and-internal-energy).

### The number of bands

Hot electrons fill bands far above the Fermi level. Unless you give `bands`, the
calculator chooses their number so that the highest band is occupied to at most 1e-5 of a
full band. It first estimates the number from the states of free electrons in the cell. If
the calculation then shows more than 1e-5 in the highest band, the calculator adds bands
and goes on from the density it has reached, or from the start if it had not converged. It
does so up to five times and writes a line to the log each time. The next calculation of
the same number of atoms and electrons starts with the number of bands found.

From 10 eV (116 045 K) to 20 eV the limit rises gradually from 1e-5 to 1e-4, where it
stays. With PAW datasets it remains 1e-5 at every temperature.

Aluminum takes 7 bands per atom at 1 eV, 12 at 2 eV and 26 at 5 eV, and the cost of a
calculation grows with them. `last` contains:

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `bands` | int32 | | the number of bands per k-point and spin |
| `entropy` | float64 | eV | −TS of the electrons, the free energy minus the energy; present with any smearing |
| `xc_entropy` | float64 | eV | the part of `entropy` that comes from exchange and correlation, with a [functional that depends on the temperature](functionals.md#free-energies-for-hot-electrons); otherwise zero |
| `top_occupation` | float64 | | the largest occupation of the highest band; unless `bands` was given, it is below the limit above |
| `free_gas` | dict | | the contribution of the [electrons above the bands](#electrons-above-the-bands), already included in the results: `free_energy`, `energy` and `entropy` (−TS) in eV, `pressure` in GPa, and `electrons`, the number of electrons of the gas; `None` where the contribution is left out |

### Limits of the pseudopotentials and functionals

Pseudopotentials keep the core electrons frozen, but very hot electrons begin to excite
them. The calculator therefore warns above 5 eV (58 023 K). Check then that the levels
left in the core lie [deep enough](warm-dense-matter.md#pseudopotentials). Above 30 eV the
calculator raises an error.

LDA, PBE and most other functionals describe cold electrons, whatever the
`electron_temperature`. The exceptions are `functional="kdt16"` (GGA) and `"lda_gdsmfb"`
(LDA), which are [free energies of exchange and
correlation](functionals.md#free-energies-for-hot-electrons) at the temperature of the
electrons.

### Electrons above the bands

Bands that end at a small occupation leave out the few electrons above the highest one.
From 3 eV (34 814 K) on, the calculator adds the share of these electrons in the energy,
the entropy and the pressure, taken from a free electron gas in the same volume. The share
is the difference between the gas in all its states and the gas in only its lowest states,
as many as there are bands.

The gas does not include the electrons bound to the atoms. The number of its electrons is
chosen so that the gas, restricted to its lowest states, has the same chemical potential
as the crystal, measured from the bottom of the free states. The density and the forces
remain those of the bands.

The table shows the error that remains with this correction and, in the last column, the
error without it. The reference has bands up to an occupation of 1e-7. Each value is the
largest found for carbon at 3.515 and 8.5 g/cm³, aluminum at 2.7 and 5.4 g/cm³ and copper
at 8.96 g/cm³, in cells of four or eight atoms displaced from their sites, at Γ, with
norm-conserving pseudopotentials:

| k<sub>B</sub>T (eV) | Energy (meV per atom) | Pressure | Without the free gas (meV per atom, pressure) |
|---|---|---|---|
| 3 | 0.2 | 0.002 % | 0.5, 0.006 % |
| 5 | 1.3 | 0.010 % | 1.8, 0.012 % |
| 10 | 2.4 | 0.004 % | 8.6, 0.026 % |
| 20 | 15 | 0.016 % | 158, 0.21 % |
| 25 | 30 | 0.024 % | 203, 0.22 % |
| 30 | 27 | 0.019 % | 308, 0.20 % |

An ultrasoft pseudopotential of aluminum leaves errors of the same size. PAW datasets are
different, because the high bands of a PAW calculation of carbon are not those of free
electrons: with the limit of 1e-4, up to 59 meV per atom and 0.07 % of the pressure would
be left at 20 eV. This is why PAW datasets keep the limit of 1e-5 and take more bands,
which leaves at most 3 meV per atom and 0.005 %.

The forces are the derivatives of the free energy of the bands alone, without the free
gas. This matters little: differences of the whole free energy at 20 eV agree with the
forces within 0.002 eV/Å of up to 64 eV/Å, and with the pressure within 0.014 %. In 25 fs
of dynamics of 32 carbon atoms at 8.5 g/cm³, the free gas varied by 0.06 meV per atom,
while the time step of 0.1 fs changed the conserved energy by 2.5 meV per atom.

With `functional="hse"` or `"r2scan"`, `hubbard`, a `charge`, an `excitation`,
`constrain_moments`, a `dipole_correction`, spin spirals, spin-orbit coupling or
noncollinear moments, the correction has not been tested yet. The calculator then warns,
leaves the correction out and keeps the limit of 1e-5 at every temperature.

## Heat capacity, pressure and coupling

```text
hot_electrons(system, dft, temperatures, *, method="self-consistent",
              coupling_moment=None, mesh=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal; its atoms do not move |
| `dft` | `DFT` | | | the calculator of the ground state, without an `electron_temperature` |
| `temperatures` | (T,) float64 | | K | the temperatures of the electrons, positive; with `"self-consistent"` from 1000 K to 113 769 K |
| `method` | str | `"self-consistent"` | | `"self-consistent"`: a self-consistent calculation at each temperature; `"fixed-dos"`: the density of states of the ground state at every temperature |
| `coupling_moment` | float64 | `None` | meV² | λ⟨ω²⟩ of the electron-phonon spectral function, times ħ²; needed for the [coupling](#the-coupling), which is not computed without it |
| `mesh` | int32 or (3,) int32 | `None` | | the wave vectors of the densities of states along each reciprocal lattice vector, as in [`thermal`](bands.md#electrons-at-a-temperature) |

There are two methods:

- `"self-consistent"` runs a self-consistent calculation at each temperature, so the
  bands, the density and the potential change with the temperature. The moment of nickel,
  for example, falls with the temperature and is gone by 12 000 K. Two more calculations,
  2 % above and 2 % below each temperature, give the heat capacity from the difference of
  their energies.
- `"fixed-dos"` uses the density of states of the ground state at every temperature, as
  [`thermal`](bands.md#electrons-at-a-temperature) does and as [Lin et al.
  (2008b)](../reference/references.md#lin2008b) did for their tables. One self-consistent
  calculation is enough for any number of temperatures. It is also the only method below
  1000 K, where the occupations fall from one to zero within so few energies that the
  k-points of a self-consistent calculation no longer resolve them.

The self-consistent result also contains the other one as `fixed_dos`, at almost no extra
cost. Where the two agree, the bands of the ground state would have been enough.

The result is a `HotElectrons`. Energies, entropies and heat capacities are per atom:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `method` | str | | `"self-consistent"` or `"fixed-dos"` |
| `temperatures` | (T,) float64 | K | as given |
| `free_energy`, `energy` | (T,) float64 | eV | relative to the energy of the ground state |
| `entropy` | (T,) float64 | eV/K | |
| `heat_capacity` | (T,) float64 | eV/K | at constant volume |
| `chemical_potential` | (T,) float64 | eV | relative to the Fermi level of the ground state |
| `volume` | float64 | Å³ | per atom |
| `pressure` | (T,) float64 | GPa | of the cell with its electrons at each temperature; `None` with `"fixed-dos"` |
| `electronic_pressure` | (T,) float64 | GPa | `pressure` minus the pressure of the ground state; `None` with `"fixed-dos"` |
| `coupling` | (T,) float64 | W/(m³ K) | the electron-phonon coupling; `None` without `coupling_moment` |
| `consistency` | (T,) float64 | | the relative difference between the heat capacity from the energies and the one from the entropies; `None` with `"fixed-dos"` |
| `magnetization` | (T,) float64 | Bohr magneton | of the cell; `None` without spin and with `"fixed-dos"` |
| `bands` | (T,) int32 | | the number of bands at each temperature; `None` with `"fixed-dos"` |
| `fixed_dos` | `HotElectrons` | | with `"self-consistent"`, the same quantities from the density of states of the ground state; otherwise `None` |

`table(name)` returns the pair of temperatures and values that
[`TwoTemperature`](../simulation/two-temperature.md) takes. The name is `"heat_capacity"`,
per volume in J/(m³ K), or `"coupling"`, in W/(m³ K). A table needs at least two
temperatures.

**Convergence.** `consistency` checks each temperature by itself. The heat capacity can be
computed in two ways: as the derivative of the energy with respect to the temperature, and
as the temperature times the derivative of the entropy. The two agree only if the
calculation is converged and has enough bands, because an error of the density changes the
entropy in first order but the free energy only in second. Values below 1e-3 are normal
for converged calculations. If a value is larger, reduce the `tolerance` of the
calculator.

**Chemical potential.** `chemical_potential` is measured from the Fermi level of the
ground state, and so contains the error of that level from the k-points and the smearing.
For aluminum the level differs by 0.17 eV between meshes of 8 and 12. The energies, the
heat capacity and the pressure do not depend on it.

**Pressure.** The pressure of the hot electrons reaches tens of gigapascals at a few
electronvolts. It is what drives a film apart after a short pulse, before its atoms have
heated. `electronic_pressure` is this pressure at the given volume and positions. Below a
few thousand kelvin it is smaller than the error from the k-points and the smearing of the
ground state, 0.06 GPa in the example. For the forces on the atoms, use
`DFT(electron_temperature=T)` itself.

## The coupling

The coupling G is the power per volume that the electrons transfer to the atoms for each
kelvin of difference between their temperatures. `hot_electrons` computes it as
[Lin et al. (2008b)](../reference/references.md#lin2008b) did, from the density of
states g, the occupations f at the temperature and chemical potential of the
electrons, and the Fermi level ε<sub>F</sub>:

$$
G(T_e) = \frac{\pi \hbar k_B \, \lambda\langle\omega^2\rangle}{g(\varepsilon_F)}
\int g^2(\varepsilon) \left(-\frac{\partial f}{\partial \varepsilon}\right) d\varepsilon ,
$$

per volume of the cell. At low temperatures G is the constant of [Allen
(1987)](../reference/references.md#allen1987), π ħ k<sub>B</sub> λ⟨ω²⟩ g(ε<sub>F</sub>).
It changes with the temperature when the electrons reach parts of the bands with more or
fewer states ([Wang et al. 1994](../reference/references.md#wang1994)): little in
aluminum, upward by several times in copper and gold once their d bands are reached, and
downward in nickel and platinum. With `"self-consistent"`, g is the density of states
computed at each temperature, and ε<sub>F</sub> is the level up to which its electrons
would fill it at zero temperature.

`coupling_moment` is λ⟨ω²⟩, the second moment of the electron-phonon spectral function,
expressed as an energy squared. It multiplies G as a whole. There are three ways to obtain
it:

- [`electron_phonon`](electron-phonon.md) computes it from first principles for the metals
  it supports;
- a measurement of how fast the electrons relax;
- λ of the superconductor together with a mean square frequency of the phonons.

The tables that Lin et al. distribute for aluminum correspond to 185.9 meV², with 16.6 Å³
per atom.

The expression uses one matrix element for all states, whatever their band. This is its
known weakness in metals whose s and d electrons couple differently: in copper at 10 000 K
it is 2.8 times too high. The `coupling` of [`electron_phonon`](electron-phonon.md) uses
the matrix elements at each energy instead.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `electron_temperature` is not positive or above 30 eV; or `smearing` or `sigma` is given with it |
| `InvalidParameter` | a functional that depends on the temperature is used without `electron_temperature`, or with PAW datasets, a dielectric response, phonons by perturbation theory or electron-phonon coupling |
| `InvalidParameter` | the temperature needs more bands than `encut` has plane waves; raise `encut` |
| `CalculationFailed` | the highest band is still occupied above the limit after bands were added five times |
| `InvalidParameter` | `hot_electrons`: `dft` is not `DFT`, or has an `electron_temperature` or a `total_magnetization`, which gives each spin its own Fermi level; an unknown `method`; temperatures that are not positive, or with `"self-consistent"` below 1000 K or above 113 769 K; a `coupling_moment` that is not positive; a `coupling_moment` with `smearing="fixed"` or a density of states that is zero at the Fermi level |
| `InvalidParameter` | `table`: an unknown name, a coupling that was not computed, fewer than two different temperatures, values that are not positive |

`DFT` warns in four cases:

- the temperature is above 5 eV;
- the `bands` you gave leave more in the highest band than the calculator itself would;
- the [electrons above the bands](#electrons-above-the-bands) are left out;
- the bands reach above half of `encut`; raise `encut`.

`hot_electrons` warns when a self-consistent calculation has only one k-point and
k<sub>B</sub>T is below 0.2 eV (2321 K), because so few levels are no density of states.
