# Hot electrons

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md#hot-electrons)</p>

A femtosecond laser pulse, or a fast ion, heats the electrons of a metal to tens of
thousands of kelvin while its atoms are still cold. `DFT(electron_temperature=T)`
computes the crystal with its electrons at a temperature of their own, and
`hot_electrons` makes of such fields what the
[two-temperature model](../simulation/two-temperature.md) needs: the heat capacity of
the electrons and their coupling to the atoms as tables of the electron temperature,
with their free energy, entropy, chemical potential and pressure:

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

![The heat capacity and the coupling of the electrons of aluminium](images/hot-electrons-aluminium.png)

*The heat capacity of the electrons of aluminium and their coupling to the atoms with
the temperature of the electrons, PBE: from a self-consistent field at each temperature
and from the density of states of the ground state.*

## The calculator with hot electrons

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `electron_temperature` | float64 | `None` | K | the temperature of the electrons, positive, up to 348 136 K (30 eV); `None` for the smearing of `smearing` and `sigma` |

With an `electron_temperature` the occupations are those of Fermi and Dirac at that
temperature, `smearing="fermi-dirac"` with `sigma` of k<sub>B</sub>T, and `smearing` and
`sigma` are left out. The energy that `compute` gives is the free energy of the
electrons at that temperature, E − TS ([Mermin 1965](../reference/references.md#mermin1965)),
and the forces and the virial are its derivatives
([Weinert and Davenport 1992](../reference/references.md#weinert1992)): atoms that move
by them, in [molecular dynamics](../simulation/index.md) or a relaxation,
keep the free energy with their kinetic energy, not the energy
([Wentzcovitch et al. 1992](../reference/references.md#wentzcovitch1992)), as electrons
held at a temperature exchange heat with what holds them. The result also gives −TS as
`entropy_term`, and `thermo` the
[internal energy](warm-dense-matter.md#free-energy-and-internal-energy). Everything the calculator
computes at a `sigma` it computes at an `electron_temperature`.

Hot electrons fill bands far above the Fermi level. Without `bands`, the calculator
takes as many as leave at most 1e-5 of a full band in the highest, from the number of
states of free electrons in the cell up to the energy where the occupations have fallen
that far; where the field then shows more in the highest band, it adds bands and starts
again, up to six times, and writes a line to the log each time. From 10 eV (116 045 K)
to 20 eV the 1e-5 rises gradually to 1e-4, and stays there; with PAW datasets it stays 1e-5. Computations of the
same atoms take the bands of the last at once. `last` holds:

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `bands` | int32 | | the bands per k-point and spin of the computation |
| `entropy` | float64 | eV | −TS of the electrons, with any smearing: the free energy less the energy |
| `xc_entropy` | float64 | eV | the part of `entropy` from exchange and correlation, with a [functional of the temperature](functionals.md#free-energies-for-hot-electrons); else zero |
| `top_occupation` | float64 | | the largest occupation of the highest band, at most 1e-5, from 20 eV on 1e-4 without PAW, unless `bands` was given |
| `free_gas` | dict | | what the [electrons above the bands](#electrons-above-the-bands) add, already part of the results: `free_energy`, `energy` and `entropy` (−TS) in eV, `pressure` in GPa, and `electrons`, those of the gas; `None` where they are left out |

Aluminium takes 7 bands per atom at 1 eV, 12 at 2 eV and 26 at 5 eV, and the cost of a
field grows with them. Above 5 eV (58 023 K) the calculator warns: the pseudopotentials
keep the core electrons frozen, which such temperatures begin to excite: check that the
levels left in the core lie [deep enough](warm-dense-matter.md#pseudopotentials). Above
30 eV it raises.

LDA, PBE and the other functionals are those of cold electrons, at any
`electron_temperature`. `functional="kdt16"` (GGA) and `"lda_gdsmfb"` (LDA) are
[free energies of exchange and correlation](functionals.md#free-energies-for-hot-electrons) at
the temperature of the electrons.

### Electrons above the bands

From 34 814 K (3 eV) on, the electrons that would sit above the highest band are added
to the energy, the entropy and the pressure as those of a free electron gas in the same
volume: the gas in all its states less the gas in only its lowest, as many as there are
bands. The number of electrons of the gas is the one at which the gas, with its states cut
off in this way, has the chemical potential of the field, measured from the bottom of the free
states; the electrons bound to the atoms are thus left out; the density and the forces stay those
of the bands.

What is left of the bands that are not there, against bands to an occupation of 1e-7: the largest over
carbon at 3.515 and 8.5 g/cm³, aluminium at 2.7 and 5.4 and copper at 8.96, cells of four or
eight atoms off their sites at Γ:

| k<sub>B</sub>T (eV) | Energy (meV per atom) | Pressure | Without the free gas |
|---|---|---|---|
| 3 | 0.2 | 0.002 % | 0.5, 0.006 % |
| 5 | 1.3 | 0.010 % | 1.8, 0.012 % |
| 10 | 2.4 | 0.004 % | 8.6, 0.026 % |
| 20 | 15 | 0.016 % | 158, 0.21 % |
| 25 | 30 | 0.024 % | 203, 0.22 % |
| 30 | 27 | 0.019 % | 308, 0.20 % |

These are norm-conserving pseudopotentials; of ultrasoft aluminium as much is left. Of a PAW carbon up to 59 meV
per atom and 0.07 % would be left at 20 eV: its high bands are not those of free electrons. PAW datasets therefore take more
bands, which leaves at most 3 meV per atom and 0.005 %.

The forces are the derivatives of the free energy of the bands alone. Differences of the whole free energy
at 20 eV give them within 0.002 eV/Å of up to 64, and the pressure within 0.014 %; in 25 fs of
dynamics of 32 carbon atoms at 8.5 g/cm³ the free gas varied by 0.06 meV per atom, while the time step of 0.1 fs moved the conserved energy
by 2.5.

With `functional="hse"` or `"r2scan"`, `hubbard`, a `charge`, an `excitation`,
`constrain_moments`, a `dipole_correction`, spin spirals, spin-orbit coupling or
noncollinear moments the correction is not tested yet. The calculator then warns, leaves
it out and takes bands to 1e-5 at every temperature.

## Heat capacity, pressure and coupling

```text
hot_electrons(system, dft, temperatures, *, method="self-consistent",
              coupling_moment=None, mesh=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal, its atoms where they stay |
| `dft` | `DFT` | | | the calculator of the ground state, without an `electron_temperature` |
| `temperatures` | (T,) float64 | | K | the temperatures of the electrons, positive; with `"self-consistent"` from 1000 K to 113 769 K |
| `method` | str | `"self-consistent"` | | `"self-consistent"`: a field at each temperature; `"fixed-dos"`: the density of states of the ground state at every temperature |
| `coupling_moment` | float64 | `None` | meV² | λ⟨ω²⟩ of the electron-phonon spectral function, times ħ²: with it the coupling is computed |
| `mesh` | int32 or (3,) int32 | `None` | | the wave vectors along each reciprocal lattice vector of the densities of states, as of [`thermal`](bands.md#electrons-at-a-temperature) |

`"self-consistent"` computes, at each temperature, the field of the crystal with its
electrons that hot, and two more at temperatures 2 % above and below it, whose
difference of energies is the heat capacity. The bands, the density and the potential
change with the temperature: the moment of nickel, for one, falls and is gone by
12 000 K. `"fixed-dos"` takes the density
of states of the ground state at every temperature, as
[`thermal`](bands.md#electrons-at-a-temperature) does and as the tables of
[Lin et al. (2008b)](../reference/references.md#lin2008b) were made: one field, any
number of temperatures, and the only way below 1000 K, where the occupations fall
within a width that a mesh of the field no longer resolves. The self-consistent result
carries the other as `fixed_dos`, at no cost worth naming, and where the two agree the
ground state's bands were enough.

The result, `HotElectrons`, holds per atom at each temperature:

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
| `electronic_pressure` | (T,) float64 | GPa | `pressure` less that of the ground state; `None` with `"fixed-dos"` |
| `coupling` | (T,) float64 | W/(m³ K) | the electron-phonon coupling; `None` without `coupling_moment` |
| `consistency` | (T,) float64 | | the relative difference of the heat capacity from the energies and that from the entropies; `None` with `"fixed-dos"` |
| `magnetization` | (T,) float64 | Bohr magneton | of the cell, with spin; else `None` |
| `bands` | (T,) int32 | | the bands of the fields; `None` with `"fixed-dos"` |
| `fixed_dos` | `HotElectrons` | | with `"self-consistent"`, the same at the density of states of the ground state |

`table(name)` gives `"heat_capacity"`, per volume in J/(m³ K), or `"coupling"`, in
W/(m³ K), as the pair of the temperatures and the values that
[`TwoTemperature`](../simulation/two-temperature.md) takes; it needs two temperatures
or more.

`consistency` checks each temperature by itself. The heat capacity is the derivative of
the energy by the temperature and the temperature times that of the entropy, and the
two are equal only for a field that is converged with enough bands: the entropy, unlike
the free energy, feels the errors of the field in first order. Values below 1e-3 are
those of converged fields; a larger one asks for a smaller `tolerance` of the
calculator.

`chemical_potential` is counted from the Fermi level of the field of the ground state,
which carries the error of its k-points and its smearing, for aluminium 0.17 eV
between meshes of 8 and 12; the energies, the heat capacity and the pressure do not
depend on it.

The pressure of the hot electrons, tens of gigapascals at a few electronvolts, is what
drives a film irradiated by a short pulse apart before its atoms have heated.
`electronic_pressure` is that at the volume and the positions given, and below a few
thousand kelvin it is smaller than what the k-points and the smearing of the ground
state leave of the difference, 0.06 GPa in the example; the forces on the
atoms at an electron temperature come from the calculator itself.

## The coupling

The coupling G is the power per volume that the electrons give to the atoms for each
kelvin between their temperatures. `hot_electrons` computes it as
[Lin et al. (2008b)](../reference/references.md#lin2008b) did, from the density of
states g, the occupations f at the temperature and chemical potential of the
electrons, and the Fermi level ε<sub>F</sub>:

$$
G(T_e) = \frac{\pi \hbar k_B \, \lambda\langle\omega^2\rangle}{g(\varepsilon_F)}
\int g^2(\varepsilon) \left(-\frac{\partial f}{\partial \varepsilon}\right) d\varepsilon ,
$$

per volume of the cell. At low temperatures it is the constant of
[Allen (1987)](../reference/references.md#allen1987), π ħ k<sub>B</sub> λ⟨ω²⟩
g(ε<sub>F</sub>), and it changes with the temperature as the electrons reach parts of
the bands with more or fewer states
([Wang et al. 1994](../reference/references.md#wang1994)): little in aluminium, upward
by several times in copper and gold once their d bands are reached, downward in nickel
and platinum. With `"self-consistent"` the density of states is that of the field at
each temperature, and ε<sub>F</sub> the level that would hold its electrons at zero
temperature.

`coupling_moment` is λ⟨ω²⟩, the second moment of the electron-phonon spectral function,
as an energy squared. [`electron_phonon`](electron-phonon.md) computes it from first
principles for the metals it takes; else it comes from a measurement of the relaxation
of the electrons, or from λ of the superconductor with a mean square frequency of the
phonons. It scales G as a whole; the tables that Lin et al. distribute for aluminium correspond to
185.9 meV², with 16.6 Å³ per atom. The expression takes one matrix element for all
states, of whatever band, which is its known weakness where s and d electrons couple
differently: at 10 000 K it is 2.8 times too high in copper. The `coupling` of
[`electron_phonon`](electron-phonon.md) has the matrix elements of each energy.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `electron_temperature` is not positive or above 30 eV; `smearing` or `sigma` given with it |
| `InvalidParameter` | a functional of the temperature without `electron_temperature`, or with PAW datasets, a dielectric response, phonons of perturbation theory or electron-phonon coupling |
| `InvalidParameter` | the bands that the temperature needs are more than the plane waves of `encut` |
| `CalculationFailed` | bands added six times still leave more than this in the highest |
| `InvalidParameter` | `hot_electrons`: `dft` is not `DFT`, or has an `electron_temperature` or a `total_magnetization`, which gives each spin a Fermi level of its own; an unknown `method`; temperatures that are not positive, or below 1000 K with `"self-consistent"`; a `coupling_moment` that is not positive; a `coupling_moment` with `smearing="fixed"` or a density of states that is zero at the Fermi level |
| `InvalidParameter` | `table`: an unknown name, a coupling that was not computed, fewer than two temperatures, values that are not positive |

`DFT` warns above 5 eV, where `bands` given leave more in the highest band than it does itself,
where the electrons above the bands are left out,
and where the bands reach above half of `encut`; `hot_electrons` warns for a field of
one k-point below k<sub>B</sub>T of 0.2 eV, whose levels are too few to be a density of
states.
