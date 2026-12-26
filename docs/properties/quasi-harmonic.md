# Quasi-harmonic approximation

How much does a crystal expand on heating, and how do its bulk modulus and heat capacity
change? `quasi_harmonic` answers this without molecular dynamics. It computes the
[phonons](phonons.md) at several volumes and adds the free energy of the vibrations to the
static energy. At each temperature, the volume with the lowest free energy is the
equilibrium volume.

Here `potential` is the EAM potential of copper by Mishin et al. Any other
[calculator](../simulation/potentials/calculators.md) of energies and forces works too:

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.properties.phonons import primitive_cell
from mdapy.properties.thermodynamics import quasi_harmonic
from mdapy.simulation import minimize

crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"),
    potential,
    cell="full",
    max_stress=1e-4,
).system
result = quasi_harmonic(primitive_cell(crystal), potential, np.arange(0, 1001, 50))
result.volume  # Å³ per atom at each temperature
result.thermal_expansion / 3  # linear thermal expansion coefficient, 1/K
result.bulk_modulus  # GPa
result.heat_capacity  # C_P, eV/K per atom
```

This plots the lattice parameter of copper, whose cubic cell has four atoms, and the linear
thermal expansion coefficient:

<!-- skip-test -->
```python
from mdapy.visualization import plot

t = result.temperatures
with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    left.plot(t, (4 * result.volume) ** (1 / 3), marker="o")
    left.set_xlabel("Temperature (K)")
    left.set_ylabel("Lattice parameter (Å)")
    right.plot(t, result.thermal_expansion / 3 * 1e6, marker="o")
    right.set_xlabel("Temperature (K)")
    right.set_ylabel(r"Linear thermal expansion ($10^{-6}$/K)")
    plot.save(fig, "images/quasi-harmonic", formats=("png",))
```

![Thermal expansion of copper](images/quasi-harmonic.png)

*Left: lattice parameter of copper. At 0 K it is already a little larger than the static
3.615 Å, because of the zero-point vibrations. Right: linear thermal expansion coefficient.
It rises from zero, and above the Debye temperature it keeps growing slowly.*

**When to use it.** The approximation includes the change of the frequencies with the
volume, but no other anharmonic effect. It is accurate at temperatures far below the
melting point, and at low temperatures it is better than classical molecular dynamics,
because the vibrations follow quantum statistics. Near the melting point, use
molecular dynamics.

## Parameters

`quasi_harmonic(system, calculator, temperatures, *, volumes=None, pressures=None, pressure=0.0, supercell=None, mesh=20, displacement=0.01, max_force=1e-6, max_stress=1e-4, max_steps=5000, symmetry=None, electrons=False)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the cell of the crystal, periodic in every direction, or the cell of a [sheet](sheets.md#quasi-harmonic-approximation), with an `element` or a `mass` column. Relax it first, and take the primitive cell to save time |
| `calculator` | `Calculator` | | | computes energies and forces |
| `temperatures` | (T,) float64 | | K | the temperatures, not negative |
| `volumes` | (V,) float64 | 9 from 0.97 to 1.09 | | the volumes at which to compute the phonons, as ratios to the volume of `system`, five or more |
| `pressures` | (V,) float64 | | GPa | alternatively to `volumes`: relax the box and the positions under each of these pressures, five or more, and compute the phonons at the volumes that result |
| `pressure` | float64 | 0 | GPa | the pressure $P$ at which you want the properties |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | the supercell for the phonons, as in [`phonons`](phonons.md#parameters). It is the same at every volume |
| `mesh` | int32 or (3,) int32 | 20 | | the number of wave vectors along each reciprocal lattice vector for the free energy of the vibrations |
| `displacement` | float64 | 0.01 | Å | how far the atoms are displaced for the force constants |
| `max_force` | float64 | 1e-6 | eV/Å | the relaxation at each volume stops when no force is larger |
| `max_stress` | float64 | 1e-4 | GPa | and when the stress is this close to the target |
| `max_steps` | int32 | 5000 | | the largest number of steps of each relaxation |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry of the crystal in the phonons, as in [`phonons`](phonons.md#parameters). `None` means `True` |
| `electrons` | bool | `False` | | whether to include the electrons that are excited across the Fermi level, see [below](#electrons). Needs the calculator [`DFT`](../dft/dft.md) |

**Volumes.** At each volume, the shape of the box and the positions relax. A crystal such as
hcp therefore takes its best c/a at each volume. The equilibrium volumes at all temperatures
must lie within the range. The default range is wide enough up to the melting point for most
metals.

**Accuracy.** The bulk modulus comes from the curvature of a fit through the volumes. With
the default nine volumes its error is about 1 %.

**With DFT.** If the volumes change the lengths of the cell by at most 5 %, as the default
does, all cells use the mesh of k-points of `system`, so that the energies are comparable.
Beyond that, and with `pressures`, each cell gets the mesh that follows from `kspacing`.

## Results

`quasi_harmonic` returns a `QuasiHarmonicResult`. All values are per atom, and the arrays
are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | the temperatures |
| `pressure` | float64 | GPa | the pressure |
| `volume` | (T,) float64 | Å³ | the equilibrium volume $V(T)$ |
| `gibbs_energy` | (T,) float64 | eV | the Gibbs energy $G(T, P)$ |
| `entropy` | (T,) float64 | eV/K | the entropy $S$ |
| `bulk_modulus` | (T,) float64 | GPa | the isothermal bulk modulus $B_T$ |
| `thermal_expansion` | (T,) float64 | 1/K | the volumetric thermal expansion coefficient $\alpha$. In a cubic crystal, a third of it is the linear one |
| `heat_capacity` | (T,) float64 | eV/K | the heat capacity at constant pressure $C_P$ |
| `volumes` | (V,) float64 | Å³ | the volumes at which the phonons were computed |
| `energies` | (V,) float64 | eV | the static energy at each volume |
| `free_energies` | (V, T) float64 | eV | the free energy of the vibrations at each volume and temperature |
| `cells` | tuple of `System` | | the relaxed cell at each volume, which you can use for [elastic constants at finite temperature](thermal-elastic.md) |
| `electronic_free_energies` | (V, T) float64 or `None` | eV | with `electrons`, the free energy of the excited electrons at each volume and temperature |

### Electrons

In a metal, heat also excites electrons across the Fermi level. This adds to the entropy and
the heat capacity, and to the expansion, because the free energy of the electrons depends on
the volume. The effect is largest in transition metals, whose d bands have many states at
the Fermi level. With `electrons=True`, `quasi_harmonic` computes the [thermal properties of
the electrons](../dft/bands.md#electrons-at-a-temperature) from the density of states of
each relaxed cell:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
result = quasi_harmonic(primitive_cell(crystal), dft, np.arange(0, 1501, 100),
                        supercell=3, electrons=True)  # fmt: skip
result.electronic_free_energies  # eV per atom at each volume and temperature
```

Use the smearing of Marzari and Vanderbilt or of Methfessel and Paxton. The static energies
are the free energies of the DFT calculation with its smearing. With these two they are
close to the energy at 0 K. With the smearing of Fermi and Dirac or of Gauss they already
contain a part of the electronic free energy, which would then count twice.

## Errors

`quasi_harmonic` raises `InvalidParameter` when

- the box is neither periodic in every direction nor that of a sheet;
- a temperature is negative;
- you give both `volumes` and `pressures`, or fewer than five of them;
- `electrons` is used with a calculator other than `DFT`;
- a relaxation does not converge within `max_steps`;
- the crystal has imaginary frequencies at one of the volumes;
- the equilibrium volume at a temperature is outside the volumes;
- a pair of atoms crosses the cutoff of the potential between the volumes, and this distorts
  the result, as described below.

It also raises the errors of [`phonons`](phonons.md#errors).

### Crossing the cutoff

When the crystal expands, a pair of atoms can move out of the cutoff of the potential. If
the potential does not go to zero smoothly there, the free energy jumps, and the fit through
the volumes is distorted. `quasi_harmonic` checks this before it computes the phonons of the
volumes. If the jump is too large, it raises `InvalidParameter`. The message tells how far
apart the pair is on either side and how large the jump is.

You can then do one of two things:

- choose `volumes` or `pressures` that all lie on one side of the crossing;
- use a potential that is smooth at its cutoff.

**How it is measured.** MDAPY takes the cell in which the pair is closest to the cutoff, and
scales it so that the pair lies just inside and just outside. It extrapolates the static
energy and the free energy of the vibrations at the highest temperature to the cutoff from
both sides. The difference is the jump. It is compared with the second difference of the
static energy over an eighth of the range of the volumes, which is the spacing of the
default nine. More volumes in the same range do not help, because the jump distorts the fit
in the same way.

The limit is 2 %. Below it, the results change by less than 1 % when the volumes are shifted
relative to the crossing. Above it, they can change much more, with the potentials in this
table by up to 35 % for the thermal expansion. The jumps are for the default volumes:

| Potential | Its functions at the cutoff | Jump, relative to the second difference |
|---|---|---|
| EAM of Mishin et al. (`Cu_mishin1.eam.alloy`) | go to zero with their first and second derivatives | 0.2 % |
| `EAM.zhou` | about 1e-6 of their largest value | 1 % |
| NEP | go to zero with their first derivatives | 4 to 17 % |
| MIRAP, the model of [CrCoNi](../examples/crconi.md#from-0-to-1000-k) | go to zero with their first derivatives | 3 % |
| EAM of Foiles et al. (`Cu_u3.eam`), Mendelev et al. (`Al_mm.eam.fs`) | are cut off | 8 to 33 % |

**Copper with `EAM.zhou`.** The Zhou potentials of fcc metals are cut off at the fifth shell
of neighbors, so every range around the equilibrium volume crosses it. The jump grows with
the temperature. This copper also becomes unstable between 1.07 and 1.08 of its volume,
which the default range includes. Give it volumes from 0.97 to 1.07, which is enough up to
about 500 K. A range that starts at 1 is too narrow: the jump is then above the limit already
at 300 K. For higher temperatures, take another potential.

## Definition

At each temperature $T$, the function to be minimized over the volume $V$ is

$$
F(V, T) = E(V) + F_\mathrm{vib}(V, T) + F_\mathrm{el}(V, T) + PV,
$$

where $E$ is the static energy, $F_\mathrm{vib}$ the harmonic free energy of the vibrations
and $P$ the pressure (`pressure`). $F_\mathrm{el}$ is the free energy of the electrons,
which is zero without `electrons`.

The values at the volumes are fitted by the third-order Birch–Murnaghan form, a cubic
polynomial in $V^{-2/3}$. The minimum of the fit is the equilibrium volume $V(T)$, and its
value there is the Gibbs energy $G = F(V(T), T)$. The curvature gives the bulk modulus
$B_T = V\,\partial^2F/\partial V^2$.

The entropy $S = S_\mathrm{vib} + S_\mathrm{el}$ and the heat capacity at constant volume
$C_V$ of the vibrations and the electrons are fitted in the same way. At $V(T)$ they give
the volumetric thermal expansion $\alpha$ and the heat capacity at constant pressure $C_P$:

$$
\alpha = \frac{1}{B_T}\left(\frac{\partial S}{\partial V}\right)_T, \qquad
C_P = C_V + T V B_T \alpha^2.
$$
