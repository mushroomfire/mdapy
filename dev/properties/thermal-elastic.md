# Elastic constants at finite temperature

Crystals become softer when they are heated. `thermal_elastic_constants` computes the
isothermal and the adiabatic elastic constants at the temperatures of a [quasi-harmonic
calculation](quasi-harmonic.md), which you do first. It needs no molecular dynamics. Close
to the melting point, where the vibrations are strongly anharmonic, use [molecular
dynamics](md-elastic.md) instead.

<!-- skip-test -->
```python
import numpy as np
from mdapy.properties.elastic import thermal_elastic_constants
from mdapy.properties.phonons import primitive_cell
from mdapy.properties.thermodynamics import quasi_harmonic

cell = primitive_cell(crystal)  # relaxed, as for the phonons
qha = quasi_harmonic(cell, potential, np.arange(0, 901, 100))
result = thermal_elastic_constants(qha, potential)
result.isothermal[:, 0, 0]  # C11 in GPa at each temperature
result.adiabatic[:, 3, 3]  # C44
fast = thermal_elastic_constants(qha, potential, method="quasi-static")
```

This draws the isothermal constants of copper, computed in two ways:

<!-- skip-test -->
```python
from mdapy.visualization import plot

t = qha.temperatures
with plot.style():
    fig, ax = plot.figure("single")
    for name, (i, j) in {"C11": (0, 0), "C12": (0, 1), "C44": (3, 3)}.items():
        (line,) = ax.plot(t, result.isothermal[:, i, j], marker="o", label=name)
        ax.plot(t, fast.isothermal[:, i, j], ":", color=line.get_color())
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Isothermal elastic constant (GPa)")
    ax.legend()
    plot.save(fig, "images/thermal-elastic", formats=("png",))
```

![Elastic constants of copper at finite temperature](images/thermal-elastic.png)

*The isothermal elastic constants of copper against the temperature, with the EAM potential
of Mishin et al., by the quasi-harmonic method (solid) and the quasi-static method (dotted).
The quasi-static constants include only the thermal expansion, and they soften less. At low
temperature the zero-point vibrations make the quasi-harmonic constants a little stiffer.*

## The two methods

The elastic constants at a temperature are the second derivatives of the free energy with
respect to strain, at the volume that the crystal has at this temperature.

- **`"quasi-harmonic"`**, the default, uses the static energy and the free energy of the
  vibrations. It needs the phonons of every strained cell. Without symmetry these are 73
  phonon calculations for each cell, which take a few seconds with an EAM potential.
- **`"quasi-static"`** uses the static energy only, so the crystal softens only because it
  expands. It is much faster, because it needs no phonons. Well below the melting point the
  results are close to the quasi-harmonic ones. Near it they are too stiff.

MDAPY computes the derivatives for the cells of the quasi-harmonic calculation whose volumes
lie around those of the temperatures. A cubic polynomial in the volume is fitted to them and
gives the constants at the volume of each temperature.

## Parameters

`thermal_elastic_constants(qha, calculator, *, method="quasi-harmonic", strain=5e-3, supercell=None, mesh=20, displacement=0.01, max_force=1e-6, max_steps=5000, symmetry=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `qha` | `QuasiHarmonicResult` | | | the result of [`quasi_harmonic`](quasi-harmonic.md), with its cells |
| `calculator` | `Calculator` | | | computes energies and forces; use the calculator of the quasi-harmonic calculation |
| `method` | str | `"quasi-harmonic"` | | `"quasi-harmonic"` or `"quasi-static"` |
| `strain` | float64 | 5e-3 | | the size $h$ of the Lagrangian strains of the finite differences |
| `supercell`, `mesh`, `displacement` | | | | for the phonons of the strained cells, as in [`phonons`](phonons.md) |
| `max_force` | float64 | 1e-6 | eV/Å | the largest force left when the atoms of a strained cell are relaxed |
| `max_steps` | int32 | 5000 | | the largest number of steps of each relaxation |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry operations of the crystal, found by [spglib](../analysis/space-group.md), to compute fewer strains and phonons. `None` means `True` |

With symmetry, 12 of the 73 strained cells are enough for a cubic crystal, and 36 for hcp.

The strained cells keep the supercell of the unstrained cell, and the same periodic images
for the force constants. This makes the free energy change smoothly with the strain, even if
the supercell is thinner than the range of the force constants.

With [DFT](../dft/dft.md), all strained cells use one k-point mesh if the lengths of the
cells differ by up to 5 %. Otherwise each cell and its strained copies have a mesh of their
own.

## Results

The function returns a `ThermalElasticResult`. Its arrays are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | the temperatures |
| `isothermal` | (T, 6, 6) float64 | GPa | the isothermal elastic constants $C^T$, in Voigt order xx, yy, zz, yz, xz, xy |
| `adiabatic` | (T, 6, 6) float64 | GPa | the adiabatic elastic constants $C^S$, which determine the speed of sound |
| `method` | str | | the method that was used |

Under a pressure, the constants are the stress–strain coefficients. They determine the speed
of sound and the stability of the crystal under this pressure.

## Errors

`thermal_elastic_constants` raises `InvalidParameter` when

- `method` is unknown, or `strain` is not positive;
- `qha` contains no cells;
- a relaxation does not converge within `max_steps`;
- a strained cell has imaginary frequencies;
- the potential is not smooth at its cutoff, and a pair of atoms crosses the cutoff between
  two strained cells (quasi-harmonic method only).

In the last case the free energy jumps where the pair crosses the cutoff, and the jump
enters the second derivatives in full. With NEP models, or potentials that are cut off
without smoothing, this can change the elastic constants by 5 to 60 %. MDAPY therefore stops
before the phonons of the strained cells if the jump is more than 2 % of the change of the
free energy over the strain, measured as in
[`quasi_harmonic`](quasi-harmonic.md#crossing-the-cutoff). Use a potential that is smooth at
its cutoff, or a strain with which the pair stays on one side.

## Definition

A cell of volume $V$ is deformed by the Lagrangian strain $\eta$, which means that it is
multiplied by $\sqrt{1 + 2\eta}$. Its atoms relax, and

$$
C_{ij} = \frac{1}{V}\frac{\partial^2 F}{\partial\eta_i\,\partial\eta_j},
$$

where $i$ and $j$ are the Voigt components 1 to 6 (xx, yy, zz, yz, xz, xy), with engineering
shears. The derivatives are central differences with step $h$. $F$ is the static energy $E$
plus the free energy of the vibrations at the temperature $T$. The quasi-static method uses
$E$ alone.

Under a pressure $P$ the stress–strain coefficients are

$$
B_{ijkl} = C_{ijkl} - P(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk} - \delta_{ij}\delta_{kl}),
$$

written with the Cartesian indices $i, j, k, l$. The symbol $\delta_{ik}$ is 1 for $i = k$
and 0 otherwise.

The adiabatic constants $C^S$ follow from the isothermal ones $C^T$, the heat capacity of
the cell at constant volume $C_V$, and the thermal expansion tensor $\alpha$ with its Voigt
components $\alpha_k$ ([Wallace (1972)](../reference/references.md#wallace1972)):

$$
C^S_{ij} = C^T_{ij} + \frac{T V \lambda_i\lambda_j}{C_V}, \qquad
\lambda_i = \sum_k C^T_{ik}\,\alpha_k.
$$

MDAPY gets $\alpha$ from how the shape of the cells changes with their volume.
