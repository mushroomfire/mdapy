# Rates from transition state theory

`mdapy.properties.transport.vineyard_rate(initial, saddle, calculator)` gives the rate of a
thermally activated event, such as the jump of a vacancy or of a solute, in harmonic
transition state theory: from the barrier and from the normal modes of the initial state
and of the saddle point, which [`neb`](neb.md) finds.

```python
import numpy as np
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.transport import vineyard_rate
from mdapy.simulation import minimize, neb

tungsten = EAM.zhou(["W"])
unit = minimize(
    build_crystal("bcc", 3.165, elements="W"), tungsten, cell="full", max_stress=1e-6
).system
a = unit.box.matrix[0, 0]
crystal = build_crystal("bcc", a, elements="W", repeat=(4, 4, 4))

# a vacancy at atom 0 jumping to its neighbor along [111]
positions = crystal["positions"]
neighbor = np.argmin(np.linalg.norm(positions - positions[0] - a / 2, axis=1))
jumped = positions.copy()
jumped[neighbor] = positions[0]
first = add_vacancies(crystal, atoms=[0])
second = add_vacancies(crystal.with_columns(positions=jumped), atoms=[0])
first = minimize(first, tungsten, max_force=1e-6).system
second = minimize(second, tungsten, max_force=1e-6).system
band = neb(first, second, tungsten, images=5, max_force=1e-4)

result = vineyard_rate(band.images[0], band.images[band.highest], tungsten)
result.barrier  # eV, 1.91
result.prefactor  # THz, 36
result.rate(1500.0)  # 1/s, 1.4e7, of this one of the eight jumps of the vacancy
```

The rate follows the line of Arrhenius:

```python
from mdapy.visualization import plot

temperatures = np.linspace(800.0, 2400.0, 50)
with plot.style():
    fig, ax = plot.figure("single")
    ax.semilogy(1000.0 / temperatures, result.rate(temperatures))
    ax.set_xlabel("1000 / T (1/K)")
    ax.set_ylabel("rate (1/s)")
    plot.save(fig, "images/transition-rate", formats=("png",))
```

![Rate of a vacancy's jump in tungsten](images/transition-rate.png)

*The rate of one jump of a vacancy along [111] in tungsten from 800 K to 2400 K: a
barrier of 1.91 eV and an attempt frequency of 36 THz.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `initial` | `System` | | the initial state, a minimum of the energy, periodic, with a `mass` or an `element` column |
| `saddle` | `System` | | the saddle point, the same atoms in the same box, such as the image of highest energy of [`neb`](neb.md) with the climbing image |
| `calculator` | `Calculator` | | computes the energy and the forces |
| `displacement` | float64 | 0.005 | displacement in Å of each atom along x, y and z, by plus and minus, for the second derivatives of the energy |

The second derivatives of the energy come from central differences of the forces: six
computations for each atom, of both states. Every atom of the cell moves; the three rigid
translations of the periodic cell are left out.

## Results

`vineyard_rate` returns a `VineyardResult`.

| Attribute or method | Type | Meaning |
|---|---|---|
| `barrier` | float64 | the energy of the saddle point less that of the initial state, eV |
| `prefactor` | float64 | the attempt frequency in THz |
| `initial` | (3N − 3,) float64 | the frequencies of the initial state in THz, ascending |
| `saddle` | (3N − 4,) float64 | the frequencies of the stable modes of the saddle point in THz, ascending |
| `unstable` | float64 | the frequency of the unstable mode of the saddle point in THz, the magnitude of the imaginary one |
| `rate(temperature)` | float64 or (T,) float64 | the rate in 1/s at temperatures in K |

The rate is that of the event from this initial state through this saddle point. A
vacancy in a bcc crystal has eight such jumps, alike by symmetry, to its eight nearest
neighbors; their rates add up.

## Errors

`vineyard_rate` raises `InvalidParameter` if a state is not periodic in every direction,
the two states differ in the number, elements, types or masses of their atoms (their order
does not matter) or in their box, an atom has neither an element nor a mass, there are fewer than two atoms, the
displacement is not positive, the calculator does not compute the energy and the forces,
the initial state has a mode of negative curvature, or the saddle point has not exactly
one. `rate` raises `InvalidParameter` for a temperature that is not positive.

## Definition

In harmonic transition state theory the rate of an event at a temperature T is

$$
k = \nu^* \exp\left(-\frac{\Delta E}{k_\mathrm{B} T}\right),
\qquad
\nu^* = \frac{\prod_{i=1}^{3N-3} \nu_i}{\prod_{i=1}^{3N-4} \nu_i^\mathrm{saddle}},
$$

with ΔE the barrier, $\nu_i$ the frequencies of the normal modes of the initial state and
$\nu_i^\mathrm{saddle}$ those of the stable modes of the saddle point, the three rigid
translations of the periodic cell left out of both and the unstable mode of the saddle
point left out of its product ([Vineyard 1957](../reference/references.md#vineyard1957)).
The frequencies are those of the dynamical matrix, the second derivatives of the energy
divided by the square roots of the masses of the two atoms.

!!! quote "Please cite"
    [Vineyard (1957)](../reference/references.md#vineyard1957).
