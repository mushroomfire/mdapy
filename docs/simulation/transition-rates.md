# Rates from transition state theory

How often does a vacancy or a solute atom jump at a given temperature?
`mdapy.properties.transport.vineyard_rate(initial, saddle, calculator)` computes the rate of
such a thermally activated event in harmonic transition state theory. It needs the initial
state and the saddle point, which you find with [`neb`](neb.md) or [`dimer`](dimer.md). From
these it computes the barrier and the normal modes of both states.

At high temperature, where the crystal expands and the vibrations are no longer harmonic, use
[`free_energy_barrier`](free-energy-barriers.md).

The example is a vacancy in tungsten that jumps to a neighboring site:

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

The rate follows an Arrhenius line:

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

*Rate of one jump of a vacancy along [111] in tungsten from 800 K to 2400 K. The barrier is
1.91 eV and the attempt frequency 36 THz.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `initial` | `System` | | the initial state, a minimum of the energy, periodic in every direction, with a `mass` or an `element` column |
| `saddle` | `System` | | the saddle point, with the same atoms and the same box. For a band with a climbing image, this is the image of highest energy |
| `calculator` | `Calculator` | | computes the energy and the forces |
| `displacement` | float64 | 0.005 | how far each atom is moved along ±x, ±y and ±z to compute the second derivatives of the energy, in Å |

The second derivatives come from central differences of the forces. This takes six
computations of the forces for each atom, in both states. All atoms of the cell take part.

If the forces of a potential jump at its cutoff and a shell of neighbors lies there, the attempt
frequency depends on `displacement`. This happens with `EAM.zhou` for fcc metals: for a vacancy in
copper it is 3.1 to 3.3 THz with displacements up to 0.005 Å and 4.2 to 4.3 THz from 0.04 Å on, which
is the value at real temperatures. Compare two displacements, and take one as large as the
vibrations if they disagree.

## Results

`vineyard_rate` returns a `VineyardResult`.

| Attribute or method | Type | Meaning |
|---|---|---|
| `barrier` | float64 | the energy of the saddle point minus the energy of the initial state in eV |
| `prefactor` | float64 | the attempt frequency in THz |
| `initial` | (3N − 3,) float64 | the frequencies of the initial state in THz, ascending |
| `saddle` | (3N − 4,) float64 | the frequencies of the stable modes of the saddle point in THz, ascending |
| `unstable` | float64 | the magnitude of the imaginary frequency of the unstable mode of the saddle point in THz |
| `rate(temperature)` | float64 or (T,) float64 | the rate in 1/s at one or several temperatures in K |

This is the rate of one event, from this initial state through this saddle point. Often
there are several equivalent events, whose rates add up. A vacancy in a bcc crystal can jump
to any of its eight nearest neighbors, so its total rate is eight times as high.

## Errors

`vineyard_rate` raises `InvalidParameter` when

- a state is not periodic in every direction, or an atom has neither an element nor a mass;
- the two states differ in the number, elements, types or masses of their atoms, whose order
  does not matter, or in their box;
- the states have fewer than two atoms;
- `displacement` is not positive;
- the calculator does not compute the energy and the forces;
- the initial state has a mode of negative curvature, or the saddle point does not have
  exactly one.

`rate` raises it for a temperature that is not positive.

## Definition

In harmonic transition state theory, the rate of an event at the temperature T is

$$
k = \nu^* \exp\left(-\frac{\Delta E}{k_\mathrm{B} T}\right),
\qquad
\nu^* = \frac{\prod_{i=1}^{3N-3} \nu_i}{\prod_{i=1}^{3N-4} \nu_i^\mathrm{saddle}},
$$

where ΔE is the barrier ([Vineyard 1957](../reference/references.md#vineyard1957)). $\nu_i$
are the frequencies of the normal modes of the initial state, and $\nu_i^\mathrm{saddle}$
those of the stable modes of the saddle point. The unstable mode of the saddle point is left
out, and so are the three rigid translations of the periodic cell in both states. The
frequencies come from the dynamical matrix, which contains the second derivatives of the
energy divided by the square roots of the masses of the two atoms.

!!! quote "Please cite"
    [Vineyard (1957)](../reference/references.md#vineyard1957).
