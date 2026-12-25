# Atomic temperature

A simulation box can be hot in one place and cold in another, for example around a
collision cascade or a moving crack. The atomic temperature shows such hot spots. For each
atom, it is the temperature of the group formed by the atom and its neighbors, from their
velocities relative to the center of mass of the group.

In MDAPY it is the class `AtomicTemperature`. The example computes it for a copper crystal
at 300 K:

```python
import numpy as np
from mdapy import units
from mdapy.analysis import AtomicTemperature
from mdapy.build import build_crystal

# an fcc Cu crystal of 6 x 6 x 6 cubic cells with velocities at 300 K
a = 3.615
system = build_crystal("fcc", a, elements="Cu", repeat=(6, 6, 6))
mass = 63.546  # amu
spread = np.sqrt(units.BOLTZMANN * 300 / (mass * units.AMU_A2_PER_PS2_TO_EV))
velocities = np.random.default_rng(0).normal(scale=spread, size=(len(system), 3))
system = system.with_columns(velocities=velocities)  # Å/ps

result = AtomicTemperature(cutoff=3.0).compute(system)
result.temperature.mean()  # about 300 K
system = system.with_columns(result)  # the column 'temperature'
```

The next example is a thermal spike. The atoms near the middle of a larger crystal have
velocities of about 2300 K, and the others of 300 K:

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

crystal = build_crystal("fcc", a, elements="Cu", repeat=(14, 14, 14))
x = crystal["positions"] - crystal.box.matrix.diagonal() / 2
kelvin = 300 + 2000 * np.exp(-(x**2).sum(axis=1) / (2 * 8.0**2))
spread = np.sqrt(units.BOLTZMANN * kelvin / (mass * units.AMU_A2_PER_PS2_TO_EV))
rng = np.random.default_rng(1)
spike = crystal.with_columns(velocities=rng.normal(size=x.shape) * spread[:, None])

local = AtomicTemperature(cutoff=5.0).compute(spike).temperature
render(spike, "images/temperature.png", atoms=x[:, 1] < 0, color=local, colormap="coolwarm",
       value_range=(0, 2400), width=800, height=700, legend="temperature (K)")  # fmt: skip
```

![Atomic temperature of a thermal spike](images/temperature.png)

*A crystal with a thermal spike, cut through the middle. The color is the temperature over
the neighbors within 5 Å, from 300 K (blue) to about 2000 K in the core (red).*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | neighbors closer than this distance belong to the group of an atom |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). A neighbor list that you pass must reach `cutoff`.

The system needs `velocities` in Å/ps. The masses come from the `mass` column in amu.
Without this column, MDAPY uses the standard atomic weights of the elements in the
`element` column.

## Results

`compute` returns a `TemperatureResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `temperature` | (N,) float64 | the temperature in K of each atom and its neighbors, NaN for an atom without neighbors; written to the column `temperature` |

## Errors

The constructor raises `InvalidParameter` when the cutoff is not positive. `compute`
raises it when the neighbor list does not fit. It raises `MissingProperty` when the system
has no `velocities`, or neither a `mass` nor an `element` column.

## Definition

The group $G_i$ of atom $i$ consists of the atom and its neighbors within the cutoff. It
has $n_i$ atoms with masses $m_j$ and velocities $\mathbf v_j$. The temperature $T_i$ of
atom $i$ is

$$
T_i = \frac{1}{3(n_i - 1)\, k_B} \sum_{j \in G_i} m_j
\lvert \mathbf v_j - \bar{\mathbf v}_i \rvert^2 ,
\qquad
\bar{\mathbf v}_i = \frac{\sum_{j \in G_i} m_j \mathbf v_j}{\sum_{j \in G_i} m_j} ,
$$

where $k_B$ is the Boltzmann constant and $\bar{\mathbf v}_i$ is the velocity of the
center of mass of the group.

Subtracting the motion of the center of mass removes three of the $3 n_i$ degrees of
freedom. A group in equilibrium at a temperature $T$ therefore has $T_i = T$ on average,
and a uniform drift of the atoms changes nothing. In a small periodic box, a neighbor
within the cutoff through several images is counted once, and the images of the atom
itself are not counted.
