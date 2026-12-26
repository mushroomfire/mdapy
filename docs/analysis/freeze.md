# Frozen values

`freeze` copies the values of a column from one frame to the atoms of another. In this way
a later frame can keep a property of the start, such as the place or the structure that
each atom had, so that you can compare it with the present state. The function matches the
atoms by their ids.

The example asks where each atom of a melt started. It melts copper at 2500 K with 10 ps
of [molecular dynamics](../simulation/running.md):

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.identify import CommonNeighborAnalysis
from mdapy.simulation import MolecularDynamics
from mdapy.transform import freeze

copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 6, 6))
copper = copper.with_columns(id=np.arange(1, len(copper) + 1))
potential = EAM.zhou(["Cu"])
with MolecularDynamics(copper, potential, timestep=0.002) as md:
    md.velocities(5000, seed=1)
    md.run(5000, ensemble="npt", temperature=2500.0, pressure=0.0)
    liquid = md.system

liquid = freeze(liquid, copper, "positions.x")  # the column positions_x_frozen

# the same for the structure: the atoms that are no longer what they were
cna = CommonNeighborAnalysis()
start = copper.with_columns(cna.compute(copper))
liquid = freeze(liquid.with_columns(cna.compute(liquid)), start, "cna_structure")
changed = liquid.where("cna_structure != cna_structure_frozen")
changed.sum()  # 1728: every atom, the crystal has melted
```

The next code draws the crystal and the liquid. The color of each atom shows where it
started along x:

```python
from mdapy.visualization import render, write_png

options = dict(
    colormap="jet",
    value_range=(0, copper.box.matrix[0, 0]),
    legend="x at the start (Å)",
    view="front",
    width=640,
    height=420,
)
write_png(
    "images/freeze.png",
    np.hstack(
        [
            render(copper, color=copper["positions.x"], **options),
            render(liquid, color="positions_x_frozen", **options),
        ]
    ),
)
```

![Atoms colored by where they started](images/freeze.png)

*Copper before and after melting. Left: the crystal, colored from blue to red along x.
Right: the liquid after 10 ps, where each atom still has the color of its starting
position. The colored stripes have mixed over some ångströms. Atoms that crossed the
periodic boundary at the ends of the box have taken their color to the other side.*

## Parameters

`freeze(system, reference, column, *, name=None)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the frame that receives the values |
| `reference` | `System` | | the frame with the values. If both frames have an `id` column, the atoms are matched by the ids; otherwise they must be in the same order |
| `column` | str | | a column, a component such as `"positions.z"`, or an expression over the columns |
| `name` | str | `None` | the name of the new column; by default the name of the column with underscores in place of dots, followed by `_frozen` |

## Results

`freeze` returns the system with the values of the reference in the new column. The other
columns do not change.

## Errors

`freeze` raises `MissingProperty` when an atom of the system is not in the reference. It
raises `InvalidParameter` when the reference has repeated ids, or when there are no ids
and the reference has another number of atoms.

## See also

- [Difference between frames](frame-difference.md) computes the change since the
  reference.
- OVITO has the same function as [Freeze
  property](https://docs.ovito.org/reference/pipelines/modifiers/freeze_property.html).
