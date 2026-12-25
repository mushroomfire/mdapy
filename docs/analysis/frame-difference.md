# Difference between frames

`FrameDifference` computes how much a column of each atom has changed since a reference
frame, such as the first frame of a trajectory. For example, it shows which atoms have
gained or lost neighbors. It matches the atoms by their ids, so the frames may list them
in another order.

The example shakes a copper crystal and computes the change of the coordination number:

```python
import numpy as np
from mdapy.analysis import CoordinationNumber, FrameDifference
from mdapy.build import build_crystal

# copper with ids, then the same atoms shaken by 0.4 Å and in another order
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
copper = copper.with_columns(id=np.arange(1, len(copper) + 1))
rng = np.random.default_rng(4)
hot = copper.with_columns(
    positions=copper["positions"] + rng.normal(0, 0.4, (len(copper), 3))
)
hot = hot.gather(rng.permutation(len(hot)))

coordination = CoordinationNumber(3.0)
before = copper.with_columns(coordination.compute(copper))
after = hot.with_columns(coordination.compute(hot))
change = FrameDifference("coordination").compute(after, before)
after = after.with_columns(change)  # the column coordination_change
```

```python
from mdapy.visualization import render, write_png

write_png(
    "images/frame-difference.png",
    render(
        after,
        color="coordination_change",
        colormap="coolwarm",
        value_range=(-6, 6),
        view="iso",
        width=680,
        height=500,
        legend=True,
    ),
)
```

![The change of the coordination of each atom](images/frame-difference.png)

*The atoms of shaken copper, colored by the change of their coordination. Each atom had 12
neighbors within 3 Å before. Most now have fewer (blue), and a few have more (orange).*

## Parameters

`FrameDifference(column)`

| Name | Type | Meaning |
|---|---|---|
| `column` | str | a column of numbers, a component such as `"velocities.z"`, or an expression over the columns |

`compute(system, reference)` takes the frame and the reference frame. If both have an `id`
column, their atoms are matched by the ids. Otherwise the atoms must be in the same order.

Positions are subtracted as they are, so the position of an atom that crosses a periodic
boundary changes by a whole box. To take the crossing into account, use the [atomic
displacement](displacement.md).

## Results

`compute` returns a `FrameDifferenceResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `difference` | (N,) or (N, k) float64 | the value of each atom of the system minus its value in the reference |
| `name` | str | the name of the column |

`System.with_columns(result)` adds `difference` under the name of the column followed by
`_change`. Dots become underscores, as in `velocities_z_change`.

## Errors

The constructor raises `InvalidParameter` when the column is not a name. `compute` raises
`MissingProperty` when an atom is not in the reference. It raises `InvalidParameter`

- when the column contains text;
- when the reference has repeated ids;
- when there are no ids and the reference has another number of atoms.

## See also

- [Frozen values](freeze.md) keeps the value of the reference itself.
- OVITO has the same analysis as [Difference between
  frames](https://docs.ovito.org/reference/pipelines/modifiers/difference_between_frames.html).
