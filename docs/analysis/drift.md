# Center-of-mass drift

Sometimes a whole system moves during a simulation, for example because the thermostat
does not conserve the momentum, or because a cluster flies away. This drift disturbs
averages of the positions and pictures of the paths. `remove_drift` removes it: it moves
each frame so that the center of mass of the atoms stays where it is in a reference frame.

The example draws the paths of ten atoms that drift together through a periodic box, with
and without the drift:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import trajectory_lines
from mdapy.transform import remove_drift
from mdapy.visualization import colormap, render

# ten atoms that wander and drift together through a periodic box
rng = np.random.default_rng(2)
box = mp.Box(20.0)
steps = rng.normal(0, 0.3, (200, 10, 3)) + [0.08, 0.05, 0.0]
walk = rng.random((10, 3)) * 20 + np.cumsum(steps, axis=0)
frames = [mp.System(box.wrap(x)[0], box, elements="Ar") for x in walk]

steady = remove_drift(frames)  # the frames moved, read when they are used
colors = colormap(np.arange(10), "labels")  # one for each atom and its path
for name, these in (("drift", frames), ("steady", steady)):
    paths = trajectory_lines(these)  # unwrapped, (10, 200, 3)
    render(
        these[-1].with_columns(positions=paths[:, -1]),
        f"images/{name}.png",
        color=colors,
        radius=0.8,
        lines=paths,
        line_radius=0.12,
        line_color=colors,
        view=(0.0, 0.0, -1.0),
        width=420,
        height=420,
    )
```

![Paths with the drift](images/drift.png){ width="49%" }
![Paths without the drift](images/steady.png){ width="49%" }

*The unwrapped paths of ten atoms over 200 frames, seen along the z axis. Each path has
the color of its atom, which is drawn at the end of the path. Left: the whole system
drifts toward the upper right. Right: the center of mass stays where it is in the first
frame.*

## Parameters

`remove_drift(frames, reference=0, *, atoms=None, unwrap=True)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `frames` | sequence of `System` | | the frames: a [`Trajectory`](../structures/trajectory.md), a slice of one, or a list |
| `reference` | int32 | `0` | the index of the frame whose center of mass is kept; a negative index counts from the end |
| `atoms` | mask or indices | all | the atoms whose center of mass is kept, chosen in the first frame |
| `unwrap` | bool | `True` | `True`: follow the atoms through the periodic boundaries to find the center of mass; `False`: take the positions as they are |

**Masses.** They come from the `mass` column of the first frame, or else from its
elements. If the frame has neither, all masses are equal, and the center of mass is the
geometric center.

**Matching and unwrapping.** The atoms are matched and unwrapped as for the [mean squared
displacement](msd.md#parameters). The center of mass of wrapped positions jumps when an
atom crosses a periodic boundary. Use `unwrap=False` only when the positions are already
unwrapped.

## Results

`remove_drift` returns a sequence with as many frames as `frames`. As with a
[`Trajectory`](../structures/trajectory.md), each frame is read when it is used, an
integer index selects one frame, and a slice selects several.

In each frame, all atoms are moved by the same translation. The other columns and the box
do not change. After the move some atoms may be outside the box, and
[`wrap`](../structures/build/transform.md) puts them back.

The attribute `shifts` contains the (T, 3) translations in Å, which are the drift of the
center of mass with the opposite sign. MDAPY computes the centers of mass in one pass over
the frames when you call `remove_drift`.

## Errors

`remove_drift` raises `InvalidParameter`

- when there are no frames;
- when `reference` is not one of the frames;
- when `atoms` is not a mask or indices of the first frame;
- when the masses of the chosen atoms add up to zero;
- when the frames do not have the same atoms, as for the [mean squared
  displacement](msd.md#errors).

## See also

- OVITO has the same function as its center of mass correction. It takes the positions as
  they are, which corresponds to `unwrap=False`. For wrapped positions, apply its unwrap
  trajectories modifier first.
