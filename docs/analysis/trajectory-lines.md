# Trajectory lines

A picture of the paths of atoms shows how they move, for example how they diffuse from
site to site. `trajectory_lines` computes the path of each atom over the frames of a
trajectory and follows it through the periodic boundaries. `render(lines=...)` draws the
paths.

The example draws the paths of twelve atoms that wander through a periodic box:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import trajectory_lines
from mdapy.visualization import colormap, render

# twelve atoms that wander through a periodic box for 300 frames
rng = np.random.default_rng(1)
box = mp.Box(20.0)
walk = rng.random((12, 3)) * 20 + np.cumsum(rng.normal(0, 0.3, (300, 12, 3)), axis=0)
frames = [
    mp.System(box.wrap(x)[0], box, elements="Ar").with_columns(id=np.arange(1, 13))
    for x in walk
]

paths = trajectory_lines(frames)  # (12, 300, 3), unwrapped
some = trajectory_lines(frames, atoms=[0, 3, 5])  # (3, 300, 3)
colors = colormap(np.arange(12), "labels")  # one for each atom and its path
render(
    frames[-1],
    "images/trajectory-lines.png",
    color=colors,
    radius=0.8,
    lines=paths,
    line_radius=0.12,
    line_color=colors,
    wrap_lines=True,
    view=(-1.0, -0.7, -0.5),
    width=600,
    height=600,
)
```

![Paths of wandering atoms](images/trajectory-lines.png)

*The paths of twelve atoms over 300 frames. Each path has the color of its atom, which is
drawn at the end of the path. At a face of the periodic box a path is cut and continues at
the opposite face.*

## Parameters

`trajectory_lines(frames, *, atoms=None, unwrap=True)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `frames` | iterable of `System` | | the frames, such as a [`Trajectory`](../structures/trajectory.md) or a slice of one, read one at a time |
| `atoms` | mask or indices | all | the atoms whose paths are computed, chosen in the first frame |
| `unwrap` | bool | `True` | `True`: follow the atoms through the periodic boundaries; `False`: take the positions as they are |

The atoms are matched and unwrapped as for the [mean squared
displacement](msd.md#parameters).

**Drawing.** `render` draws polylines with these parameters, which
[Rendering](visualization/rendering.md#parameters) describes in full:

- `lines` are the paths;
- `line_radius` is their radius in Å; the default 0.1 corresponds to the line width of 0.2
  in OVITO;
- `line_color` is one color, or one for each line;
- `wrap_lines` cuts the lines at the periodic faces of the box and moves the parts outside
  to the opposite faces.

## Results

`trajectory_lines` returns an (M, T, 3) float64 array with the position of each chosen
atom in each frame. The atoms are in the order of the first frame.

## Errors

`trajectory_lines` raises `InvalidParameter` when `atoms` is not a mask or indices of the
first frame, and in the same cases as the [mean squared displacement](msd.md#errors).

## See also

- OVITO has the same function as its generate trajectory lines modifier. It ignores image
  flags and always follows the nearest image. If the frames have image flags, its lines
  therefore differ for atoms that move more than half the box between two frames.
