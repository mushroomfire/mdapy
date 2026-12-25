# Smoothed trajectories

In a movie of a hot system the atoms vibrate so fast that slower motion is hard to see.
`smooth_trajectory` averages the positions of each frame over a window of neighboring
frames. The thermal vibrations cancel, and the slow motion remains. The function follows
the atoms through the periodic boundaries. It also averages velocities, forces and other
columns of real numbers.

The example smooths the path of one atom that vibrates and drifts slowly through a
periodic box:

```python
import numpy as np
import mdapy as mp
from mdapy.transform import smooth_trajectory

# an atom that drifts slowly along x through a periodic box of 10 Å,
# vibrating by 0.3 Å in each of 100 frames
box = mp.Box(10.0)
rng = np.random.default_rng(6)
t = np.arange(100)
x = 0.12 * t + rng.normal(0, 0.3, 100)
frames = [
    mp.System(box.wrap([[x[k], 5.0, 5.0]])[0], box, elements="Ar").with_columns(id=[1])
    for k in t
]

smoothed = smooth_trajectory(frames, 9)  # the frames, each computed when used
smoothed[50]["positions"]  # the mean of frames 46 to 54 about the atom
```

The next code draws the unwrapped path, frame by frame and smoothed:

```python
from mdapy.analysis import trajectory_lines
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(
        t, trajectory_lines(frames)[0, :, 0], ".", color="#bbbbbb", label="each frame"
    )
    ax.plot(t, trajectory_lines(smoothed)[0, :, 0], label="smoothed over 9 frames")
    ax.set_xlabel("Frame")
    ax.set_ylabel("x (Å), unwrapped")
    ax.legend(frameon=False)
    plot.save(fig, "images/smooth-trajectory", formats=("png",))
```

![A path smoothed over nine frames](images/smooth-trajectory.png)

*The unwrapped x coordinate of the atom in each frame, and smoothed over 9 frames. The
atom crosses the box about once every 80 frames. The smoothed path follows the drift
through the boundary, without the vibration.*

## Parameters

`smooth_trajectory(frames, window)`

| Name | Type | Meaning |
|---|---|---|
| `frames` | sequence of `System` | the frames, such as a [`Trajectory`](../structures/trajectory.md), with the same atoms in each. The atoms are matched by the `id` column if the frames have one; otherwise they must be in the same order. Without an `image` column, atoms must move less than half the box between frames |
| `window` | int32 | the number of frames in the average: the frame itself, `(window - 1) // 2` frames before it and `window // 2` after it. Beyond the ends, the first or the last frame is repeated. 1 leaves the positions as they are |

## Results

`smooth_trajectory` returns a sequence of systems, one for each frame. Each is computed
when you use it. It contains

- the mean positions, placed near the positions that the atoms have in that frame;
- the mean of every other column of real numbers, matched by atom;
- the columns of integers or text, such as ids and elements, without a change.

## Errors

`smooth_trajectory` raises `InvalidParameter` when the window is not a positive integer,
or when there are no frames. When you use a frame, `InvalidParameter` is raised if the
frames of its window do not have the same atoms, and `IndexError` if the index is beyond
the end.

## See also

- [Time averages](time-average.md) computes the mean over all frames.
- OVITO has the same function as [Smooth
  trajectory](https://docs.ovito.org/reference/pipelines/modifiers/smooth_trajectory.html).
