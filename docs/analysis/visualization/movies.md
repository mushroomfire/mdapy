# Movies

`mdapy.visualization.write_movie` writes a sequence of pictures as a movie, for example
the frames of a trajectory. It uses [FFmpeg](https://ffmpeg.org), which is not part of
MDAPY. Install it with `conda install ffmpeg`, `brew install ffmpeg` or
`apt install ffmpeg`, so that it is on the `PATH`.

<!-- skip-test -->
```python
from mdapy.io import read_trajectory
from mdapy.visualization import render, write_movie

frames = read_trajectory("run.dump")
camera = dict(view="iso", focus=(50.0, 50.0, 50.0), span=150.0)
pictures = (
    render(frame, width=1280, height=720, device="auto", **camera) for frame in frames
)
write_movie("run.mp4", pictures, fps=30)
```

**Use a generator.** Give the pictures as a generator, as in the example. Each picture is
then drawn when the movie needs it, and a long movie does not fill the memory.

**Fix the camera.** Set `focus` and `span`. Otherwise the camera adjusts to the atoms of
each frame, and the movie jumps.

## Parameters

`write_movie(path, pictures, *, fps=30)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `path` | str or path-like | | | the file; FFmpeg chooses the format from its suffix, such as `.mp4` |
| `pictures` | iterable of (H, W, 3) or (H, W, 4) uint8 | | | the images, all of the same size, as [`render`](rendering.md) returns them |
| `fps` | float64 | 30 | 1/s | the number of pictures per second |

The movie is encoded with H.264 if FFmpeg offers it for the format, which is usual for
`.mp4`. Players need even sizes, so a picture with an odd size is padded. A movie has no
transparency, so draw the pictures with a `background`.

A `.gif` repeats without end, also on a web page and in a presentation. Its 256 colors are
chosen from the pictures. It is much larger than an `.mp4`, so use it for a few seconds only. Players
show a GIF at its right speed when 100/`fps` is an integer, such as for 20 or 25 pictures per second.

## Errors

`write_movie` raises

- `FileNotFoundError` when FFmpeg is not on the `PATH`;
- [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)
  when `fps` is not positive, when there are no pictures, when a picture is not an image
  or differs in size from the first one, or when the pictures have more than 8192 × 4320
  pixels, the largest size of H.264;
- [`CalculationFailed`](../../reference/api/utilities.md#mdapy.errors.CalculationFailed)
  when FFmpeg fails; the message contains the output of FFmpeg.

## See also

- [Vibrations and magnetic structures](vibrations-and-moments.md) makes movies of a phonon and
  of a spin wave that repeat without a visible end.
- [A movie that flies through a crystal](../../examples/movie.md) makes a movie from a
  single system.
