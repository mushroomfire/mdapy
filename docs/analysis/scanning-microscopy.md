# Scanning transmission electron microscopy

A scanning transmission electron microscope (STEM) focuses its electrons to a probe narrower than an
atom and moves it from point to point over a thin sample. Detectors behind the sample count the
scattered electrons at every point, and these counts form the image. The image depends on the angles
that a detector covers. At high angles, heavy atoms are bright and light ones are dark, so an image
of this kind shows directly where the heavy atoms of an alloy are. Other detectors make light atoms
visible or measure the electrostatic potential.

`ScanningMicroscopy` computes such images from the positions of the atoms with the multislice
method, which includes multiple scattering. One run gives the counts of all detectors, for as many
thicknesses of the sample as you like. It can also keep the whole diffraction pattern at every
point, which is called 4D-STEM. It runs on the processor and on
[NVIDIA and AMD GPUs](../simulation/gpu.md).

The example puts a single layer of copper atoms into aluminum, as in the first precipitates of
aged aluminum alloys (Guinier–Preston zones), relaxes the atoms, and computes the images of two
detectors:

```python
import numpy as np
from mdapy.analysis.microscopy import Detector, Lens, ScanningMicroscopy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import plot

alloy = build_crystal("fcc", 4.05, elements="Al", repeat=(10, 10, 8))
x, y, z = alloy["positions"].T
zone = (abs(x - 20.25) < 0.1) & (abs(y - 20.25) < 7)
alloy = alloy.with_columns(element=np.where(zone, "Cu", "Al"))
alloy = minimize(alloy, EAM.zhou(["Al", "Cu"])).system

microscope = ScanningMicroscopy(
    Lens(aperture=20),
    {"HAADF": (50, 100), "ABF": (10, 20)},
    200,
    region=(11, 11, 29, 29),
    slice_thickness=2.025,  # a plane for every layer of atoms
    vibrations=0.03,
)
scan = microscope.compute(alloy)
scan.signals["HAADF"].shape  # (1, 58, 58): thickness, y and x
images = [scan.image(name, pixel=0.15, blur=0.35) for name in ("HAADF", "ABF")]

with plot.style():
    fig, axes = plot.figure("double", 78, ncols=2)
    for ax, image, name in zip(axes, images, ("HAADF", "ABF")):
        ax.imshow(image.intensity, cmap="gray", origin="lower")
        ax.set(xticks=[], yticks=[], title=name)
    plot.save(fig, "images/scanning-microscopy", formats=("png",))
```

![HAADF and ABF images of a layer of copper atoms in aluminum](images/scanning-microscopy.png)

*A layer of copper atoms, 14 Å wide, in 32 Å of aluminum at 200 kV, seen along [001]. The width of
each image is 18 Å. Left: electrons scattered by 50 to 100 mrad (HAADF). The columns of copper
are much brighter than those of aluminum. Right: electrons in the outer half of the probe (ABF),
where every column is dark, those of copper only somewhat darker.*

The probe starts at the points `scan.x` and `scan.y`. They lie as far apart as they may without any
loss, and `image` then computes the values between them exactly. The size of the electron source of
the microscope, which blurs every image, is the `blur` of `image`. It needs no new run.

## Detectors

A detector is a pair of angles in mrad, the inner and the outer one. The angles are best chosen
relative to the `aperture` of the lens, which is the semi-angle of convergence of the probe:

| Detector | Angles | Shows |
|---|---|---|
| bright field (BF) | 0 to a part of the aperture | the phase of the sample, as an HRTEM image |
| annular bright field (ABF) | the outer half of the aperture | all columns dark, light atoms too |
| annular dark field (ADF, LAADF) | from the aperture to about 50 mrad | also strain and disorder |
| high-angle annular dark field (HAADF) | from about three times the aperture outward | bright atoms, the heavier the brighter: about $Z^{1.7}$ |

Every signal is a share of the electrons of the probe, which is also what a calibrated detector
measures. Give the angles of your microscope, because the brightness depends on them.

## The phase of the sample { #the-phase-of-the-sample }

The electric field of the atoms deflects the probe a little. This deflection shows light atoms next
to heavy ones, and in a thin sample it gives the electrostatic potential itself. Two results use it:

- **Center of mass (iCOM).** `scan.center_of_mass` is the mean wave of the electrons at every point.
  `scan.phase()` integrates it to an image of the phase.
- **Segmented detectors (DPC, iDPC).** `Detector(inner, outer, segments, rotation)` divides a ring
  into equal parts, which are counted separately. `scan.phase(name)` computes the phase from the
  differences between them, as microscopes with four segments do.

The next example shows strontium titanate, whose columns contain strontium, titanium with oxygen, and
oxygen alone. It also keeps the diffraction patterns:

```python
a = 3.905
titanate = build_crystal("perovskite", a, elements=("Sr", "Ti", "O"), repeat=(7, 7, 10))
microscope = ScanningMicroscopy(
    Lens(aperture=25, defocus=20),  # the focus in the middle of the sample
    {"HAADF": (60, 110), "ABF": (12.5, 25), "quarters": Detector(8, 50, 4, 45)},
    200,
    region=(1.5 * a, 1.5 * a, 3.5 * a, 3.5 * a),
    patterns=50,
    slice_thickness=a / 2,
    vibrations={"Sr": 0.024, "Ti": 0.017, "O": 0.030},
    samples=2,
)
scan = microscope.compute(titanate)
scan.patterns.shape  # (1, 32, 32, 103, 103): thickness, y, x, ky and kx

options = {"pixel": 0.1, "blur": 0.3}
images = [scan.image("HAADF", **options), scan.image("ABF", **options),
          scan.phase("quarters", **options)]  # fmt: skip
row, on = abs(scan.y - 2 * a).argmin(), abs(scan.x - 2 * a).argmin()
beside = abs(scan.x - 2.25 * a).argmin()

with plot.style():
    fig, axes = plot.figure("double", 42, ncols=5)
    for ax, image in zip(axes, images):
        ax.imshow(image.intensity, cmap="gray", origin="lower")
    for ax, column in zip(axes[3:], (on, beside)):
        ax.imshow(scan.patterns[0, row, column] ** 0.5, cmap="gray", origin="lower")
    for ax, title in zip(axes, ("HAADF", "ABF", "iDPC", "on Sr", "beside Sr")):
        ax.set(xticks=[], yticks=[], title=title)
    plot.save(fig, "images/scanning-microscopy-phase", formats=("png",))
```

![Three images of strontium titanate and two diffraction patterns](images/scanning-microscopy-phase.png)

*Strontium titanate along [001] at 200 kV, 39 Å thick; the images are two unit cells wide. HAADF
shows the columns of strontium (bright) and of titanium (gray), but not those of oxygen. In the
phase from four segments (iDPC) the columns of oxygen appear between them, and weakly also in ABF. Right: the
diffraction patterns of a probe on a column of strontium and of one beside it, out to 50 mrad, with
the square root of the intensity.*

For a thin sample, the phase is the projected potential times the interaction constant $\sigma$,
blurred by the probe. In thick samples this no longer holds, and the contrast can even change its
sign, so compare images of the same thickness.

`patterns` is the largest angle in mrad to keep. The points of a pattern are the waves of the
`window`. The patterns take much memory: in this example, 11 million numbers for four unit cells.
Therefore use a small `region`, or a larger `step`.

## Where the probe goes

By default the scan covers the whole box, which repeats. `region` is the smallest x and y and the
largest ones, in Å from the corner of the box. An image of a region is continued at its edges by its
mirror image, which matters only within about 1 Å of the edges, and more for the phase.

The points are $1/4k_a$ apart or a little closer, where $k_a$ is the largest wave that passes the
aperture. An image has no waves beyond $2k_a$, so these points contain everything. For the
first example this is 0.31 Å. A larger `step` saves time, but then `image` returns only the points
themselves.

Each probe sees only the part of the sample around it, a square of width `window`. The default is at
least 25 Å, and more if the probe spreads widely because of its focus, its aberrations or a thick
sample. With it, the signals differed by about 1 % or less from those of the full sample in gold and
copper up to 200 Å thick, also for a defocus of several hundred ångströms. The sample may be as large as you like, because the time depends on the number of points and not on the
size of the box.

To cut a sample out of a larger system or to look along another direction, use `specimen`, as
described for [transmission electron microscopy](electron-microscopy.md#a-sample-for-the-beam).

## Thermal motion

High-angle scattering comes to a large part from the vibrations of the atoms, so an HAADF image
always needs them. Give `compute` the frames of a simulation, or `vibrations`, the mean square
displacements in Å², together with `samples`, as described for
[transmission electron microscopy](electron-microscopy.md#thermal-motion). A thick sample averages
over many atoms in every column, so a few samples are often enough.

## Parameters

`ScanningMicroscopy(lens, detectors, voltage=200.0, *, region=None, step=None, patterns=None, window=None, zone_axis=(0, 0, 1), k_max=None, slice_thickness=1.0, tilt=(0, 0), depths=None, vibrations=None, samples=1, seed=0, bonding=None, device="cpu", precision="mixed")`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `lens` | Lens | | | the [lens](electron-microscopy.md#the-lens) that forms the probe. Its `aperture` is the semi-angle of convergence, `defocus` is the depth of the focus below the entrance surface, and `focal_spread` is included. `angular_spread` must be 0 |
| `detectors` | dict | | mrad | a name for each detector, with its two angles or a `Detector(inner, outer, segments=1, rotation=0.0)` |
| `voltage` | float64 | 200.0 | kV | the accelerating voltage |
| `region` | tuple of float64 | None | Å | the area to scan: the smallest x and y, then the largest. None is the whole box |
| `step` | float64 | None | Å | the largest distance between the points. None is as far as possible without loss |
| `patterns` | float64 | None | mrad | the largest angle of the diffraction patterns to keep. None keeps none |
| `window` | float64 | None | Å | the width of the part of the sample that a probe sees. None is chosen from the lens and the thickness |
| `k_max` | float64 | None | 1/Å | the largest wave across the beam that is computed, as 1/d. None is 5 1/Å, or 1.2 times the widest angle of the detectors if that is more |

`rotation` is the angle in degrees from x to the middle of the first segment. `zone_axis`,
`slice_thickness`, `tilt`, `depths`, `vibrations`, `samples`, `seed`, `bonding`, `device` and `precision` are
those of [`TransmissionMicroscopy`](electron-microscopy.md#parameters).

`compute(system, *, progress=None, cancel=None)` accepts one system or several frames, with an
`element` column. `progress` is called with the number of probes done and the number of all probes.

**Accuracy.** A detector counts too few electrons if `k_max` ends close to its outer angle: for gold,
a detector from 80 to 125 mrad counts 13 % too few with `k_max` at 125 mrad, and less than 1 % too
few with the default. An explicit `k_max` may be smaller than the default, but not smaller than the
angle of a detector. In a perfect crystal without vibrations, the planes should coincide with the
layers of atoms, so set `slice_thickness` to the distance between the layers: for copper, planes 1 Å
apart change the HAADF signal by 8 %. With vibrations the difference is about 2 % or less.

**Cost.** The time is proportional to the number of points, to the area of the window, to `k_max`
squared, and to the number of planes. An aperture that is twice as large needs four times as many
points. When the window is as wide as the whole sample, every probe is a sum of the same few plane
waves, and only these go through the sample, once for all points and for all foci of the
`focal_spread`. This gives the same signals several times faster. It is used by itself if the plane
waves are fewer than the points and fit into the memory. A periodic cell of a crystal 20 to 30 Å
wide is therefore a good sample.

## Results

`compute` returns a `Scan`:

| Attribute | Type | Meaning |
|---|---|---|
| `signals` | dict of (D, Y, X) float64 | for each detector, the share of the electrons for each thickness and point; (D, S, Y, X) for a detector with S segments |
| `center_of_mass` | (D, 2, Y, X) float64 | the mean wave of the electrons along x and y in 1/Å as 1/d; times $\lambda$, the mean angle |
| `x`, `y` | (X,) and (Y,) float64 | the points of the probe in Å from the corner of the box |
| `size` | (2,) float64 | the width and height of the area scanned in Å |
| `thickness` | (D,) float64 | the thicknesses in Å |
| `axes` | (2, 3) float64 | the directions of x and y in the system |
| `patterns` | (D, Y, X, Q, P) float32, or None | the share of the electrons in each wave of the diffraction pattern at each point |
| `kx`, `ky` | (P,) and (Q,) float64, or None | the waves of the patterns in 1/Å as 1/d |
| `detectors` | dict | the detectors by name |
| `aperture`, `wavelength` | float64 | the largest wave of the probe in 1/Å, and the wavelength in Å |

`scan.image(detector, *, depth=-1, pixel=None, blur=0.0, dose=None, seed=0)` and
`scan.phase(detector=None, *, depth=-1, pixel=None, blur=0.0)` return a
[`Micrograph`](electron-microscopy.md#results):

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `detector` | str | | | the name of a detector, whose segments `image` adds; for `phase`, of one with at least three segments, or None for the center of mass |
| `depth` | int32 | -1 | | which of the thicknesses; the last is the thickest |
| `pixel` | float64 | None | Å | the largest size of a pixel. None returns the points of the scan |
| `blur` | float64 | 0.0 | Å | the standard deviation of the size of the source and of the movement of the sample |
| `dose` | float64 | None | 1/Å² | the electrons per area, for the noise of counting them. None is no noise |
| `seed` | int64 | 0 | | the seed of the noise |

## Errors

`InvalidParameter` is raised

- when the lens has no aperture or an `angular_spread`;
- when a detector, the patterns or the aperture reach beyond an explicit `k_max`;
- when `region` lies outside the box or `step`, `window` or `patterns` is not positive;
- when `pixel` or `blur` is given for a scan with a `step` too large to compute the values between
  its points;
- when `phase` is asked for a detector that has fewer than three segments or does not contain the
  edge of the probe;
- in the cases listed for [transmission electron microscopy](electron-microscopy.md#errors).

`MissingProperty` is raised when a system has no `element` column.

## Definition

The wave of a probe at $\mathbf r_0$ on the entrance surface is

$$
\psi(\mathbf r) \propto \sum_{k<k_a} e^{-i\chi(\mathbf k)}\,
e^{2\pi i\mathbf k\cdot(\mathbf r-\mathbf r_0)},
$$

with the phase $\chi$ of the lens. It goes through the sample as described for
[transmission electron microscopy](electron-microscopy.md#definition), and
$|\psi(\mathbf k)|^2$ behind it is the diffraction pattern. A detector sums the pattern over its
angles $\lambda k$. The center of mass is $\langle\mathbf k\rangle = \sum\mathbf k|\psi(\mathbf
k)|^2/\sum|\psi(\mathbf k)|^2$, and the phase $\varphi$ solves, in
the sense of least squares and through its Fourier series,

$$
\nabla\varphi = 2\pi\langle\mathbf k\rangle .
$$

With $n$ segments in the directions
$\mathbf u_s$ and their signals $I_s$, the center of mass is replaced by

$$
\langle\mathbf k\rangle \approx \frac{\pi k_a}{n\sin(\pi/n)}\sum_s I_s\,\mathbf u_s ,
$$

which holds for a disk that moves as a whole ([Lazić, Bosch and Lazar
(2016)](../reference/references.md#lazic2016)).

The signals of a probe are the same as those of `ConvergentBeamDiffraction` at its position. They
were compared with the weak-phase theory of thin samples, with the Rutherford-like scattering of
single atoms, and with abTEM.

!!! quote "Please cite"
    [Lobato et al. (2026)](../reference/references.md#lobato2026) for the scattering factors, [Cowley and Moodie (1957)](../reference/references.md#cowley1957) for the method, and [Lazić, Bosch and Lazar (2016)](../reference/references.md#lazic2016) for the phase from the deflection of the probe.

## See also

- [Transmission electron microscopy](electron-microscopy.md) computes HRTEM images and diffraction
  patterns, and describes the lens and the sample.
- [Atomic vibrations](atomic-vibrations.md) measures the mean square displacements of a simulation.
- [Polycrystals](../structures/build/polycrystals.md) and
  [dislocations](../structures/build/dislocations.md) build samples.
