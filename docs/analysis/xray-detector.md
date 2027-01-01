# X-ray detector images

An X-ray beam passes through a sample, and a flat detector behind or beside it records the scattered
photons as a picture. A single crystal produces spots, a powder produces rings, and stacking faults,
strain or a small crystal size change their place and shape. At free-electron lasers and synchrotrons
such pictures are taken of samples while they are shocked, heated or melted.

`DetectorDiffraction` computes this picture from the positions of the atoms, so that you can compare a
simulation with the measurement itself. It adds the waves that all atoms scatter into each pixel, and
averages the intensity over the area of the pixel and over the energies and directions of the beam.
You do not need to know the crystal structure or its orientation. If you only need the intensity of a
powder against the angle, [powder diffraction](powder-diffraction.md) is faster.

The example shows what a picture tells about a deformed crystal. A beam with photons of 10 to 30 keV
passes through a small crystal of copper, which is at rest, compressed by 8 % along [111], or contains
random stacking faults:

```python
import numpy as np
from mdapy import Box
from mdapy.analysis.xray import DetectorDiffraction, FlatDetector, XrayBeam
from mdapy.build import build_crystal
from mdapy.visualization import plot

axes = [(1, 1, -2), (1, 1, 1), (-1, 1, 0)]
crystal = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=axes, repeat=(20, 18, 24)
)
x = crystal["positions"]

squeeze = np.diag([1, 0.92, 1])
box = Box(crystal.box.matrix @ squeeze)
compressed = crystal.with_box(box).with_columns(positions=x @ squeeze)

# each (111) plane is a fault with a probability of 0.1: it and all above it move
plane = np.rint(x[:, 1] / (3.615 / 3**0.5)).astype(int)
faults = np.cumsum(np.random.default_rng(1).random(plane.max() + 1) < 0.1)
moved = x + np.outer(faults[plane], [3.615 / 6**0.5, 0, 0])
faulted = crystal.with_columns(positions=moved)

beam = XrayBeam(spectrum=([10, 30], [1, 1]))  # keV, as many photons at each energy
detector = FlatDetector(60, 0.625, (160, 160))  # mm behind the sample, mm, pixels
laue = DetectorDiffraction(beam, detector, tolerance=0.03)
samples = {"at rest": crystal, "compressed": compressed, "with faults": faulted}

with plot.style():
    fig, panels = plot.figure("double", 62, ncols=3)
    for ax, (name, sample) in zip(panels, samples.items()):
        image = laue.compute(sample)
        ax.imshow(np.log10(image.intensity), cmap="gray_r", vmin=1.3, vmax=4.3,
                  origin="lower")  # fmt: skip
        ax.set(xticks=[], yticks=[], title=name)
        ax.spines[:].set_visible(True)
    plot.save(fig, "images/xray-detector-laue", formats=("png",))
```

![Laue pictures of copper at rest, compressed, and with stacking faults](images/xray-detector-laue.png)

*Laue pictures of a copper crystal of 89 × 113 × 61 Å on a detector of 100 mm, on a logarithmic scale
over three decades. The beam comes along [-110], and [111] points up. Each spot is a reflection that
takes the energy it needs from the beam. The compression moves the spots, and one can read the strain
from the distances. The stacking faults leave some spots as they are and connect the others by streaks,
which run along [111] in reciprocal space and appear curved on the detector. Only the reflections with
$h+k+l$ not divisible by 3 notice the displacement of the planes.*

## Powders and strain { #powders-and-strain }

A powder contains crystals of all orientations. Give `compute` many systems, here one small crystal in
240 random orientations, and it returns the average of their pictures. The second powder is compressed
by 5 % along x, which turns the rings into ellipses:

```python
from mdapy import System
from mdapy.build import random_rotations

cube = build_crystal("fcc", 3.615, elements="Cu", repeat=(14, 14, 14))
place = cube["positions"] - cube["positions"].mean(axis=0)
place = place[np.linalg.norm(place, axis=1) < 24]  # a ball of 4900 atoms

beam = XrayBeam(energy=20, bandwidth=0.005)
detector = FlatDetector(60, 0.5, (120, 120))
powder = DetectorDiffraction(beam, detector)


def image_of(strain):
    turned = [place @ r.T * (1 + strain, 1, 1) for r in random_rotations(240, seed=2)]
    return powder.compute([System(x, elements="Cu") for x in turned])


with plot.style():
    fig, (left, right) = plot.figure("double", 75, ncols=2)
    for strain, color in ((0, "C0"), (-0.05, "C1")):
        image = image_of(strain)
        # the mean angle of the (111) ring in each direction about the beam; the
        # square gives little weight to the background
        ring = (image.two_theta > 15.5) & (image.two_theta < 18.8)
        weight = image.intensity[ring] ** 2
        bins = np.arange(-180, 181, 15)
        total, _ = np.histogram(image.azimuth[ring], bins, weights=weight)
        angle, _ = np.histogram(
            image.azimuth[ring], bins, weights=weight * image.two_theta[ring]
        )
        right.plot(bins[:-1] + 7.5, angle / total, "o", color=color,
                   label=f"strain {strain}")  # fmt: skip
        # where the strained planes reflect: |(1 + strain) q_x, q_y, q_z| = 2π / d
        phi = np.radians(np.arange(-180, 181))
        sine = at_rest = beam.wavelength / (2 * 3.615 / 3**0.5)
        for _ in range(20):
            across = ((1 + strain) * np.cos(phi)) ** 2 + np.sin(phi) ** 2
            sine = at_rest / np.sqrt((1 - sine**2) * across + sine**2)
        right.plot(np.degrees(phi), 2 * np.degrees(np.arcsin(sine)), color=color)
    left.imshow(image.intensity, cmap="gray_r", vmax=2e4, origin="lower")
    left.spines[:].set_visible(True)
    left.set(xticks=[], yticks=[], title="strain -0.05")
    right.set(xlabel="Azimuth (degrees)", ylabel="2θ of the (111) ring (degrees)")
    right.legend()
    plot.save(fig, "images/xray-detector-powder", formats=("png",))
```

![Powder rings of compressed copper, and the angle of the first ring against the azimuth](images/xray-detector-powder.png)

*Left: the rings of a powder of small copper crystals, compressed by 5 % along the horizontal. Right:
the angle of the first ring, (111), in each direction about the beam. The points come from the
pictures, and the lines from the strain and Bragg's law. The rings consist of spots, because 240
crystals are few for a powder.*

A polycrystal from [`build_polycrystal`](../structures/build/polycrystals.md) or from a simulation needs
no rotations. With a few dozen grains its rings are spotty, as they are in an experiment whose beam
meets few grains.

## The beam and the detector { #the-beam-and-the-detector }

**Directions.** Look from the sample along the beam, with `up` of the beam upwards. Then x points to
the right and y up. Without `tilt` and `rotation`, the detector stands across the beam, its columns
run along x and its rows along y. The picture is indexed as [row, column], and pixel (0, 0) is at the
lower left, at the smallest x and y. Show it with `origin="lower"`. The pictures of many
instruments are stored from the top or as seen from behind the detector, so compare the sense of both
axes before you compare the spots.

**Pixels.** Coordinates in pixels are coordinates of centers: pixel (0, 0) covers -0.5 to 0.5.
`center` is the column and row of the point of the detector that is nearest to the sample. This point
is where the beam meets a detector without tilt. It is often called the point of normal incidence,
and calibration programs report it in different units and from different corners.

**Tilt.** `distance` is the perpendicular distance of the plane. `rotation` turns the detector in its
plane from x towards y, and then `tilt` moves it about the sample, first up and then to the right. A
detector beside the sample has `tilt=(0, 90)`, and one that looks back toward the source
`tilt=(0, 180)`.

**Band.** `bandwidth` is the relative full width at half maximum of a Gaussian spectrum: about 1e-4
behind a monochromator, 1e-3 to 5e-3 for a free-electron laser and a few percent for a pink beam. Give
a measured spectrum as `spectrum`, or a wide one for Laue pictures. In the sample the waves of
different energies do not interfere.

To see where the detector looks before you compute anything, use `detector.angles(beam)`. It returns
q, 2θ, the azimuth and the solid angle of each pixel.

## The edges of the sample { #the-edges-of-the-sample }

All atoms of the system are in the beam once, and nothing is repeated beyond the box. The box of a
periodic simulation therefore ends at two flat faces. Real samples do not end there, but a plain sum
over the atoms sees these faces and produces a cross of streaks through every spot.

For this reason the weight of an atom rises smoothly from zero at the faces of a periodic direction to
its full value in the middle. This is the `taper`. It changes the picture in the following way:

- The streaks of the faces disappear.
- The spots are wider, as of a smaller crystal: by a factor of 1.6 in each direction with the default
  `taper=1`.
- The peaks are lower, by a factor of 0.67 for each periodic direction, 0.30 for three.
- The integrated intensity of a spot stays the same, because the sum is divided by the sum of the
  squared weights instead of the number of atoms. The intensity of a glass or of thermal motion
  between the spots stays the same too.

With `taper=0` every atom has the same weight, and the picture is the plain sum. Free surfaces are real
and are never weighted: make the box non-periodic in the directions in which your sample ends.

```python
plain = DetectorDiffraction(beam, detector, taper=0)
```

## Photons { #photons }

`intensity` is the intensity in electrons² per atom. `photons` converts it into the number of photons
that each pixel counts for a beam of a given `fluence`, in photons per Å² at the sample. For a sample
that is larger than your simulation, give its number of atoms in the beam as `atoms`, and with a `seed`
the numbers are random counts:

```python
# 1e12 photons on a spot of 20 µm, and a foil of copper 5 µm thick
area = np.pi * (1e5) ** 2  # Å²
counts = image.photons(1e12 / area, atoms=area * 5e4 * 4 / 3.615**3, seed=1)
```

This assumes that all parts of the sample scatter as the simulated one and that the photons are not
absorbed.

## What is left out { #what-is-left-out }

Every photon is scattered once by atoms whose scattering is that of free neutral atoms. The picture
does not contain

- absorption in the sample and the air, and the response of the detector;
- extinction and multiple scattering, which matter for perfect crystals larger than about a
  micrometer;
- Compton scattering, which adds a smooth background, strongest for light elements at large angles;
- a beam stop: the pixels around the direct beam show the coherent scattering of the whole sample,
  which depends on its shape;
- a change of the anomalous terms f′ and f″ over the band of the beam.

## Parameters { #parameters }

`DetectorDiffraction(beam, detector, *, taper=1.0, anomalous=None, weights=None, tolerance=0.01, method="auto", device="cpu", precision="mixed")`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `beam` | XrayBeam | | | the beam |
| `detector` | FlatDetector | | | the detector |
| `taper` | float64 | 1.0 | | the part of the sample, from 0 to 1, over which the weight of the atoms rises at the two faces of a periodic direction together, as described [above](#the-edges-of-the-sample). 0 is the plain sum |
| `anomalous` | dict of str to tuple of float64 | None | electrons | the terms f′ and f″ of some elements at the energy of the beam, which are added to the form factor as f + f′ + i f″ |
| `weights` | dict of str to float64 | None | electrons | numbers that replace the form factors of some elements |
| `tolerance` | float64 | 0.01 | | the error of the averages over the pixel, the band and the divergence, from 1e-6 to 0.1, as described [below](#accuracy) |
| `method` | str | "auto" | | `"direct"` adds the atoms at each wave vector, `"transform"` uses a non-uniform fast Fourier transform. `"auto"` is direct for small samples |
| `device`, `precision` | str | "cpu", "mixed" | | `device="cuda"` computes on a [GPU](../simulation/gpu.md), in single precision with `"mixed"`. The processor always uses double precision |

`compute(system, *, progress=None, cancel=None)` accepts one system or several frames with the same
number of atoms, and returns the mean of their pictures. Each needs an `element` column. `progress` and
`cancel` are those of [every analysis](index.md#parameters).

`XrayBeam(energy=None, *, wavelength=None, bandwidth=0.0, spectrum=None, divergence=0.0, direction=(0, 0, 1), up=None, polarization="unpolarized", polarization_angle=0.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `energy` | float64 | None | keV | the energy of the photons, the middle of the band. Give one of `energy`, `wavelength` and `spectrum` |
| `wavelength` | float64 | None | Å | the wavelength instead of the energy |
| `bandwidth` | float64 | 0.0 | | the full width at half maximum of a Gaussian band divided by its middle, at most 0.36 |
| `spectrum` | two arrays | None | keV | energies and the relative number of photons per energy, linear between them |
| `divergence` | float64 or tuple | 0.0 | mrad | the full width at half maximum of the directions of the beam, one for both axes or those along x and y |
| `direction` | tuple of float64 | (0, 0, 1) | | the direction in which the beam travels, in the coordinates of the system |
| `up` | tuple of float64 | None | | a direction that is up for the detector. None is y, or z for a beam along y |
| `polarization` | str or None | "unpolarized" | | `"unpolarized"`, `"circular"`, `"linear"`, or None for no polarization factor |
| `polarization_angle` | float64 | 0.0 | degrees | the angle of a linear polarization from x towards y. At synchrotrons the polarization is horizontal |

`FlatDetector(distance, pixel, shape, *, center=None, tilt=(0.0, 0.0), rotation=0.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `distance` | float64 | | mm | the perpendicular distance from the sample to the plane of the detector |
| `pixel` | float64 or tuple | | mm | the size of a pixel, one for both axes or those along x and y |
| `shape` | tuple of int32 | | pixels | the numbers of rows and columns |
| `center` | tuple of float64 | None | pixels | the column and row of the point nearest to the sample. None is the middle |
| `tilt` | tuple of float64 | (0, 0) | degrees | the angles by which the detector is turned about the sample, up and then to the right |
| `rotation` | float64 | 0.0 | degrees | the angle by which it is turned in its plane before that, from x towards y |

### Accuracy { #accuracy }

A large crystal has sharp spots, often much smaller than a pixel, so the average over a pixel needs many
points. MDAPY chooses their number from the size of the sample so that the interference of any two
atoms of the sample is averaged to within `tolerance`. The error of the whole picture with the default
0.01 was below 1 % in the root mean square. Single dim pixels between the spots can be wrong by about 5 %,
because there the waves of all atoms nearly cancel. Take a smaller `tolerance` if you need those pixels.

The number of points grows with the size of the sample, the size of the pixels, the band and the
divergence. `nodes` of the result lists them. If a pixel would need more than 20,000, `compute` raises an
error instead of running for hours.

**Cost.** The time grows with the number of atoms and with the number of pixels times the points in each.
A picture of 1024 × 1024 pixels at 10 keV with a band of 0.3 % took 1.9 s for a million atoms of copper on
a V100 GPU and 10 s for ten million, with 0.3 and 0.5 GB of GPU memory. Most of this time is spent on the
processor, which prepares the atoms.

## Results { #results }

`compute` returns a `DetectorImage`:

| Attribute | Type | Meaning |
|---|---|---|
| `intensity` | (Y, X) float64 | the intensity of each pixel in electrons² per atom, with the polarization factor |
| `x`, `y` | (X,) and (Y,) float64 | the centers of the columns and rows in mm from the point nearest to the sample |
| `q` | (Y, X) float64 | the wave number of the scattering at the mean energy, $4\pi\sin\theta/\lambda$ in 1/Å |
| `two_theta`, `azimuth` | (Y, X) float64 | the angle from the beam, and the angle about it from x towards y, in degrees |
| `solid_angle` | (Y, X) float64 | the solid angle of each pixel in steradians |
| `atoms` | int64 | the number of atoms |
| `method` | str | `"direct"` or `"transform"` |
| `nodes` | dict of str to int64 | the number of points of the average over `"pixel_x"`, `"pixel_y"`, `"band"`, `"divergence_x"` and `"divergence_y"` |

| Method | Returns |
|---|---|
| `photons(fluence, *, atoms=None, seed=None)` | the photons in each pixel, (Y, X) float64. `fluence` is in photons per Å², `atoms` the number of atoms in the beam, and `seed` makes random counts |
| `profile(bins=500, two_theta=None)` | the centers of bins of 2θ and the mean intensity in each, by solid angle. NaN where there is no pixel |
| `ring(two_theta, bins=360)` | the centers of bins of the azimuth from -180 to 180 degrees and the mean intensity of the ring between two values of 2θ |

`FlatDetector.angles(beam)` returns a `DetectorAngles` with `q`, `two_theta`, `azimuth` and
`solid_angle` as above.

The profile of a powder is similar to that of [`PowderDiffraction`](powder-diffraction.md), but not
the same number. Here the intensity is a mean over the detector, so the Lorentz factor comes from the
geometry itself, and the polarization factor is $(1+\cos^2 2\theta)/2$ instead of $1+\cos^2 2\theta$.

## Errors { #errors }

`InvalidParameter` is raised

- when a parameter of the beam, the detector or the picture is out of its range, or `energy`,
  `wavelength` and `spectrum` are not given exactly once;
- when an element has both a weight and anomalous terms, or has no form factor;
- when the detector sees wave vectors beyond the form factors, $\sin\theta/\lambda > 6$ 1/Å;
- when the frames have different numbers of atoms, or a system has no atoms;
- when the sample needs more than 20,000 points for a pixel;
- when there is no GPU for `device="cuda"`.

`MissingProperty` is raised when a system has no `element` column, and `MemoryError` when the GPU has
too little memory for the atoms.

## Definition { #definition }

A photon of wave number $k = 2\pi/\lambda$ that travels along $\mathbf e$ and is scattered towards
$\mathbf n$ changes its wave vector by $\mathbf q = k(\mathbf n-\mathbf e)$. The intensity of a pixel is

$$
I = \Bigg\langle \frac{P}{\sum_j g_j^2}\,\Big|\sum_j g_j\left[f_j(q)+f'_j-i f''_j\right]
e^{-i\mathbf q\cdot\mathbf r_j}\Big|^2 \Bigg\rangle ,
$$

where the average is over the solid angle of the pixel, the spectrum and the directions of the beam.
$f_j$ is the form factor of a neutral atom ([Waasmaier and Kirfel
(1995)](../reference/references.md#waasmaier1995)), and $f'$ and $f''$ are the `anomalous` terms. With
the opposite sign of the phase, which crystallographers use, the same intensity has $+if''$.

The weight $g_j$ is a product over the periodic directions. With the fractional coordinate $u$ and the
distance $a=\min(u, 1-u)$ from the closer face, it is

$$
g(u) = \tfrac12 - \tfrac12\cos\!\left(\pi\,\min\!\left[1, \frac{2a}{\text{taper}}\right]\right).
$$

The polarization factor $P$ is $(1+\cos^2 2\theta)/2$ for an unpolarized or circular beam and
$1-(\mathbf n\cdot\boldsymbol\epsilon)^2$ for a linear one with the electric field along
$\boldsymbol\epsilon$. A pixel of solid angle $\Delta\Omega$ counts
$\Phi N r_e^2\,\Delta\Omega\,I$ photons for the fluence $\Phi$, where $r_e$ is the classical radius of
the electron and $N$ the number of atoms.

The rings of a strained powder in the example follow from the condition that the reciprocal vectors
of the strained crystal lie on the Ewald sphere, as [Higginbotham and McGonegle
(2014)](../reference/references.md#higginbotham2014) derive for any deformation.

!!! quote "Please cite"
    [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) for the form factors, and [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019) for the non-uniform transform. With anomalous terms, also the tables that they come from, such as [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993).

## See also { #see-also }

- [Powder diffraction](powder-diffraction.md) computes the pattern of a powder without a detector.
- [Diffuse scattering](diffuse-scattering.md) computes the intensity around a point of reciprocal space.
- [Shock compression](../simulation/shock.md) produces samples for such pictures.
- [Diffraction contrast](diffraction-contrast.md) shows the same defects in an electron microscope.
