# Transmission electron microscopy

A transmission electron microscope sends a beam of fast electrons through a thin sample and
magnifies the wave that leaves it. The image shows columns of atoms, so it is often the most direct
way to compare a simulated grain boundary, dislocation, precipitate or stacking fault with an
experiment. However, an image is not a map of the atoms. The electrons scatter many times on their
way through the sample, and the lens turns the phase of their wave into contrast that depends on the
focus and on the thickness.

`TransmissionMicroscopy` computes this wave from the positions of the atoms by the multislice method.
From the wave you then get high-resolution images (HRTEM) through a `Lens`, and diffraction patterns
that include multiple scattering. `ConvergentBeamDiffraction` computes the pattern of a beam that is
focused on one point of the sample (CBED). All of these run on the processor and on
[NVIDIA and AMD GPUs](../simulation/gpu.md).

The example builds a tilt grain boundary in copper, relaxes it, and computes how it looks in an
aberration-corrected microscope for samples of four thicknesses:

```python
import numpy as np
from mdapy.analysis.microscopy import Lens, TransmissionMicroscopy, specimen
from mdapy.build import GrainBoundary, build_bicrystal, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import plot

copper = build_crystal("fcc", 3.615, elements="Cu")
boundary = GrainBoundary((0, 0, 1), 5, (3, 1, 0))
bicrystal = build_bicrystal(copper, boundary, thickness=30)
bicrystal = minimize(bicrystal, EAM.zhou(["Cu"])).system

# a block of 45 x 45 x 100 Å around the boundary, the tilt axis x of the
# bicrystal along the beam
grain, z = bicrystal["grain"], bicrystal["positions"][:, 2]
middle = (z[grain == 0].max() + z[grain == 1].min()) / 2
sample = specimen(bicrystal, (1, 0, 0), (45, 45, 100), center=(0, 0, middle))

microscope = TransmissionMicroscopy(300, depths=[25, 50, 75, 100], vibrations=0.02)
wave = microscope.compute(sample)
lens = Lens(
    defocus=-60, spherical=-1.5e5, aperture=28, focal_spread=30, angular_spread=0.1
)
images = [wave.image(lens, depth=i, pixel=0.2, blur=0.25) for i in range(4)]
images[0].intensity.shape  # (225, 225), rows along y and columns along x
images[0].x[:3]  # the centers of the first pixels, 0.1, 0.3 and 0.5 Å

with plot.style():
    fig, axes = plot.figure("double", 50, ncols=4)
    for ax, image in zip(axes, images):
        ax.imshow(image.intensity, cmap="gray", origin="lower", extent=(0, 45, 0, 45))
        # the block has edges, which disturb the image near them
        ax.set(xlim=(5, 40), ylim=(5, 40), xticks=[], yticks=[],
               title=f"{image.thickness:.0f} Å")  # fmt: skip
    plot.save(fig, "images/electron-microscopy", formats=("png",))
```

![Images of a grain boundary in copper for four thicknesses](images/electron-microscopy.png)

*Computed HRTEM images of the Σ5 (310)[001] grain boundary of copper at 300 kV, seen along the tilt
axis, for samples 25 to 98 Å thick. The width of each image is 35 Å. In the thinnest sample every
bright dot is a column of atoms, and the kite-shaped units of the boundary are easy to see. As the
sample grows thicker, the contrast between the columns changes although the atoms are at the same
places, and at 98 Å the image has lost its simple relation to the structure.*

One run was enough for all four thicknesses, because `depths` keeps the wave at each of them.
Another lens also needs no new run: call `wave.image` again. This makes it cheap to compute a table
of images over focus and thickness, which is the usual way to find the conditions of an experimental
image.

## A sample for the beam { #a-sample-for-the-beam }

The beam runs opposite to `zone_axis`, the direction from the sample toward the source, as in
[electron diffraction](electron-diffraction.md). Across the beam, the sample repeats with its box.
For this, two box vectors must be perpendicular to the beam and to each other, as in the orthogonal
boxes of most simulations. The third vector may have any direction. An image has x to the right and
y upward, and the result contains both directions in `axes`.

For any other direction, `specimen(system, zone_axis, size, center=None)` cuts a block out of the
system and turns it, so that `zone_axis` becomes z. It repeats a periodic system as far as the block
needs. The atoms do not match at the edges of the block. Therefore, make the block about 10 Å wider
than the part that you want to look at, and more for thick samples or a strongly defocused image.

Along the beam, the sample is the box when the system is periodic in that direction, and what the
atoms extend over when it is not. Every element from H to Og is possible.

## The lens

A `Lens` describes the microscope:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `defocus` | float64 or `"scherzer"` | 0.0 | Å | the distance of the focus before the exit surface; positive values are underfocus. `"scherzer"` is $1.2\sqrt{C_S\lambda}$ |
| `spherical` | float64 | 0.0 | Å | the spherical aberration $C_S$; 1 mm is 10⁷ Å |
| `aperture` | float64 | None | mrad | the semi-angle of the objective aperture, or of the convergence of a probe. None is no aperture |
| `focal_spread` | float64 | 0.0 | Å | the standard deviation of the focus, from the energy spread of the electrons and the noise of the supplies |
| `angular_spread` | float64 | 0.0 | mrad | the standard deviation of the angle of the illumination along each direction |
| `aberrations` | dict | {} | Å, degrees | other aberrations $C_{nm}$ with n up to 5, each a coefficient and an angle, such as `{"C12": (20, 45)}` for astigmatism, `"C21"` for coma, `"C23"` for threefold astigmatism and `"C50"` for the spherical aberration of fifth order |

With the two spreads, the illumination is partially coherent. MDAPY sums the images over the focus
and the angle, so the result is exact also for thick samples, where an envelope function is not. For
a large aperture and strong aberrations this may take thousands of images.

`lens.contrast_transfer(k, voltage)` returns the contrast transfer function, which tells you how
strongly and with which sign a weak phase of the sample at the wave k appears in the image.
`lens.phase(kx, ky, voltage)` returns the phase shift $\chi$ of the aberrations. Here and in all
results, waves are 1/d in 1/Å, without the factor 2π, as in `ElectronDiffraction`.

`wave.image` has these parameters:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `lens` | Lens | | | the objective lens |
| `depth` | int32 | -1 | | which of the thicknesses; the last is the thickest |
| `pixel` | float64 | None | Å | the largest size of a pixel. Each pixel then has the mean intensity over its area. None returns the intensity at points as fine as the image needs |
| `blur` | float64 | 0.0 | Å | the standard deviation of the movement of the sample during the exposure |
| `dose` | float64 | None | 1/Å² | the electrons per area, for the noise of counting them. None is no noise |
| `seed` | int64 | 0 | | the seed of the noise |

## Diffraction with multiple scattering

`wave.diffraction()` returns the pattern of the same wave. In contrast to the kinematic pattern of
[`ElectronDiffraction`](electron-diffraction.md), it shows how electrons are exchanged between the
beams, so the intensities depend on the thickness. In a convergent beam, each spot becomes a disk
whose inner pattern is sensitive to the thickness, the tilt and the symmetry of the crystal:

```python
from mdapy.analysis.microscopy import ConvergentBeamDiffraction

gold = build_crystal("fcc", 4.08, elements="Au", repeat=(1, 1, 100))
depths = np.arange(0, 401, 4.08)
beams = TransmissionMicroscopy(300, depths=depths).compute(gold).diffraction()
beams.intensity.shape  # (99, 41, 41): thickness, ky and kx
middle = len(beams.kx) // 2  # the direct beam

silicon = build_crystal("diamond", 5.431, elements="Si")
# along [111]; the width of the block sets the distance of the points of the pattern
block = specimen(silicon, (1, 1, 1), (53.77, 53.21, 300))
probe = Lens(aperture=5.5)
still = ConvergentBeamDiffraction(probe, 200, k_max=2.0).compute(block)
moving = ConvergentBeamDiffraction(
    probe, 200, k_max=2.0, vibrations=0.018, samples=4
).compute(block)

with plot.style():
    fig, axes = plot.figure("double", 58, ncols=3)
    ax = axes[0]
    for h, k, label in ((0, 0, "000"), (2, 0, "200"), (2, 2, "220"), (4, 0, "400")):
        beam = beams.intensity[:, middle + k, middle + h]
        ax.plot(beams.thickness / 10, beam, label=label)
    ax.set(xlabel="Thickness (nm)", ylabel="Share of the electrons", yscale="log",
           ylim=(1e-4, 1.5))  # fmt: skip
    ax.legend(ncols=2, loc=(0.3, 0.66))
    for ax, pattern, title in zip(axes[1:], (still, moving), ("still", "vibrating")):
        level = np.log10(pattern.intensity[0] / pattern.intensity[0].max() + 1e-9)
        ax.imshow(
            level, cmap="gray", origin="lower", vmin=-4.5, vmax=0, extent=(-2, 2, -2, 2)
        )
        ax.set(xticks=[], yticks=[], title=title)
    plot.save(fig, "images/electron-microscopy-diffraction", formats=("png",))
```

![Beams of gold over the thickness, and convergent beam patterns of silicon](images/electron-microscopy-diffraction.png)

*Left: the share of the electrons in the direct beam and in one spot of three kinds in a gold
crystal along [001] at 300 kV. The electrons go back and forth between the beams. Middle and right:
convergent beam patterns of silicon along [111] at 200 kV for a thickness of 300 Å, out to 2 1/Å, on
a logarithmic scale. When the atoms vibrate as at room temperature, electrons are also scattered
between the disks.*

`ConvergentBeamDiffraction(lens, voltage=200, position=None, ...)` focuses the beam on `position`, the
x and y of a point in Å from the corner of the box, by default the middle. The `aperture` of the
lens is the semi-angle of convergence, and `defocus` is the depth of the focus below the entrance surface. The
probe is coherent, so the two spreads must be zero.

## Thermal motion { #thermal-motion }

At any temperature the atoms are not at their ideal places, which weakens the spots and scatters
electrons between them. There are two ways to include this:

- **Frames of a simulation.** Give `compute` a list or a trajectory of frames in one box, for
  example from a run in the NVT ensemble. Each frame scatters on its own and the intensities are
  averaged, because an electron passes the sample much faster than the atoms move. This includes
  correlated motion.
- **Random displacements.** `vibrations` is the mean square displacement $\langle u^2\rangle$ along
  the three axes together in Å²: one number, a dict with one number for each element, or an array
  with one for each atom, as [atomic vibrations](atomic-vibrations.md) measures them. `samples` is
  the number of random arrangements that are averaged.

Images and spots need few samples, and the weak intensity between the spots needs more.

## Parameters

`TransmissionMicroscopy(voltage=200.0, *, zone_axis=(0, 0, 1), k_max=5.0, slice_thickness=1.0, tilt=(0, 0), depths=None, vibrations=None, samples=1, seed=0, device="cpu", precision="mixed")`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `voltage` | float64 | 200.0 | kV | the accelerating voltage |
| `zone_axis` | tuple of float64 | (0, 0, 1) | | the Cartesian direction from the sample toward the source |
| `k_max` | float64 | 5.0 | 1/Å | the largest wave across the beam that is computed, as 1/d; it is scattered by the angle $\lambda k$, 125 mrad at 200 kV |
| `slice_thickness` | float64 | 1.0 | Å | the largest distance between the planes in which the potential of the atoms is gathered |
| `tilt` | tuple of float64 | (0, 0) | mrad | the angles between the beam and the zone axis along x and y, for a sample a little off the axis |
| `depths` | array_like | None | Å | the thicknesses at which the wave is kept, each at the nearest plane. None is the whole sample |
| `vibrations` | float64, dict or array_like | None | Å² | mean square displacements for random displacements; see [Thermal motion](#thermal-motion) |
| `samples` | int32 | 1 | | the number of random arrangements of each frame |
| `seed` | int64 | 0 | | the seed of the displacements |
| `device` | str | `"cpu"` | | `"cpu"` or `"cuda"`, a [GPU](../simulation/gpu.md) |
| `precision` | str | `"mixed"` | | `"mixed"` or `"double"` |

`ConvergentBeamDiffraction` has the same keywords. `compute(system, *, progress=None, cancel=None)` of
both accepts one system or several frames, with an `element` column.

**Accuracy.** For crystals of Al, Cu, Au and W up to 200 Å thick at 300 kV with thermal
displacements, the defaults of `k_max` and `slice_thickness` each change the share of the electrons
in a beam by at most 0.008. Heavy atoms that do not vibrate and lie in perfect columns are more
demanding, up to 0.03. When in doubt, compute once more with `k_max=8` and `slice_thickness=0.5`.
Electrons that are scattered beyond `k_max` leave the calculation, so the intensities sum to a
little less than 1. Mixed precision, which computes the waves in single precision, differs from
double precision by 1 × 10⁻⁵ in the same crystals.

**Cost.** The time is proportional to the area of the sample times `k_max` squared, and to the
number of planes. The number of atoms hardly matters.

## Results

`TransmissionMicroscopy.compute` returns an `ExitWave`:

| Attribute | Type | Meaning |
|---|---|---|
| `amplitudes` | (F, D, Y, X) complex64, or complex128 in double precision | the amplitude of each wave for each frame and thickness |
| `kx`, `ky` | (X,) and (Y,) float64 | the waves in 1/Å as 1/d; zero, in the middle, is the direct beam |
| `thickness` | (D,) float64 | the thicknesses in Å |
| `size` | (2,) float64 | the width and height of the sample in Å |
| `axes` | (2, 3) float64 | the directions of x and y in the system |
| `voltage`, `wavelength` | float64 | in kV and in Å |
| `device` | str | where `image` computes |

Its method `wave(frame=0, depth=-1)` returns the complex wave at points of the exit surface. `image`
returns a
`Micrograph` with these fields:

| Attribute | Type | Meaning |
|---|---|---|
| `intensity` | (Y, X) float64 | the intensity over that of the beam without a sample |
| `x`, `y` | (X,) and (Y,) float64 | the centers of the pixels in Å from the corner of the box |
| `axes` | (2, 3) float64 | the directions of x and y in the system |
| `thickness` | float64 | the thickness of the sample in Å |

`diffraction()` and `ConvergentBeamDiffraction.compute` return a `DiffractionPattern`:

| Attribute | Type | Meaning |
|---|---|---|
| `intensity` | (D, Y, X) float64 | the share of the electrons in each wave, for each thickness |
| `kx`, `ky` | (X,) and (Y,) float64 | the waves in 1/Å as 1/d |
| `thickness`, `axes`, `wavelength` | | as above |

The waves are those of the box. In a box of n unit cells along x, the spots of the crystal are at
every n-th column.

## Errors

`InvalidParameter` is raised

- when the box does not have two vectors that are perpendicular to the beam and to each other. Use
  `specimen` then;
- when the frames do not have the same box, or there are none;
- when a depth is larger than the box, or `k_max` is not below $1/\lambda$;
- when the lens for a convergent beam has no aperture, has a spread, or lets waves beyond `k_max`
  pass;
- when the spreads of a lens need more than 20 000 coherent images. A smaller aperture needs fewer;
- when a value is out of its range, or there is no GPU for `device="cuda"`.

`MissingProperty` is raised when a system has no `element` column.

## Definition

The atoms are independent: the potential of the sample is the sum of the potentials of neutral
atoms, from the relativistic electron scattering factors $f_e$ of [Lobato et al.
(2026)](../reference/references.md#lobato2026), which hold for any angle. The sample is divided into
planes at a distance $\Delta$. The slowly varying part of the potential of an atom is shared between
the two planes that it lies between, by its distance from them, and the sharp part near the nucleus
is put on the nearer plane, for otherwise the atom would scatter too little at high angles. The
waves $\mathbf k$ of the potential reach 2.75 times as far as `k_max`. A plane changes the phase of
the wave by the interaction constant $\sigma$ times its projected potential,

$$
\psi \rightarrow e^{i\sigma v(\mathbf r)}\,\psi, \qquad
\sigma v(\mathbf r) = \frac{\gamma\lambda}{A}\sum_{\mathbf k}\sum_j f_e(k)\,
e^{2\pi i\mathbf k\cdot(\mathbf r-\mathbf r_j)},
$$

where $\gamma$ is the relativistic mass of the electron over its rest mass and $A$ is the area of
the sample. From plane to plane, the wave propagates freely,

$$
\psi(\mathbf k) \rightarrow e^{2\pi i\Delta\left(\sqrt{1/\lambda^2-|\mathbf k+\mathbf k_0|^2}
-\sqrt{1/\lambda^2-k_0^2}\right)}\,\psi(\mathbf k),
$$

where $\mathbf k_0$ belongs to the `tilt`. A beam tilted by the angle $\theta$ takes a path through
each slice that is longer by $1/\cos\theta$, and its phase shift is larger by the same factor. This
is the multislice method of [Cowley and Moodie (1957)](../reference/references.md#cowley1957), with
the exact propagator instead of the one for small angles. The phase of the lens is

$$
\chi(\mathbf k) = \frac{2\pi}{\lambda}\sum_{nm}\frac{C_{nm}}{n+1}(\lambda k)^{n+1}
\cos\big(m(\phi-\phi_{nm})\big), \qquad C_{10} = -\text{defocus},\quad C_{30} = C_S,
$$

and the image is the mean of $|\mathcal F^{-1}[e^{-i\chi}\psi]|^2$ over the focus and the angle of
the illumination. The average over moving atoms is the frozen phonon method of [Loane, Xu and Silcox
(1991)](../reference/references.md#loane1991). Electrons that lose energy in the sample, for example
to plasmons, are not included. They add a smooth background to an experimental image that is not
filtered by energy.

The results were compared with Bloch waves for thick crystals, with the kinematic theory for thin
ones, and with abTEM. With the same scattering factors, the exit waves of abTEM converge to those of
MDAPY as its grid becomes finer.

!!! quote "Please cite"
    [Lobato et al. (2026)](../reference/references.md#lobato2026) for the scattering factors and [Cowley and Moodie (1957)](../reference/references.md#cowley1957) for the method. The book by [Kirkland (2020)](../reference/references.md#kirkland2020) explains it in detail.

## See also

- [Scanning transmission electron microscopy](scanning-microscopy.md) computes the images of a focused
  probe, such as HAADF.
- [Diffraction contrast](diffraction-contrast.md) computes the images of dislocations and loops in
  large samples from one beam.
- [Electron diffraction](electron-diffraction.md) computes the kinematic pattern for a periodic box
  of any shape.
- [Atomic vibrations](atomic-vibrations.md) measures the mean square displacements of a simulation.
- [Grain boundaries](../structures/build/grain-boundaries.md) and
  [dislocations](../structures/build/dislocations.md) build samples.
