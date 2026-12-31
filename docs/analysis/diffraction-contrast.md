# Diffraction contrast

Most electron micrographs of dislocations, dislocation loops and stacking faults are diffraction
contrast images. The sample is tilted until one reflection $\mathbf g$ of the crystal is strong, and
an aperture lets only one beam pass: the transmitted beam makes a bright-field image, the diffracted
beam a dark-field image. Close to a defect the planes of the crystal are bent, so more or fewer
electrons are diffracted there, and the defect appears as a dark or bright line. Such an image does
not show atoms, but it covers samples that are hundreds of nanometers wide and thick.

`DiffractionContrast` computes these images from the positions of the atoms. It follows the
transmitted beam and a few diffracted beams through the sample, including multiple scattering. The
defects need no identification and no elastic model, because the displacements are those of the
simulation. The time for ten million atoms is a few seconds. It runs on the processor and on
[NVIDIA and AMD GPUs](../simulation/gpu.md).

The example puts two interstitial loops with different Burgers vectors into a foil of iron, relaxes
the atoms, and computes four images. This is the usual way to find a Burgers vector $\mathbf b$ in a
microscope, because a dislocation is nearly invisible when $\mathbf g\cdot\mathbf b = 0$:

```python
import numpy as np
from mdapy import Box
from mdapy.analysis.microscopy import DiffractionContrast, Lens
from mdapy.build import add_interstitials, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import plot

iron = build_crystal("bcc", 2.866, elements="Fe")
foil = build_crystal("bcc", 2.866, elements="Fe", repeat=(64, 32, 36))
foil = foil.with_box(Box(foil.box.matrix, pbc=(True, True, False)))


def add_loop(system, center, burgers, radius=16.0):
    """A disk of atoms added, one to each row of atoms along the Burgers vector."""
    x = system["positions"] - center
    along = x @ burgers / (burgers @ burgers)
    across = np.linalg.norm(x - np.outer(along, burgers), axis=1)
    disk = (abs(along) < 0.5) & (across < radius)
    apart = system["positions"] - np.outer(disk, burgers / 4)
    added = apart[disk] + burgers / 2
    return add_interstitials(
        system.with_columns(positions=apart), "Fe", positions=added
    )


foil = add_loop(foil, (45.7, 45.8, 51.3), 1.433 * np.array([1, 1, 1]))
foil = add_loop(foil, (137.6, 45.8, 51.3), 1.433 * np.array([1, -1, 1]))
foil = minimize(foil, EAM.zhou(["Fe"]), max_force=0.003).system

g110 = DiffractionContrast(iron, (1, 1, 0), vibrations=0.02).compute(foil)
other = DiffractionContrast(iron, (1, -1, 0), vibrations=0.02).compute(foil)
weak = DiffractionContrast(iron, (1, 1, 0), excitation_error=0.02, vibrations=0.02)
lens = Lens(aperture=3)
images = {
    "bright field, (1 1 0)": g110.bright_field(lens, pixel=1),
    "dark field, (1 1 0)": g110.dark_field(lens, pixel=1),
    "dark field, (1 -1 0)": other.dark_field(lens, pixel=1),
    "weak beam, (1 1 0)": weak.compute(foil).dark_field(lens, pixel=1),
}
g110.intensity()[0, :2]  # the shares of the electrons in the first two beams

with plot.style():
    fig, axes = plot.figure("double", 90, nrows=2, ncols=2)
    for ax, (name, image) in zip(axes.flat, images.items()):
        ax.imshow(image.intensity, cmap="gray", origin="lower")
        ax.set(xticks=[], yticks=[], title=name)
    plot.save(fig, "images/diffraction-contrast", formats=("png",))
```

![Bright-field, dark-field and weak-beam images of two dislocation loops](images/diffraction-contrast.png)

*Two interstitial loops of 32 Å in 103 Å of iron at 200 kV, seen along [001]: on the left with the
Burgers vector ½[111], on the right with ½[1-11]. The images are 183 Å wide. With the reflection
(110), only the left loop has strong contrast, because $\mathbf g\cdot\mathbf b$ is 1 for the left
loop and 0 for the right one. With (1-10) it is the other way round. The weak-beam image, scaled to
its own brightest point, shows the edge of the left loop as two bright arcs. The right loop is not
completely invisible, because its strain also bends the planes a little.*

## The two-beam condition { #the-two-beam-condition }

`reflection` is the reflection that you choose in the microscope, by its indices in the box of
`crystal`. MDAPY then tilts the beam so that the reflection has the `excitation_error` that you ask
for:

- $s = 0$, the default, is the Bragg condition. The reflection is as strong as possible, and the
  contrast of defects is strong and wide.
- $s > 0$, a few thousandths of 1/Å, is common for bright-field images. $s$ is the distance of the
  reflection from the Ewald sphere, positive when the reflection lies inside the sphere.
- $s$ of 0.02 1/Å or more is the weak-beam method. The perfect crystal is dark, and only the
  strongly bent planes next to a dislocation are bright, so the lines are a few nanometers wide or
  narrower. In a microscope this condition is often given as g(ng): the $n$-th multiple of the
  reflection fulfills the Bragg condition. It corresponds to $s = (n-1)\lambda g^2/2$.

To leave only one strong reflection, the crystal must also be turned away from the zone axis, about
the direction of $\mathbf g$. This angle is `roll`. By default, MDAPY tries the angles from 60 to
170 mrad and takes the one at which all other reflections are weakest. `reflections()` lists what
the beam excites, so check that your reflection stands alone:

```python
contrast = DiffractionContrast(iron, (1, 1, 0), vibrations=0.02)
contrast.roll, contrast.extinction_distance  # 156 mrad, 364 Å
contrast.reflections().head(4)  # (1 1 0) first, then those that disturb it
contrast.beams[:3]  # (0 0 0), (1 1 0) and (-3 -3 0)
```

`share` in this table is the largest part of the beam that a reflection would take if it were alone.
By default the calculation includes the multiples of the reflection, the *systematic row*, because
they are always close to the sphere. `beams=(0, 1)` keeps only two beams, as in most textbooks. You
can also give the indices of any beams, for example the strongest ones of `reflections()`. The other
reflections are ignored: their electrons stay in the beams that are included.

## The sample { #the-sample }

`crystal` is the unit cell of the perfect crystal. It defines the indices, the direction of the beam
and nothing else; the sample itself is never compared with it. If the sample is rotated, give the
same `orientation` as for [`build_crystal`](../structures/build/crystals.md): the crystal directions
along x, y and z. The indices of the reflection then still refer to the unit cell:

```python
from mdapy.build import insert_dislocation

axes = [(1, 1, 1), (1, 1, -2), (-1, 1, 0)]
rotated = build_crystal(
    "bcc", 2.866, elements="Fe", orientation=axes, repeat=(40, 4, 40)
)
burgers = (2.866 * 3**0.5 / 2, 0, 0)
edge = insert_dislocation(rotated, burgers, line="y", normal="z", center=(100, 0, 81.3))
contrast = DiffractionContrast(iron, (1, 1, 0), orientation=axes, excitation_error=0.02)
line = contrast.compute(edge).dark_field()
```

The reflection must lie across the beam, close to the plane of the image. The beam runs opposite to
`zone_axis`, and the box must fulfill the same conditions as for
[transmission electron microscopy](electron-microscopy.md#a-sample-for-the-beam). Use `specimen` to
cut a block out of a larger system. In a sample of several grains, only the grains whose own
reflection is excited diffract. Give the orientation of the grain that should be bright.

Relax the atoms well. The strain far from a defect relaxes last, and the images are sensitive to it.
In the first example, a relaxation to 0.01 eV/Å changed the weak-beam image by 40 % of its contrast
compared with one to 0.001 eV/Å. With 0.003 eV/Å it was 3 %.

The surfaces matter. The beams of a thick crystal depend on the exact thickness, so use a sample with
free surfaces: make the box non-periodic along the beam. In a periodic box, atoms that the defect
moves through the face of the box appear on the other side. The surface then has steps, which are
visible in weak-beam images.

Across the image, the displacements must fit the periodic box. A single dislocation does not, and the
image shows a line at the edges of the box. Look only at the middle of the image, or use a pair of
opposite dislocations.

The image is the projection along the beam to the exit surface. The beam is tilted by up to 200 mrad,
so a defect in the middle of a sample of 1000 Å appears up to 100 Å to the side of its position in
the box.

## Vibrations and absorption { #vibrations-and-absorption }

The vibrations of the atoms weaken the reflections and scatter electrons to large angles, where the
aperture stops them. In thick samples this absorption is important: it damps the thickness fringes
and bright and dark field are no longer complementary. Give `vibrations`, the mean square
displacement of the atoms in Å², to include both effects. It can be measured in a simulation, as
described in [atomic vibrations](atomic-vibrations.md).

```python
crystal = build_crystal("bcc", 2.866, elements="Fe", repeat=(2, 2, 700))
depths = np.arange(0, 2001, 20)

with plot.style():
    fig, axes = plot.figure("double", 55, ncols=2)
    for ax, vibrations in zip(axes, (None, 0.02)):
        thick = DiffractionContrast(
            iron, (1, 1, 0), depths=depths, vibrations=vibrations
        )
        wave = thick.compute(crystal)
        bright, dark = wave.intensity()[:, :2].T
        ax.plot(wave.thickness, bright, label="bright field")
        ax.plot(wave.thickness, dark, label="dark field")
        ax.set(xlabel="Thickness (Å)", ylabel="Intensity", ylim=(0, 1.05),
               title="without vibrations" if vibrations is None else "with vibrations")  # fmt: skip
    axes[1].legend()
    plot.save(fig, "images/diffraction-contrast-thickness", formats=("png",))
```

![Intensities of the transmitted and the diffracted beam against the thickness](images/diffraction-contrast-thickness.png)

*Intensity of the transmitted beam and of the (110) reflection of iron at the Bragg condition, 200
kV, against the thickness. The electrons go back and forth between the two beams. With these two
beams alone, one period would be the extinction distance, about 360 Å; the other beams of the row
shorten it to about 300 Å and take up to 18 % of the electrons. With vibrations the fringes fade and
both beams lose electrons.*

If the positions come from a molecular dynamics simulation, the atoms are already displaced. Give the
frames together with `thermal=True`: the reflections are then not weakened a second time, but
`vibrations` is still needed for the absorption. The average is over the intensities of the frames,
not over the positions.

Only the scattering by vibrations is included. Electrons that lose energy to plasmons or inner shells
and leave the aperture are missing, so the images of thick samples are brighter than in the
experiment, unless the microscope filters the energy.

## Inside and outside contrast { #inside-and-outside-contrast }

When $s$ is not zero, the bright line of a loop lies a little inside or outside its true edge. It
changes side with the sign of $\mathbf g$ or of $s$, and this shows whether the loop is of
interstitial or vacancy type. For an interstitial loop, let $\mathbf b$ point along the normal of the
loop, on the side of the electron source. The image lies outside the loop when
$(\mathbf g\cdot\mathbf b)\,s > 0$ and inside when it is negative. For a vacancy loop it is the
opposite. To compare the two images, compute (1 1 0) and (-1 -1 0) with the same `excitation_error`.

## Parameters { #parameters }

`DiffractionContrast(crystal, reflection, *, orientation=None, excitation_error=0.0, roll=None, beams=None, voltage=200.0, zone_axis=(0, 0, 1), k_max=None, slice_thickness=2.5, depths=None, vibrations=None, thermal=False, device="cpu", precision="mixed")`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | System | | | the unit cell of the perfect crystal, with an `element` column |
| `reflection` | tuple of int32 | | | the indices of the reflection in the box of `crystal` |
| `orientation` | three directions | None | | the crystal directions along x, y and z of the sample, as for `build_crystal`. None is the orientation of the unit cell |
| `excitation_error` | float64 | 0.0 | 1/Å | the distance of the reflection from the Ewald sphere along the zone axis, at most 0.2 in size |
| `roll` | float64 | None | mrad | the angle of the beam from the zone axis about the reflection. None is chosen between 60 and 170 so that the other reflections are weak |
| `beams` | sequence | None | | multiples of the reflection, such as (0, 1), or (B, 3) indices, at most 64 beams. None is the systematic row: three more multiples on both sides of those that the sphere passes, 8 to 10 beams |
| `voltage` | float64 | 200.0 | kV | the accelerating voltage |
| `zone_axis` | tuple of float64 | (0, 0, 1) | | the Cartesian direction from the sample toward the source, before the tilt |
| `k_max` | float64 | None | 1/Å | the largest wave, as 1/d, by which a beam varies across the image. None is 0.15, or less if the beams are closer than 0.3 to each other |
| `slice_thickness` | float64 | 2.5 | Å | the largest thickness of the slabs of the sample |
| `depths` | array_like of float64 | None | Å | the thicknesses to keep, each rounded to a slab. None is the whole sample |
| `vibrations` | float64 or dict | None | Å² | the mean square displacement ⟨u²⟩ of the atoms, over the three directions together, or one for each element. None is atoms at rest and no absorption |
| `thermal` | bool | False | | whether the positions already include the vibrations |
| `device`, `precision` | str | "cpu", "mixed" | | as for [transmission electron microscopy](electron-microscopy.md#parameters) |

`compute(system, *, progress=None, cancel=None)` accepts one system or several frames, with an
`element` column. `progress` is called with the number of slabs done and the number of all slabs.

**Accuracy.** `k_max` limits the resolution to about 1/`k_max`, 7 Å by default. This is far finer
than the apertures of diffraction contrast: a semi-angle of 3 mrad at 200 kV passes waves up to
0.12 1/Å. In 143 Å of iron with two loops, slabs of 2.5 Å changed a weak-beam image by less than 0.4 %
compared with slabs of 0.25 Å. The choice of the beams matters more. For a bent crystal of iron 81 Å
thick, the amplitudes of the dark field differed from those of `TransmissionMicroscopy`, which
includes all beams, by 11 % with two beams, by 4 % with the systematic row, and by 3.5 % with 19 beams.

**Cost.** The time is proportional to the number of atoms, plus a part for the area of the image times
the number of slabs. On the ten cores of an Apple M5, ten million atoms of iron (373 × 373 × 860 Å)
took 0.7 s with two beams and 2.1 s with the systematic row, and 0.7 GB of memory. With the
systematic row, a V100 with 16 GB took 0.9 s for the same sample, and 10 s for a hundred million atoms
(802 × 802 × 1834 Å). `vibrations` adds about 10 to 20 %.

## Results { #results }

`compute` returns a `ContrastWave`:

| Attribute | Type | Meaning |
|---|---|---|
| `amplitudes` | (F, D, B, Y, X) complex64, or complex128 in double precision | the waves of each beam, for each frame and thickness |
| `beams` | (B, 3) int32 | the indices of the beams: the transmitted beam, the reflection, then the others |
| `reflection` | (3,) int32 | the indices of the reflection |
| `kx`, `ky` | (X,) and (Y,) float64 | the waves relative to the middle of a beam, in 1/Å as 1/d |
| `thickness` | (D,) float64 | the thicknesses in Å |
| `size` | (2,) float64 | the width and height of the box in Å |
| `axes` | (2, 3) float64 | the directions of x and y in the system |
| `voltage`, `wavelength` | float64 | in kV and Å |

`intensity()` returns the share of the electrons in each beam, (D, B) float64. The two images are

- `bright_field(lens=None, *, depth=-1, pixel=None, blur=0.0, dose=None, seed=0)`
- `dark_field(lens=None, *, beam=None, depth=-1, pixel=None, blur=0.0, dose=None, seed=0)`

Both return a [`Micrograph`](electron-microscopy.md#results), with the intensity relative to the
incident beam. `lens` is a [`Lens`](electron-microscopy.md#the-lens) whose axis is along the beam
that is imaged. Its `aperture` is what limits the resolution in a microscope. Without a lens, all
waves up to `k_max` contribute. `beam` is another one of `beams`, and the other arguments are those of
[`ExitWave.image`](electron-microscopy.md#parameters).

To average over several angles of the beam, as with a converged or precessing beam, compute the
images for several values of `excitation_error` and average them.

`DiffractionContrast` itself has the attributes `beams`, `roll`, `g` (the reflection in the sample in
1/Å), `direction` (the unit vector along which the electrons travel), `extinction_distance` and
`absorption_distance` in Å. `reflections()` returns a table with `h`, `k`, `l`, `length` in 1/Å,
`excitation_error` in 1/Å, `extinction_distance` in Å and `share`.

## Errors { #errors }

`InvalidParameter` is raised

- when the crystal does not have the reflection, as (1 0 0) in iron, or the reflection does not lie
  across the beam;
- when the beam would be tilted by more than 200 mrad;
- when `beams` does not contain both the transmitted beam and the reflection;
- when `k_max` is not below half of the distance between the closest beams;
- when `thermal` is given without `vibrations`, or an element has no value in `vibrations`;
- when a depth is larger than the sample;
- in the cases listed for [transmission electron microscopy](electron-microscopy.md#errors).

`MissingProperty` is raised when the crystal or a system has no `element` column.

## Definition { #definition }

The wave of the electrons is a sum over the beams $\mathbf g$,

$$
\psi(\mathbf r, z) = \sum_{\mathbf g}\psi_{\mathbf g}(\mathbf r, z)\,
e^{2\pi i(\mathbf k_0+\mathbf g)\cdot\mathbf r},
$$

where each $\psi_{\mathbf g}$ contains only waves $|\mathbf q| <$ `k_max`. The sample is cut into
slabs. In a slab the beams exchange electrons, $\psi \rightarrow e^{iM}\psi$, with

$$
M_{\mathbf g\mathbf h}(\mathbf r) = \frac{\gamma\lambda}{A\sqrt{\cos\theta_{\mathbf g}\cos\theta_{\mathbf h}}}
\sum_{\mathbf q}\sum_j \left[f_j(k)\,e^{-Bk^2/4} + i f'_j(k)\right]
e^{2\pi i\mathbf q\cdot(\mathbf r-\mathbf r_j)}\,
e^{-2\pi i(\mathbf g-\mathbf h)\cdot\mathbf r_j},\qquad k = |\mathbf g-\mathbf h+\mathbf q| .
$$

The sum is over the atoms $j$ of the slab, $f$ is the electron scattering factor of [Lobato et al.
(2026)](../reference/references.md#lobato2026), $B = 8\pi^2\langle u^2\rangle/3$, and
$\theta_{\mathbf g}$ is the angle of a beam to the zone axis. The displacements of the atoms enter
only through the last phase factor. After each product with $M$, the beams are again limited to the
waves below `k_max`, so without vibrations no electrons are lost. Between the slabs the beams
propagate freely, each wave with its exact phase, so the *column approximation* is not made.
[Mason et al. (2024)](../reference/references.md#mason2024) also computed the images from the
positions of the atoms alone, with two beams, for irradiated tungsten. For a perfect crystal this is the dynamical theory of [Howie and Whelan
(1961)](../reference/references.md#howie1961), with the excitation error

$$
s_{\mathbf g} = \sqrt{\lambda^{-2}-|\mathbf k_0+\mathbf g_\perp|^2} - \sqrt{\lambda^{-2}-k_0^2}
+ \mathbf g\cdot\mathbf n
$$

for the zone axis $\mathbf n$, and the extinction distance
$\xi_{\mathbf g} = \pi\sqrt{\cos\theta_0\cos\theta_{\mathbf g}}\,\Omega/\gamma\lambda|F_{\mathbf g}|$,
where $\Omega$ is the volume of the unit cell and $F_{\mathbf g}$ its structure factor. The absorption is that
of independently vibrating atoms ([Hall and Hirsch
(1965)](../reference/references.md#hall1965), [Bird and King
(1990)](../reference/references.md#bird1990)):

$$
f'(k) = \frac{\gamma\lambda}{2}\int f\!\left(\left|\tfrac{\mathbf k}{2}+\mathbf q\right|\right)
f\!\left(\left|\tfrac{\mathbf k}{2}-\mathbf q\right|\right)
\left[e^{-Bk^2/4}-e^{-B(k^2/8+q^2/2)}\right]d^2q .
$$

Both $f$ and $f'$ are the usual second order in the potential. For copper 360 Å thick at 200 kV, the
intensity of the transmitted beam agreed within 0.006 with the average of the multislice method over
moving atoms.

The results were also compared with a second implementation, with the two-beam formulas for perfect
crystals and faults, and with the kinematic theory for the images of loops. The lines of
[Cockayne, Ray and Whelan (1969)](../reference/references.md#cockayne1969) in the weak-beam method
appear on the side that the theory gives.

!!! quote "Please cite"
    [Lobato et al. (2026)](../reference/references.md#lobato2026) for the scattering factors, [Howie and Whelan (1961)](../reference/references.md#howie1961) for the theory, and, for images with `vibrations`, [Bird and King (1990)](../reference/references.md#bird1990).

## See also { #see-also }

- [Transmission electron microscopy](electron-microscopy.md) computes images in which the columns of
  atoms are visible, with all beams.
- [Dislocation analysis](dislocations.md) finds the lines and Burgers vectors directly.
- [Dislocations](../structures/build/dislocations.md) builds samples.
