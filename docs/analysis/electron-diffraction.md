# Electron diffraction

Selected area electron diffraction (SAED) in a transmission electron microscope shows the
structure of a thin sample along the direction of the beam. A crystal gives a pattern of
spots, one for each set of lattice planes that are nearly parallel to the beam. A liquid
or a glass gives rings. Defects, twins, strains and new phases give spots and streaks of
their own.

In MDAPY the class `ElectronDiffraction` computes this pattern for a periodic system. It
takes the reciprocal lattice vectors of the box that lie on the Ewald sphere of the beam,
and weights each atom by its scattering factor for electrons.

The example computes the patterns of copper at 300 K along [001] and [111], and of liquid
copper at 2000 K:

```python
import numpy as np
from mdapy.analysis import ElectronDiffraction
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, ensemble="npt", temperature=300, pressure=0.0)
    solid = md.system
with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
    md.velocities(4000, seed=1)
    md.run(3000, ensemble="npt", temperature=2000, pressure=0.0)
    md.run(1000, ensemble="nvt", temperature=2000, save_every=100)
    liquid = md.frames[1:]

# a shell thick enough for the spots that the sphere bends away from
along_001 = ElectronDiffraction((0, 0, 1), thickness=0.08)
along_111 = ElectronDiffraction((1, 1, 1), thickness=0.08)
first, second = along_001.compute(solid), along_111.compute(solid)
# the frames of one box have the same vectors: their intensities average
frames = [along_001.compute(frame) for frame in liquid]
mean = np.mean([frame.intensity for frame in frames], axis=0)
shown = [(first, first.intensity), (second, second.intensity), (frames[0], mean)]
titles = ("[001]", "[111]", "liquid")

with plot.style():
    fig, axes = plot.figure("double", 60, ncols=3)
    for ax, (pattern, intensity), title in zip(axes, shown, titles):
        keep = pattern.hkl.any(axis=1)  # all but the transmitted beam
        x, y = pattern.plane[keep].T
        level = np.sqrt(intensity[keep] / intensity[keep].max())
        order = np.argsort(level)
        ax.set_facecolor("black")
        ax.scatter(x[order], y[order], s=2 + 30 * level[order], c=level[order],
                   cmap="gray", vmin=0, vmax=1, linewidths=0)  # fmt: skip
        ax.set(xlim=(-1.7, 1.7), ylim=(-1.7, 1.7), xticks=[], yticks=[], title=title)
        ax.set_aspect("equal")
    plot.save(fig, "images/electron-diffraction", formats=("png",))
```

![Electron diffraction patterns of copper along two zone axes and of liquid copper](images/electron-diffraction.png)

*The patterns for 200 kV, out to 1/d = 1.7 1/Å. The size and brightness of each spot show
the square root of the intensity of its vector. Left: copper at 300 K along [001]. The
spots of the {200} planes lie at 1/d = 0.55 1/Å and those of {220} at 0.78 1/Å. Middle:
copper along [111]. The {220} spots form the inner hexagon and the {422} spots, at 1.34
1/Å, the outer one. Right: the liquid, averaged over ten frames, scatters into a ring.*

The intensity of the ring peaks at 0.45 1/Å. The scattering factor falls with K. If you
divide the intensity by its square, the peak is at 0.47 1/Å, that is q = 2.95 1/Å, which
is the first peak of the structure factor of the liquid.

**Choosing the thickness.** Electrons of 200 kV have a wavelength of 0.0251 Å, so the
Ewald sphere has a radius of 1/λ = 40 1/Å and is almost flat. It still bends away from the
plane of the spots of a perfect crystal, by λK²/2 = 0.036 1/Å at K = 1.7 1/Å. With the
default `thickness` of 0.01 1/Å, only the spots within about 0.6 1/Å of the center lie on
the shell around the sphere. A thicker shell, such as 0.08 1/Å in the example, also
includes the spots farther out. In a real experiment, the finite thickness of the specimen
has this effect.

## Parameters

`ElectronDiffraction(zone_axis=(0, 0, 1), voltage=200.0, k_max=1.7, thickness=0.01)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `zone_axis` | tuple of float64 | (0, 0, 1) | | the Cartesian direction from the sample toward the source; the beam runs the other way |
| `voltage` | float64 | 200.0 | kV | the accelerating voltage of the electrons, which sets their wavelength |
| `k_max` | float64 | 1.7 | 1/Å | the largest length of the vectors, 1/d for the finest spacing d; at most 4, where the scattering factors end |
| `thickness` | float64 | 0.01 | 1/Å | the thickness of the shell around the Ewald sphere; a vector in this shell counts as on the sphere |

`compute(system, *, progress=None, cancel=None)` takes `progress` and `cancel` as [every
analysis](index.md#parameters) does. The system needs an `element` column. The box may
have any shape, but it must be periodic in every direction.

**Cost.** The time is proportional to the number of atoms times the number of vectors on
the shell, which is about $\pi k_\text{max}^2 \times$ `thickness` $\times V$ for a box of
volume $V$ in Å³.

## Results

`compute` returns an `ElectronDiffractionResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `k` | (M, 3) float64 | the Cartesian vectors on the shell in 1/Å, without the factor 2π, so that a spot of spacing d is at 1/d; the transmitted beam at the origin is one of them |
| `hkl` | (M, 3) int32 | the indices of each vector on the reciprocal lattice of the box |
| `intensity` | (M,) float64 | the intensity of each vector per atom in Å² |
| `plane` | (M, 2) float64 | the components of each vector along the two axes of the pattern in 1/Å |
| `axes` | (2, 3) float64 | the unit vectors of the plane of the pattern. The first is the first box vector that is not along the zone axis, made perpendicular to it. The second is the zone axis crossed with the first |
| `zone_axis` | (3,) float64 | the unit vector of the zone axis |
| `wavelength` | float64 | the wavelength of the electrons in Å |

`hkl` refers to the box, not to the unit cell of the crystal. For a box of
$n_1 \times n_2 \times n_3$ cells, `hkl / (n1, n2, n3)` gives the indices of the spots in
the cell.

[`mdapy.elements`](../reference/api/utilities.md) contains the scattering factors,
`electron_form_factors(elements, q)`.

## Errors

The constructor raises `InvalidParameter`

- when the zone axis is not three finite numbers, or is zero;
- when `voltage` or `thickness` is not positive;
- when `k_max` is not positive, or is larger than 4 1/Å.

`compute` raises `MissingProperty` when the system has no `element` column. It raises
`InvalidParameter` when the box is not periodic in every direction, or when there is no
scattering factor for an element.

## Definition

The reciprocal lattice vectors of the box are
$\mathbf K = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$, where $h$, $k$ and $l$ are
integers and $\mathbf b_i$ are its reciprocal vectors
($\mathbf a_i \cdot \mathbf b_j = \delta_{ij}$). A vector belongs to the pattern when
$|\mathbf K| < k_\text{max}$ and

$$
\Big|\, \big|\mathbf K - \hat{\mathbf z} / \lambda\big| - 1/\lambda \,\Big| <
t / 2,
$$

where $\hat{\mathbf z}$ is the zone axis and $t$ is the thickness. It scatters

$$
I(\mathbf K) = \frac{1}{N} \Big| \sum_j f_j(s)\, e^{2\pi i \mathbf K \cdot
\mathbf r_j} \Big|^2, \qquad s = \frac{|\mathbf K|}{2} = \frac{\sin\theta}{\lambda},
$$

where $f_j$ is the scattering factor of atom $j$ for electrons ([Peng et al.
1996](../reference/references.md#peng1996)). This is the kinematic intensity, in which each electron
is scattered only once. [Transmission electron microscopy](electron-microscopy.md) includes multiple
scattering. The wavelength of electrons accelerated through a voltage $U$ is the relativistic
$\lambda = h / \sqrt{2 m_e e U (1 + eU / 2 m_e c^2)}$.

The method is that of [Coleman, Spearot and Capolungo
(2013)](../reference/references.md#coleman2013). `compute saed` of LAMMPS uses the same
scattering factors and, for an orthogonal box, the same vectors, with half the thickness
as its `dR_Ewald`. The two agree to round-off.

!!! quote "Please cite"
    [Peng et al. (1996)](../reference/references.md#peng1996) for the scattering factors and [Coleman, Spearot and Capolungo (2013)](../reference/references.md#coleman2013) for the method.

## See also

- [Transmission electron microscopy](electron-microscopy.md) computes patterns that depend on
  the thickness, patterns of a convergent beam, and images.
- [Powder diffraction](powder-diffraction.md) computes the pattern of a powder for X-rays
  or neutrons.
