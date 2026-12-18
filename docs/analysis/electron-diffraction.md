# Electron diffraction

`mdapy.analysis.ElectronDiffraction(zone_axis=(0, 0, 1), voltage=200.0,
k_max=1.7, thickness=0.01)` gives the selected area electron diffraction (SAED)
pattern of a periodic system: the scattering of the reciprocal lattice vectors
of its box that lie on the Ewald sphere of a beam along the zone axis, each atom
weighted by its scattering factor for electrons. A crystal shows the spots of
the planes parallel to the beam, a liquid or a glass its rings, and defects,
twins, strains and new phases their own spots and streaks, as in a transmission
electron microscope.

Copper at 300 K along [001] and [111], and liquid copper at 2000 K:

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

*Copper at 300 K and 200 kV, the square root of the intensity of each vector as
the size and brightness of its spot, out to 1/d = 1.7 1/Å. Along [001] the
spots of the {200} planes lie at 1/d = 0.55 1/Å, those of {220} at 0.78; along
[111] the {220} spots form the inner hexagon and the {422} spots, at 1.34, the
outer one. The liquid, ten frames averaged, scatters into a ring whose
intensity peaks at 0.45 1/Å; divided by the squared scattering factor, which
falls with K, it peaks at 0.47 1/Å, q = 2.95 1/Å, the first peak of the
structure factor of the liquid.*

A beam of 200 kV electrons has a wavelength of 0.0251 Å, so the Ewald sphere,
of radius 1/λ = 40 1/Å, is almost flat; still it bends away from the plane of
the spots of a perfect crystal, by λK²/2 = 0.036 1/Å at K = 1.7 1/Å. With the
default `thickness` of 0.01 1/Å only the spots within about 0.6 1/Å of the
center lie on the shell; a thicker shell, as 0.08 above, takes in the spots
farther out, as the finite thickness of a real specimen does.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `zone_axis` | tuple of float64 | (0, 0, 1) | | Cartesian direction from the sample toward the source; the beam goes the other way |
| `voltage` | float64 | 200.0 | kV | accelerating voltage of the electrons, which sets their wavelength |
| `k_max` | float64 | 1.7 | 1/Å | largest length of the vectors, 1/d of the finest spacing d; at most 4, the range of the scattering factors |
| `thickness` | float64 | 0.01 | 1/Å | thickness of the shell around the Ewald sphere within which a vector counts as on it |

`compute(system, *, progress=None, cancel=None)` needs an `element` column and
a box periodic in every direction, of any shape. It costs the number of vectors
on the shell, about $\pi k_\text{max}^2 \times$ `thickness` $\times V$ for a box
of volume $V$ in Å³, times the number of atoms.

## Results

An `ElectronDiffractionResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `k` | (M, 3) float64 | the vectors on the shell, Cartesian, in 1/Å without the factor 2π, a spot of spacing d at 1/d; the transmitted beam at the origin among them |
| `hkl` | (M, 3) int32 | indices of each vector on the reciprocal lattice of the box |
| `intensity` | (M,) float64 | intensity of each vector per atom, in Å² |
| `plane` | (M, 2) float64 | components of each vector along the two axes of the pattern, in 1/Å |
| `axes` | (2, 3) float64 | unit vectors of the plane of the pattern: the first box vector not along the zone axis, made perpendicular to it, then the zone axis crossed with it |
| `zone_axis` | (3,) float64 | unit vector of the zone axis |
| `wavelength` | float64 | wavelength of the electrons in Å |

The vectors of a box index the spots of a crystal in it: for a box of
$n_1 \times n_2 \times n_3$ cells, `hkl / (n1, n2, n3)` gives the indices of the
spots in the cell. [`mdapy.elements`](../reference/api/utilities.md) has the
scattering factors, `electron_form_factors(elements, q)`.

## Errors

`ElectronDiffraction` raises `InvalidParameter` for a zone axis that is not
three finite numbers or is zero, a voltage or thickness that is not positive,
and a `k_max` that is not positive or beyond 4 1/Å; `compute` raises
`MissingProperty` without an `element` column and `InvalidParameter` for a box
that is not periodic.

## Definition

Each vector $\mathbf K = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$ of the box,
with integers $h$, $k$, $l$ and $\mathbf b_i$ its reciprocal vectors
($\mathbf a_i \cdot \mathbf b_j = \delta_{ij}$), lies on the pattern when
$|\mathbf K| < k_\text{max}$ and

$$
\Big|\, \big|\mathbf K - \hat{\mathbf z} / \lambda\big| - 1/\lambda \,\Big| <
t / 2,
$$

with $\hat{\mathbf z}$ the zone axis and $t$ the thickness, and scatters

$$
I(\mathbf K) = \frac{1}{N} \Big| \sum_j f_j(s)\, e^{2\pi i \mathbf K \cdot
\mathbf r_j} \Big|^2, \qquad s = \frac{|\mathbf K|}{2} = \frac{\sin\theta}{\lambda},
$$

the kinematic intensity of a single scattering, with $f_j$ the scattering factor
of atom $j$ for electrons
([Peng et al. 1996](../reference/references.md#peng1996)). The wavelength of
electrons accelerated through a voltage $U$ is the relativistic
$\lambda = h / \sqrt{2 m_e e U (1 + eU / 2 m_e c^2)}$. This is the method of
[Coleman, Spearot and Capolungo (2013)](../reference/references.md#coleman2013); LAMMPS's
`compute saed` takes the same vectors of an orthogonal box, with half the
thickness as its `dR_Ewald`, and the same scattering factors, and the two agree
to round-off.

!!! quote "Please cite"
    [Peng et al. (1996)](../reference/references.md#peng1996) for the scattering
    factors and [Coleman, Spearot and Capolungo (2013)](../reference/references.md#coleman2013)
    for the method.
