# EXAFS

When an X-ray photon removes an electron from an inner shell of an atom, the electron travels away
as a wave, and the neighbors of the atom scatter a part of this wave back. The absorption above the
edge therefore oscillates with the energy. These oscillations are the extended X-ray absorption fine
structure, EXAFS. They contain the distances, the numbers and the elements of the neighbors, and
they are measured for one element at a time, in crystals as well as in glasses, liquids and
nanoparticles.

`EXAFS` computes the fine structure χ(k) from the positions of the atoms, so that you can compare a
structure or a simulation with the measured spectrum itself. It includes the electrons that are
scattered by one, two and three atoms. The thermal motion comes from the frames that you pass: you
need no Debye-Waller factors and no fitted distances. To look at the distances of the atoms
directly, use the [radial distribution function](rdf.md). For the average structure of a glass as
X-rays or neutrons diffract from it, use [total scattering](total-scattering.md).

The example computes the K edge of copper at 300 K, from ten frames of molecular dynamics:

```python
from mdapy.analysis.xray import EXAFS
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
frames = []
with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, ensemble="nvt", temperature=300)
    for _ in range(10):
        md.run(100, ensemble="nvt", temperature=300)
        frames.append(md.system)

result = EXAFS("Cu", absorbers=100).compute(frames)
spectrum = result.transform(weight=2, window=(3, 14))

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    plot.fine_structure(result, ax=left)
    plot.fine_structure(spectrum, ax=right)
    plot.save(fig, "images/exafs", formats=("png",))
```

![The fine structure of copper at 300 K against the wave number, and its Fourier transform](images/exafs.png)

*Left: the fine structure of copper at 300 K, multiplied by k². Right: the modulus of its Fourier
transform. The large peak belongs to the twelve nearest neighbors. Their distance is 2.56 Å, but the
peak is at 2.2 Å, because scattering changes the phase of the electron. The farther shells follow up
to the cutoff near 6 Å.*

Because of this shift, compare a computed transform with a measured transform, both with the same
`weight` and `window`. Do not read distances from the peaks.

## Which element scatters { #which-element-scatters }

`partial` of the result contains the waves that return from a single atom, separately for each
element. In nickel oxide, each nickel atom has six oxygen neighbors at 2.1 Å and twelve nickel
neighbors at 3.0 Å:

```python
import numpy as np

oxide = build_crystal("rocksalt", 4.177, elements=["Ni", "O"], repeat=(4, 4, 4))
noise = np.random.default_rng(1).normal(0, 0.06, (len(oxide), 3))  # Å
oxide = oxide.with_columns(positions=oxide["positions"] + noise)
nickel = EXAFS("Ni", absorbers=50).compute(oxide)

with plot.style():
    fig, ax = plot.figure("single", 60)
    for name, chi in nickel.partial.items():
        ax.plot(nickel.k, nickel.k**2 * chi, label=f"scattered by {name}")
    ax.set(xlabel="k (1/Å)", ylabel="k$^2$ χ(k) (Å$^{-2}$)", xlim=(3, 16))
    ax.legend()
    plot.save(fig, "images/exafs-elements", formats=("png",))
```

![The part of nickel and the part of oxygen in the fine structure of nickel oxide](images/exafs-elements.png)

*The single scattering by oxygen and by nickel at the K edge of nickel in NiO, whose atoms are
displaced at random by 0.06 Å along each axis. Oxygen, a light element, scatters mostly below 8 1/Å,
and nickel dominates above. The oscillations of nickel are faster, because these neighbors are
farther away.*

## Comparison with a measurement { #comparison-with-a-measurement }

Two numbers differ between a calculation and a measurement, and the calculation cannot predict them
well. Determine both with a standard, a sample of known structure that was measured in the same way,
and then keep them for the sample that you study:

- **The amplitude S0².** The other electrons of the atom react to the hole, which makes the whole fine
  structure weaker by a constant factor, usually 0.7 to 1. The default of `amplitude` is 1, so the
  computed χ is an upper limit.
- **The energy of k = 0.** Programs for data reduction put it at a point of the measured edge that is a
  convention, and the Fermi level of the calculation is uncertain by several eV. `energy_shift` moves
  the computed zero. It acts mostly at small k.

The picture compares two measured foils of copper with the calculation. The spectra come from the
[X-ray Absorption Data Library](https://github.com/XraySpectroscopy/XASDataLibrary), whose data are
in the public domain (CC0):

![Measured and computed fine structure of copper foils at 10 K and at room temperature](images/exafs-foil.png)

*Copper foils at 10 K and at room temperature, and the calculation with the EAM potential of the
first example. Left: the fine structure times k². Right: the modulus of its transform. For each
temperature S0² (0.74 and 0.67) and the energy of k = 0 were fitted. The dashed curves contain only
the waves that one atom scatters. They miss most of the peak at 4.7 Å: in an fcc crystal the fourth
neighbor is exactly behind a nearest neighbor, which focuses the wave on it.*

The atoms at 10 K have the zero-point motion of a harmonic crystal, and the atoms at 295 K come from
molecular dynamics. The script [`copper_foil.py`](exafs/copper_foil.py) computes everything from the
two downloaded files, including the background of the measured spectra.

## Frames { #frames }

The result is the mean over all atoms of the element in all frames, and its disorder is the disorder
of the frames. A perfect crystal without displacements has far too strong oscillations at large k.

Classical molecular dynamics has too little motion at low temperature, because it lacks the
zero-point motion. Well below the Debye temperature, take displaced supercells of
[`Phonons.thermal_supercells`](../properties/self-consistent-phonons.md#with-forces-from-another-program),
which are quantum mechanical and harmonic, or frames of [path integrals](../simulation/pimd.md). For
example, the variance of the nearest distance in harmonic copper at 100 K is 0.0025 Å² for classical
and 0.0036 Å² for quantum motion. At room temperature both are nearly the same.

`compute` reads the frames once and one after another, so you can pass a generator over a long
trajectory. Single scattering is computed for every atom of the element. Multiple scattering takes
more time, so it is computed for a random choice of `absorbers` atoms from all frames, and
`chi_error` is the standard error of χ from this choice. It does not include anything else: whether
your frames are many and independent enough, whether the potential is right, and what the [method
leaves out](#what-is-left-out) remain for you to judge. Compare two halves of the trajectory to test
the frames.

## The cutoff { #the-cutoff }

`cutoff` is the distance of the farthest neighbors that count, and likewise half the length of the
longest path over several atoms. All paths fade out over the last Å before it, so the shells there
are too weak. Above the distance `cutoff - 1` the transform is not comparable with a measurement.

The default is 2.5 times the mean distance from an absorbing atom to its nearest neighbor, 6.1 Å in
the first example. Up to this length every path has at most four straight pieces, and MDAPY includes
all of them. Longer paths can go over four and more atoms, which are left out, and `compute` warns
when your cutoff is clearly longer.

The nearest neighbor can be much closer than the shells that you want to see, for example the oxygen
in a metal complex or in a hydroxide. Hydrogen is not counted for the default when there are other
neighbors. In such materials set `cutoff` yourself, to the distance of the farthest shell of
interest plus 1 Å, in spite of the warning. The result reports the value in its `cutoff`.

With `multiple_scattering=False` only the waves from single atoms remain. This is enough for the
first shell, because the shortest path over two atoms is at least 1.5 times as long as the distance
of the nearest neighbors. It is also quick.

## What is left out { #what-is-left-out }

- **Small k.** Below about 3 1/Å the electron scatters many times and notices the bonds. This is the
  region of XANES, and the values of χ there are not reliable.
- **Short bonds.** Bonds shorter than about 1.5 Å, as in N₂, in water or from carbon to hydrogen, are
  only qualitative: the spherical potentials do not describe the electrons between such atoms.
  Hydrogen in a metal scatters only weakly, and its bonds are longer.
- **Charge transfer.** The potentials are those of neutral free atoms side by side. Chemical shifts of the
  edge are not computed.
- **Different sites of one element.** All atoms of an element have the same potential, from their mean
  neighborhood.
- **Polarized light on a single crystal.** The result is an average over the directions, as for a
  powder, a glass or a liquid.
- **The experiment.** Self-absorption, the thickness of the sample, the resolution of the beamline and the
  next edge, where for example L3 ends at L2, are not in the result.

## Parameters { #parameters }

`EXAFS(element, edge="K", *, k_max=16.0, cutoff=None, multiple_scattering=True, absorbers=1000, amplitude=1.0, energy_shift=0.0, core_hole_width=None, tolerance=0.01, seed=0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `element` | str | | | the element that absorbs, from Li to Lr |
| `edge` | str | "K" | | the shell that the photon empties: `"K"`, `"L1"`, `"L2"` or `"L3"`. The L edges need Na or a heavier element |
| `k_max` | float64 | 16.0 | 1/Å | the largest wave number of the electron, 4 to 20 |
| `cutoff` | float64 | None | Å | the distance of the farthest neighbors and half the length of the longest path, 1 to 20, as described [above](#the-cutoff). None is 2.5 times the mean distance from an absorbing atom to its nearest neighbor other than hydrogen, in the first frame with absorbing atoms |
| `multiple_scattering` | bool | True | | include the paths over two and three atoms |
| `absorbers` | int32 | 1000 | | the number of atoms whose multiple scattering is computed, drawn from all frames. When there are fewer, all are taken |
| `amplitude` | float64 | 1.0 | | the factor S0² of χ |
| `energy_shift` | float64 | 0.0 | eV | a number that is added to the energy of k = 0, from -30 to 30 |
| `core_hole_width` | float64 | None | eV | the full width of the level of the hole. None takes the width of a table |
| `tolerance` | float64 | 0.01 | | paths over two and three atoms are left out when they are estimated to be weaker than this part of the scattering by one nearest neighbor, 0 to 0.1 |
| `seed` | int64 | 0 | | the seed of the choice of absorbers |

`compute(frames, *, progress=None, cancel=None)` accepts one system or an iterable of systems with
an `element` column. `progress` and `cancel` are those of [every analysis](index.md#parameters).
While the frames are read, `progress` reports their number with a total of 0.

## Results { #results }

`compute` returns an `EXAFSResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `k` | (K,) float64 | the wave number of the electron in 1/Å, from 0 to `k_max` in steps of 0.05 |
| `chi` | (K,) float64 | the fine structure χ(k) |
| `chi_error` | (K,) float64 | the standard error of χ from the choice of absorbers. It is 0 when all atoms of the element were taken, or without multiple scattering |
| `single` | (K,) float64 | the part of χ from single scattering |
| `partial` | dict of str to (K,) float64 | the parts of `single`, for each element that scatters |
| `mean_free_path` | (K,) float64 | the mean free path of the electron in Å, with the lifetime of the hole included |
| `element`, `edge` | str | the element and the edge |
| `cutoff` | float64 | the cutoff in Å that was used |
| `num_absorbers`, `num_frames` | int32 | the number of atoms whose multiple scattering was computed, and the number of frames |

| Method | Returns |
|---|---|
| `transform(weight=2, window=(3.0, 14.0), *, taper=1.0, kind="hanning")` | an `EXAFSTransform`, the Fourier transform of $k^n\chi(k)$. `weight` is the power n from 0 to 3 and `window` the range of k in 1/Å. `kind` is `"hanning"`, where `taper` is the width in 1/Å of the rise at each end, or `"kaiser-bessel"`, where `taper` is the parameter of the window without a unit |
| `write(path)` | None. It writes k, χ, its error and the single scattering as four columns below a header of lines with `#`, which programs for the analysis of EXAFS can read |

The `EXAFSTransform` contains:

| Attribute | Type | Meaning |
|---|---|---|
| `r` | (R,) float64 | half the length of the path in Å, from 0 to 10 in steps of 0.02 |
| `chi_r` | (R,) complex128 | the transform in Å$^{-(n+1)}$. Its modulus is the usual picture |
| `k`, `window` | (K,) float64 | the wave numbers and the values of the window, from 0 to 1 |
| `weight` | int32 | the power n |

[`plot.fine_structure`](visualization/plots.md) draws both.

## Errors { #errors }

`InvalidParameter` is raised

- when a parameter is out of its range, or the element has no such edge;
- when no frame contains an atom of the element, or when `cutoff` is not given and no atom is within
  8.5 Å of one;
- when two atoms are closer than 0.5 Å;
- by `transform`, when the window goes beyond `k`, or `taper` is not positive or wider than the window.

`MissingProperty` is raised when a frame has no `element` column.

## Definition { #definition }

An electron that leaves the atom with the energy $E$, above the Fermi level $E_F$, has the wave
number $k=\sqrt{2m(E-E_F)}/\hbar$. With the absorption $\mu_0$ of the same atom without neighbors,
the absorption is $\mu = \mu_0\,[1+\chi(k)]$, and the fine structure is a sum over closed paths
$\Gamma$ that start and end at the absorbing atom:

$$
\chi(k) = S_0^2\,\Big\langle\,\mathrm{Im}\sum_\Gamma A_\Gamma(k)\,e^{2ip\,r_\Gamma}\Big\rangle .
$$

$r_\Gamma$ is half the length of the path, and the average is over the absorbing atoms of all
frames. $p$ is the complex wave number between the atoms. Its imaginary part is the inverse of the
mean free path. For a single atom far away, $A = -e^{2i\delta}f(\pi)/(pr^2)$ at the K edge, where
$\delta$ is the phase shift of the absorbing atom and $f(\pi)$ the amplitude of scattering by 180°.
MDAPY uses the exact expression for curved waves instead. For two and three atoms it takes the
separable form of the propagator, with six terms, that [Rehr and Albers
(2000)](../reference/references.md#rehr2000) describe.

The atoms are spheres in a constant potential. The potential in a sphere is the sum of the
potentials of free atoms at the mean distances of the structure, and the absorbing atom has a hole
in its shell and one more valence electron. To this MDAPY adds the energy of an electron in the
electron gas of the local density, which can lose energy to one plasmon. The imaginary part of this
energy causes most of the losses. The scattering follows from the Dirac equation. At the L2 and L3
edges the electron leaves as a d or an s wave, and both are included.

The weight of a path falls from 1 to 0 as a squared cosine between `cutoff - 1` and `cutoff`. The
transform is

$$
\tilde\chi(R) = \frac{1}{\sqrt\pi}\int k^n\,\chi(k)\,W(k)\,e^{2ikR}\,dk .
$$

The Hanning window $W$ rises as a squared sine over the width `taper`, which is centered at the
first value of `window`, and falls in the same way at the second.

!!! quote "Please cite"
    [Rehr and Albers (2000)](../reference/references.md#rehr2000), the review of the theory.

## See also { #see-also }

- [Radial distribution function](rdf.md) computes the distances without the scattering.
- [Total scattering](total-scattering.md) computes what diffraction measures of a glass or a liquid.
- [X-ray detector images](xray-detector.md) computes the picture of the scattered X-rays.
- [Phonons](../properties/phonons.md) and [molecular dynamics](../simulation/running.md) produce the
  frames.
