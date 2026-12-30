# Line shapes of phonons

In a harmonic crystal, every phonon lives forever and has one sharp frequency. In a real
crystal, phonons scatter with each other. A neutron or Raman experiment therefore sees a
line of finite width, whose maximum moves when the crystal gets hotter. `line_shapes`
computes this width, the shift and the whole shape of the line for each mode, from the third
order [force constants](force-constants.md). It works at any wave vector, and along a path
through the Brillouin zone.

This example computes the lines of copper along the path of its [band
structure](phonons.md#band-structures), at two temperatures:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    line_shapes,
    primitive_cell,
)
from mdapy.simulation import minimize
from mdapy.visualization import plot

potential = EAM.zhou(["Cu"])
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)
moved = displaced_supercells(cell, supercell=4, method="random", count=2, seed=1)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames, cutoff_third=4.5)  # three shells

shapes = line_shapes(constants, [300.0, 900.0], mesh=11, path="fcc")

with plot.style():
    fig, axes = plot.figure("double", ncols=2, sharey=True)
    for ax, temperature in zip(axes, shapes.temperatures):
        plot.phonon_spectral_function(shapes, ax=ax, temperature=temperature, vmax=5.0)
        ax.set_title(f"{temperature:g} K")
    plot.save(fig, "images/line-shapes", formats=("png",))
```

![Spectral function of the phonons of copper at 300 and 900 K](images/line-shapes.png)

*The spectral function of copper with `EAM.zhou`, summed over the modes. At 300 K the
longitudinal modes near X and L are already broad. At 900 K all lines are about three times
as wide and lie at lower frequencies.*

To look at single modes, give the wave vectors with `q`. This is the point L, with a finer
mesh:

```python
at_l = line_shapes(constants, [300.0, 600.0, 900.0], mesh=19, q=[0.5, 0.5, 0.0])
at_l.frequencies[0]  # THz: 3.07, 3.07 and 8.39
at_l.gamma[:, 0, 2]  # half widths of the highest mode in THz: 0.17, 0.33, 0.49
at_l.shift_bubble[:, 0, 2]  # its shifts in THz: -0.10, -0.19, -0.28

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    plot.phonon_line_shape(at_l, 0, 0, ax=left)
    plot.phonon_line_shape(at_l, 0, 2, ax=right)
    plot.save(fig, "images/line-shape-modes", formats=("png",))
```

![Line shapes of a transverse and the longitudinal mode at L](images/line-shape-modes.png)

*A transverse mode (left) and the longitudinal mode (right) of copper at L. The dotted line is
the harmonic frequency. The transverse line stays close to a Lorentzian. The longitudinal line
gets a second maximum when the crystal is hot, which a width and a shift alone cannot describe.*

!!! warning "This is not the whole shift"
    `shift_bubble` contains only one of three contributions to the shift. The other two are
    usually as large and may have the opposite sign, so do not compare `shift_bubble` alone with
    an experiment. See [what the shift contains](#what-the-shift-contains). The widths do
    not have this problem.

## Parameters

`line_shapes(constants, temperatures, *, mesh, q=None, path=None, points=51, step=None, sigma=None, phonons=None, symmetry=None, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `constants` | `ForceConstants` | | | the second and third order force constants of the crystal, for example from [`force_constants`](force-constants.md) with `cutoff_third`. The crystal must be periodic in every direction, and each atom needs an element or a mass |
| `temperatures` | float64 or (T,) float64 | | K | the temperatures. At 0 K the zero-point motion remains |
| `mesh` | int32 or (3,) int32 | | | the mesh of the phonons that those at your wave vectors scatter with: the number of wave vectors along each reciprocal lattice vector |
| `q` | (3,) or (Q, 3) float64 | `None` | | the wave vectors, in units of the reciprocal lattice vectors of the cell. They do not have to be on the mesh |
| `path` | str or sections | `None` | | a path instead of `q`, as for [`band_structure`](phonons.md#band-structures). Give either `q` or `path` |
| `points` | int32 | 51 | | the number of wave vectors on each line of the path, including both ends |
| `step` | float64 or `None` | `None` | THz | the spacing of the frequencies at which the self energy is computed. `None` means the highest frequency of the crystal divided by 200, and at most a fifth of `sigma` |
| `sigma` | float64 or `None` | `None` | THz | the width of the Gaussians that replace the conservation of energy. By default MDAPY uses the linear tetrahedron method, [as for the thermal conductivity](thermal-conductivity.md#conservation-of-energy) |
| `phonons` | `Phonons` or `None` | `None` | | phonons of the same cell to use instead of those of the second order, for example those of a polar crystal |
| `symmetry` | bool or `None` | `None` | | whether to compute only the scatterings that the symmetry of the crystal does not relate to each other. `None` means `True` |
| `progress` | callable | `None` | | called as `progress(done, total)` with the number of finished wave vectors |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which raises `Cancelled` |

**Convergence.** As for the thermal conductivity, converge `mesh`, and `cutoff_third` and the
supercell of the force constants. For the longitudinal mode at L above at 300 K, `gamma` is
0.164, 0.166, 0.167 and 0.170 THz with a mesh of 11, 15, 19 and 27, and `shift_bubble` is
−0.096, −0.104, −0.101 and −0.098 THz. The default `step` changes the shift by much less than
the mesh does.

**Time.** On an Apple M5 with 10 cores and a mesh of 19, copper takes 0.1 s at L and 0.5 s at a
wave vector without symmetry, where more scatterings differ. The path above, with 306 wave vectors
and a mesh of 11, takes 9 s. With `sigma=0.2` it takes 1.3 s.

**Polar crystals.** Pass phonons with the [non-analytic
correction](phonons.md#polar-crystals), such as
`phonons=constants.phonons().with_dielectric(epsilon, born_charges)`. On a path, the modes
at Γ are then those of the direction from which the path reaches Γ, including the
longitudinal optical mode. With `q=[0, 0, 0]` there is no direction, so you get the transverse
modes only. Give a point close to Γ, such as `[0.001, 0, 0]`, to see the longitudinal one.

## Results

`line_shapes` returns a `PhononLineShapes`. In the table, T is the number of temperatures, Q
the number of wave vectors, n the number of atoms of the cell and F the number of frequencies
of `grid`. All arrays are read-only.

| Attribute or method | Type | Unit | Meaning |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | the temperatures |
| `q` | (Q, 3) float64 | | the wave vectors, in units of the reciprocal lattice vectors of the cell |
| `frequencies` | (Q, 3n) float64 | THz | the harmonic frequencies, ascending at each wave vector |
| `gamma` | (T, Q, 3n) float64 | THz | Γ at the harmonic frequency, which is **half** the full width of the line at half of its height. It is the same as `gamma` of [`ThermalConductivity`](thermal-conductivity.md#results) |
| `shift_bubble` | (T, Q, 3n) float64 | THz | Δ at the harmonic frequency: the shift of the line by the bubble alone |
| `grid` | (F,) float64 | THz | the frequencies of `self_energy`, equally spaced from zero to above twice the highest frequency of the crystal |
| `self_energy` | (T, Q, 3n, F) complex128 | THz | the self energy Δ(ν) − iΓ(ν) of each mode at each frequency ν of `grid` |
| `distances` | (Q,) float64 or `None` | 1/Å | the distance of each wave vector along the path. `None` with `q` |
| `labels` | tuple of (float64, str) | 1/Å | the distance and the label of each special point of the path |
| `spectral(frequencies=None, *, broadening=0.0)` | (T, Q, 3n, M) float64 | 1/THz | the spectral function of each mode at M frequencies, by default those of `grid` |

**The full width** that an experiment reports is `2 * gamma`, and the lifetime is
1/(4π `gamma`), in ps.

**Reading a line.** If the self energy hardly changes across the line, the line is a
Lorentzian around `frequencies + shift_bubble` with the half width `gamma`. If it does change,
as for the longitudinal mode above, the line is not symmetric and may have several maxima. Then
use `spectral`.

**The spectral function** of each mode integrates to one from zero to infinity. A mode can
shift and broaden, but it cannot lose weight. This makes a good check of your frequencies: if
the sum over them times their spacing is not one, they are too coarse for the line, or do
not reach far enough. `broadening` is the half width of a Lorentzian that the spectral function
is convolved with, for example the resolution of an instrument. It keeps the integral. Without
it, a mode that hardly scatters has a line narrower than any grid, and a mode that does not
scatter at all has no visible line. The transverse mode at L is such a mode at 0 K, because no
two other phonons add up to both its frequency and its wave vector.

**Modes of the same frequency** share the mean of their self energies. MDAPY neglects that the
scattering can mix modes of different frequencies at the same wave vector. This is a good
approximation as long as the lines are narrower than the distance between them. Modes of zero
or imaginary frequency, such as the acoustic modes at Γ, have zeros everywhere.

**Unstable modes.** If the bubble is so strong that ν² + 2ν Δ(0) is negative for a mode of
harmonic frequency ν, third order alone makes the crystal unstable, and `spectral` gives a
warning. If the real crystal is stable, it is the fourth order that keeps it so, and a line
without the fourth order has no meaning.

## What the shift contains

At the lowest order, three effects move the frequency of a phonon:

- **the bubble**: the phonon decays into two others, or merges with another one, and returns. It
  comes from the third order force constants, and is `shift_bubble`. It is the only one that
  depends on the frequency, and the only one with a width. Below all frequencies at which the
  mode scatters it is negative.
- **the loop**: the phonon moves in the mean field of the vibrations of all atoms. It comes from
  the fourth order force constants. It does not depend on the frequency, and is often positive.
  MDAPY does not include it here.
- **the thermal expansion**: at a finite temperature the crystal has another volume, and
  the force constants change with the volume. To include it, compute the force constants at the
  lattice constant of the temperature, for example from the [quasi-harmonic
  approximation](quasi-harmonic.md).

If the second order force constants, or the `phonons` that you pass, come from self-consistent
phonons at the temperature, the loop is already in the harmonic frequencies. The bubble
is then what remains to be added. Phonons [fitted to molecular
dynamics](thermal-phonons.md) are different: their frequencies already contain the bubble at
zero frequency too, so adding `shift_bubble` counts most of it twice.

Isotopes and alloying atoms also broaden the lines. `line_shapes` does not include them. On the
mesh, [`thermal_conductivity`](heat-transport.md#masses) returns their contribution as
`gamma_masses`, which adds to `gamma`.

## Plotting

`plot.phonon_spectral_function(shapes, *, ax=None, temperature=None, frequencies=None,
broadening=0.03, vmax=None, cmap="viridis")` draws the spectral function along a path as a map,
summed over the modes. `temperature` is one of `shapes.temperatures`, by default the first.
`vmax` is the value of the last color. The narrow lines near Γ have very high maxima, so a
`vmax` far below them shows the other modes better. `broadening` keeps narrow lines from
falling between two frequencies of the map.

`plot.phonon_line_shape(shapes, q, mode, *, ax=None, frequencies=None, broadening=0.0)` draws the
line of one mode at every temperature. `q` and `mode` are indices into `shapes.frequencies`.

## Errors

`line_shapes` raises `InvalidParameter` when

- the force constants have no third order;
- the box is not periodic in every direction. [Sheets](sheets.md) are not supported;
- an atom has neither element nor mass;
- a temperature is negative, `sigma` or `step` is not positive, or `mesh` does not consist of
  positive integers;
- both or neither of `q` and `path` are given, `q` is not a list of wave vectors, or
  [`band_structure`](phonons.md#band-structures) would refuse the path;
- `phonons` are those of another cell.

`spectral` raises it when the frequencies are not a list of numbers or `broadening` is negative.
The two plotting functions raise it for a temperature that was not computed, and for a map
without a path.

`line_shapes` raises `Cancelled` when it is cancelled.

## Definition

The self energy of the mode $\lambda$ by the bubble at the angular frequency $\omega$ is
$\Delta_\lambda(\omega) - i\Gamma_\lambda(\omega)$, with

$$
\Gamma_\lambda(\omega) = \frac{18\pi}{\hbar^2} \sum_{\lambda'\lambda''}
\left|\Phi_{-\lambda\lambda'\lambda''}\right|^2
\Big[(n_{\lambda'} + n_{\lambda''} + 1)\,\delta(\omega - \omega_{\lambda'} - \omega_{\lambda''})
+ (n_{\lambda'} - n_{\lambda''})\big(\delta(\omega + \omega_{\lambda'} - \omega_{\lambda''})
- \delta(\omega - \omega_{\lambda'} + \omega_{\lambda''})\big)\Big]
$$

for $\omega > 0$ ([Maradudin and Fein (1962)](../reference/references.md#maradudin1962)). The
symbols are those of the [thermal conductivity](thermal-conductivity.md#definition), where
$\Gamma_\lambda$ is this function at $\omega = \omega_\lambda$. It is odd in $\omega$. The real
part follows from it by the Kramers–Kronig relation

$$
\Delta_\lambda(\omega) = -\frac{1}{\pi}\, \mathrm{P}\!\!\int_{-\infty}^{\infty}
\frac{\Gamma_\lambda(\omega')}{\omega' - \omega}\, d\omega' ,
$$

where P is the principal value. The spectral function is

$$
A_\lambda(\omega) = \frac{1}{\pi}\,
\frac{4\,\omega\,\omega_\lambda \Gamma_\lambda(\omega)}
{\big[\omega^2 - \omega_\lambda^2 - 2\omega_\lambda \Delta_\lambda(\omega)\big]^2
+ 4\,\omega_\lambda^2\, \Gamma_\lambda(\omega)^2},
\qquad \int_0^\infty A_\lambda(\omega)\, d\omega = 1 .
$$

The integral is exactly one for every self energy that obeys the Kramers–Kronig relation, unless
it makes the mode unstable. This $A_\lambda$ is the spectrum of the velocities of the mode. The
spectrum of its displacements, which other programs also call the spectral function, is
$A_\lambda(\omega)\,\omega_\lambda/\omega$, and its integral is only close to one. The
intensity of one-phonon neutron scattering that creates a phonon is proportional to
$A_\lambda(\omega)\,[n(\omega) + 1]/\omega$, with the Bose–Einstein occupation $n$.

`gamma`, `shift_bubble`, `grid` and `self_energy` are these quantities divided by 2π.

**In numbers.** MDAPY computes $\Gamma_\lambda$ at the frequencies of `grid` and takes it as
straight lines between them. With tetrahedra, each value is the mean of $\Gamma_\lambda$ over
the frequencies around it, weighted by a triangle that falls to zero at the next frequencies of
`grid`. The integral of $\Gamma_\lambda$ is then exact however narrow its peaks are. `gamma` is
computed at the harmonic frequency itself, without this mean. The principal value of straight
lines has a closed form, so the real part has no further error, and $\Delta_\lambda$ and
$\Gamma_\lambda$ obey the Kramers–Kronig relation exactly. This is why MDAPY transforms
$\Gamma_\lambda$ instead of summing $1/(\omega - \omega')$ over the mesh: such a sum
diverges wherever two frequencies meet, and needs a small artificial width.

!!! quote "Please cite"

    [Togo et al. (2015)](../reference/references.md#togo2015), for the tetrahedra and the
    strength of the scattering.
