# Dynamic structure factor

`DynamicStructureFactor` gives how the density of the atoms of a trajectory moves at the
wave vectors of its box: the intermediate scattering functions in time and the dynamic
structure factor S(q, ν) in frequency, which neutrons and X-rays measure, with the spectra
of the longitudinal and transverse currents. In a crystal they show the phonons at the
temperature of the run, with their widths; in a liquid or a glass, sound and relaxation.

Aluminium at 300 K along the path of its band structure:

```python
from mdapy.analysis import DynamicStructureFactor, WaveVectors
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import MolecularDynamics

potential = EAM.zhou(["Al"])
crystal = build_crystal("fcc", 4.07, elements="Al", repeat=(8, 8, 8))  # 2048 atoms
cell = primitive_cell(build_crystal("fcc", 4.07, elements="Al"))

waves = WaveVectors.path(crystal, cell, "fcc", symmetry=True)  # those that fit the box
analysis = DynamicStructureFactor(waves, resolution=0.3, currents=True)

with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(
        1000,
        ensemble="nvt",
        temperature=300,
        thermostat="langevin",
        keep_momentum=True,
        seed=1,
    )
    result = analysis.compute(md.iterate(8000, save_every=10))  # as the run goes

result.s  # (wave vectors, frequencies) in 1/THz
result.longitudinal, result.transverse  # Å²/ps² per THz
```

```python
from mdapy.visualization import plot

bands = phonons(cell, potential).band_structure("fcc")
with plot.style():
    fig, axes = plot.figure("double", 65, nrows=1, ncols=2)
    for ax, name, label in zip(axes, ("longitudinal", "transverse"), "ab"):
        plot.dynamic_structure_factor(result, name, ax=ax, log=True)
        plot.band_structure(bands, ax=ax, color="w")
        ax.set_ylim(0, 11)
        plot.panel_label(ax, label)
    plot.save(fig, "images/dynamic-structure-factor", formats=("png",))
```

![Maps of the longitudinal and transverse current spectra of aluminium at 300 K along the path of its band structure, with the phonons at rest as lines](images/dynamic-structure-factor.png)

*The spectra of the currents along (a) and across (b) the wave vector, with the phonons of the
crystal at rest as lines. Each shows the branches that move the atoms its way, and off
the symmetry lines both do. The box holds few points of the path: each column is one of them,
as wide as half the way to its neighbors.*

`s` itself shows the longitudinal part only in the first zone, divided by the square of
the frequency: for phonons look at the currents. Transverse modes appear in `s` in other
zones, at wave vectors beyond the first.

## Liquids and glasses

`WaveVectors.shells` takes the wave vectors by their length alone. Liquid argon, with the
part of each atom with itself, `incoherent`, near the first peak of S(q):

```python
from mdapy.calculators import LennardJones

liquid = build_crystal("fcc", 5.70, elements="Ar", repeat=(5, 5, 5))
argon = LennardJones((0.0104, 3.40), 8.5)
shells = WaveVectors.shells(liquid, q_max=3.0, bins=25, most=20)
peak = WaveVectors.shells(liquid, q_min=1.8, q_max=2.1, bins=1, most=10)

with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(300, seed=1)
    md.run(
        2000,
        ensemble="nvt",
        temperature=120,
        thermostat="langevin",
        keep_momentum=True,  # the liquid must not drift
        seed=1,
    )
    frames = list(md.iterate(12000, save_every=10))  # 60 ps, every 0.05 ps

sound = DynamicStructureFactor(shells, resolution=0.15).compute(frames)
own = DynamicStructureFactor(peak, resolution=0.15, incoherent=True).compute(frames)
```

```python
with plot.style():
    fig, (a, b) = plot.figure("double", 65, nrows=1, ncols=2)
    plot.dynamic_structure_factor(sound, ax=a, log=True)
    a.set_ylim(0, 3)
    b.semilogx(own.times[1:], own.f[0, 1:] / own.f[0, 0], label="F(q, t) / S(q)")
    b.semilogx(own.times[1:], own.incoherent_f[0, 1:], label="incoherent")
    b.set(xlabel="time (ps)", ylabel="intermediate scattering")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/dynamic-structure-factor-liquid", formats=("png",))
```

![S(q, ν) of liquid argon, and its coherent and incoherent intermediate scattering functions at the first peak](images/dynamic-structure-factor-liquid.png)

*a: S(q, ν) of liquid argon at 120 K. The broad line at zero is that of atoms which
diffuse, narrowest at the first peak of S(q). b: At the peak, the structure relaxes
more slowly than the single atoms leave their places in the first ps. Beyond 5 ps the
coherent function is noise about zero: it has ten wave vectors to average over, the
incoherent one every atom.*

The lags are equally spaced, from the time between frames to 1.5 / `resolution`, and
the memory of `incoherent` grows with their number L: the positions of 2L frames, 48 N L bytes.
Ten thousand atoms and L = 4000 take 1.9 GB and reach 3.6 decades of time, such as 0.1 to
400 ps with `resolution=0.00375`. The slow relaxation of a glass over more decades takes
runs analysed twice, with frames close together for the short times and far apart for the
long ones: `run[::100]` of a list or a [`Trajectory`](../structures/trajectory.md).

## Wave vectors

A periodic box has only the wave vectors that fit it, and only at those are these functions
defined: a path has as many points as the box is long. `WaveVectors` holds them in groups,
over which the results are averaged.

| Make with | Gives |
|---|---|
| `WaveVectors.path(system, cell, path="auto", *, symmetry=False)` | those of the box of `system` that lie on a path through the zone of `cell`, of which the box is a supercell. `path` as in [`band_structure`](../properties/phonons.md): `"auto"`, `"sc"`, `"fcc"`, `"bcc"`, `"hexagonal"`, or sections of labeled points. `symmetry` averages each over those the symmetry of the cell relates to it, 3 to 24 times the statistics |
| `WaveVectors.shells(system, q_max, bins=50, *, q_min=0.0, most=50, seed=1)` | those from `q_min` to `q_max` (1/Å) in bins of their length, at most `most` in a bin, drawn at random; `most=None`, all |
| `WaveVectors.points(system, q, *, cell=None)` | (Q, 3) given ones in 1/Å, or in units of the reciprocal lattice vectors of `cell` |

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `length` | (Q,) float64 | 1/Å | the length of each group, the mean in a shell |
| `q` | (Q, 3) float64 or None | 1/Å | the wave vectors; None for shells |
| `reduced` | (Q, 3) float64 or None | | the same in units of the reciprocal lattice vectors of the cell, as `Phonons.frequencies` takes them |
| `distances`, `labels` | (Q,) float64, tuple, or None | 1/Å | the place of each along the path and the special points, as in a `BandStructure` |
| `indices`, `group`, `counts` | (W, 3), (W,), (Q,) int64 | | every wave vector in units of those of the box, its group, and the size of each group |

A box at the density of the temperature may differ from the supercell of `cell` by a strain of up to 5 %.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `waves` | `WaveVectors` | | | the wave vectors |
| `resolution` | float64 | `0.2` | THz | the full width at half maximum of the Gaussian that broadens the spectra; the lags reach 1.5 / `resolution` |
| `currents` | bool | `False` | | the longitudinal and transverse currents too, from the velocities |
| `incoherent` | bool | `False` | | the part of each atom with itself too: for a few wave vectors, as each costs a Fourier transform per atom |

`compute(*runs, interval=None, progress=None, cancel=None)` takes the frames of a run or of several
as [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) does, and what that
page says of the time between frames, the length and the number of runs, the ensemble and the
drift holds here. The box must be that of `waves` and stay as it is: after a run at constant pressure,
record in the mean box. Positions may be wrapped or not.

## Results

A `DynamicStructureFactorResult`, for Q groups of wave vectors and L + 1 lags and frequencies:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `waves` | `WaveVectors` | | the wave vectors |
| `times` | (L + 1,) float64 | ps | the lags |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | ν, not 2πν, and hν |
| `f` | (Q, L + 1) float64 | | F(q, t), not broadened; `f[:, 0]` is the [static structure factor](structure-factor.md) |
| `s` | (Q, L + 1) float64 | 1/THz | S(q, ν), the same at −ν: twice its integral is `f[:, 0]` |
| `partial_f`, `partial_s` | dict | | the parts of each pair of elements; the whole is the sum of (a, a) and twice (a, b) |
| `longitudinal`, `transverse` | (Q, L + 1) float64 or None | Å²/ps² per THz | the spectra of the currents along **q** and, for each direction, across it; NaN at q = 0 |
| `longitudinal_f`, `transverse_f` | (Q, L + 1) float64 or None | Å²/ps² | their correlations in time |
| `incoherent`, `incoherent_f` | (Q, L + 1) float64 or None | 1/THz, | the incoherent S(q, ν), and the self intermediate scattering function, 1 at t = 0 |
| `partial_incoherent`, `partial_incoherent_f` | dict | | those of each element, per atom of it |
| `f_error`, `s_error`, `longitudinal_error`, `transverse_error`, `incoherent_error` | (Q, L + 1) float64 or None | | standard errors, as for the [velocities](velocity-autocorrelation.md#results), somewhat small at ν = 0; `incoherent_error` is that of `incoherent_f` |
| `fractions`, `num_frames`, `num_blocks` | dict, int32, int32 | | the fraction of each element, the frames read, the blocks behind the errors |

`result.weighted("neutron")` gives S(q, ν) as neutrons see it, in fm² per THz and atom, each pair of elements
times their coherent scattering lengths, and `result.weighted("xray")` as X-rays do, in electrons²
per THz and atom, with the form factors at each length; `weights={"H": 6.6681}` replaces some, as for
[total scattering](total-scattering.md).

## Errors

| Raised | When |
|---|---|
| `InvalidParameter` | a wave vector does not fit the box, whose nearest one the message gives; the box is no supercell of the cell, not periodic, changes, or is not that of `waves`; no wave vector lies on the path or in the range; and as for [`VelocityAutocorrelation`](velocity-autocorrelation.md#errors) |
| `MissingProperty` | `currents` without `velocities`, or `weighted` without elements |
| `Cancelled` | the calculation was cancelled |

## Definition

With $\rho_a(\mathbf q, t) = \sum_{j \in a} e^{-i \mathbf q \cdot \mathbf r_j(t)}$ and
$\mathbf j(\mathbf q, t) = \sum_j \mathbf v_j\, e^{-i \mathbf q \cdot \mathbf r_j(t)}$, every
frame a time origin [(Van Hove 1954)](../reference/references.md#vanhove1954),

$$
F_{ab}(\mathbf q, t) = \frac 1N \operatorname{Re} \langle \rho_a(\mathbf q, t_0 + t)\,
\rho_b^*(\mathbf q, t_0) \rangle , \qquad
S_{ab}(\mathbf q, \nu) = \int_{-\infty}^{\infty} F_{ab}(\mathbf q, t)\, w(t) \cos(2\pi\nu t)\, dt ,
$$

with the Gaussian $w$ of the resolution of the [velocities](velocity-autocorrelation.md#definition).
The currents are correlated in the same way, along $\hat{\mathbf q}$ and, halved, across it;
at $t = 0$ both are $k_B T / m$ for one element, and
$C_L(\mathbf q, \nu) = (2\pi\nu / q)^2 S(\mathbf q, \nu)$. The incoherent part is
$F_s = \frac 1N \sum_j \langle e^{-i \mathbf q \cdot (\mathbf r_j(t_0 + t) - \mathbf r_j(t_0))} \rangle$.

The motion is classical: S(q, ν) is even in ν. With $x = h\nu / k_B T$, the mean square
displacement of a quantum harmonic mode is $\frac x2 \coth \frac x2$ times the classical one, and
its scattering divides between loss and gain of the energy hν as $e^x$ to 1. The classical
spectrum times $x / (1 - e^{-x})$ is then what neutrons that lose hν see of one phonon; it
is not exact beyond harmonic modes, and MDAPY does not apply it.

## Checks

- Against the frequencies and the density of states of [phonons](../properties/phonons.md): in
  a harmonic crystal of two elements moved by its own phonons, the longitudinal lines lie
  within 0.01 THz at every wave vector tested, and the density of states differs by less
  than 1 % of its integral.
- F(q, 0) is the direct [`StructureFactor`](structure-factor.md) of the same frames to 10⁻¹¹.
- An ideal gas gives $e^{-q^2 k_B T t^2 / 2m}$, and Langevin particles $e^{-t/\tau}$, within the errors.
- [dynasor](https://dynasor.materialsmodeling.org)
  [(Berger et al. 2025)](../reference/references.md#berger2025) gives the same functions to
  10⁻⁹ from the same frames. It counts both orders in a pair of elements and gives 2πν.

## See also

- [Spin structure factor](spin-structure-factor.md): the same of magnetic moments.
- [Structure factor](structure-factor.md) and [total scattering](total-scattering.md): without the time.
- [Velocity autocorrelation](velocity-autocorrelation.md): the sum over every wave vector.
- [Phonons at finite temperature](../properties/thermal-phonons.md): force constants from a run.
