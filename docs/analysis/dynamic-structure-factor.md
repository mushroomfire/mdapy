# Dynamic structure factor

Neutron and X-ray scattering experiments measure the dynamic structure factor S(q, ν): how
strongly the density of the atoms fluctuates at a wave vector q and a frequency ν. This
analysis computes it from a trajectory, together with the intermediate scattering
functions in time and the spectra of the longitudinal and transverse currents. In a
crystal these functions show the phonons at the temperature of the run, with their widths.
In a liquid or a glass they show sound and relaxation.

In MDAPY it is the class `DynamicStructureFactor`. It computes the functions at the wave
vectors of the box, which you choose with `WaveVectors`. The example uses aluminium at 300
K, along the path of its band structure:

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

*The spectra of the currents of aluminium at 300 K, along (a) and across (b) the wave
vector. The lines are the phonons of the crystal at rest. Each map shows the branches that
move the atoms in its direction. Away from the symmetry lines a branch appears in both.
The box has only a few points on the path. Each column is one of them, and reaches halfway
to its neighbors.*

**Use the currents for phonons.** In the first zone, `s` shows only the longitudinal part,
divided by the square of the frequency. Transverse modes appear in `s` only at wave
vectors in other zones.

## Liquids and glasses

In a liquid only the length of the wave vector matters, and `WaveVectors.shells` selects
the wave vectors by their length. The example uses liquid argon. Near the first peak of
S(q) it also computes `incoherent`, the correlation of each atom with itself:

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

*Liquid argon at 120 K. a: S(q, ν). The broad line at zero frequency comes from the
diffusion of the atoms, and is narrowest at the first peak of S(q). b: The intermediate
scattering functions at this peak. In the first ps the structure relaxes more slowly than
the single atoms leave their places. Beyond 5 ps the coherent function is noise around
zero, because it is an average over ten wave vectors only, while the incoherent one is an
average over every atom.*

**Slow relaxation.** The lags are equally spaced, from the time between frames to 1.5 /
`resolution`. With L lags, `incoherent` stores the positions of 2L frames, which is 48 N L
bytes. For ten thousand atoms and L = 4000 this is 1.9 GB, and covers 3.6 decades of time,
such as 0.1 to 400 ps with `resolution=0.00375`. For the slow relaxation of a glass over
more decades, analyze the runs twice: with frames close together for the short times, and
with frames far apart for the long ones. `run[::100]` selects such frames from a list or a
[`Trajectory`](../structures/trajectory.md).

## Wave vectors

In a periodic box these functions are defined only at the wave vectors that fit the box. A
path through the zone therefore has more points in a longer box. `WaveVectors` contains
the wave vectors in groups, and the results are averages over each group.

| Create with | Selects |
|---|---|
| `WaveVectors.path(system, cell, path="auto", *, symmetry=False)` | the wave vectors of the box of `system` on a path through the zone of `cell`, where the box is a supercell of the cell. `path` is as in [`band_structure`](../properties/phonons.md): `"auto"`, `"sc"`, `"fcc"`, `"bcc"`, `"hexagonal"`, or sections of labeled points. `symmetry` averages each wave vector over those that the symmetry of the cell relates to it, which improves the statistics 3 to 24 times |
| `WaveVectors.shells(system, q_max, bins=50, *, q_min=0.0, most=50, seed=1)` | the wave vectors with a length from `q_min` to `q_max` (1/Å), in bins of their length. A bin has at most `most` of them, drawn at random; `most=None` takes all |
| `WaveVectors.points(system, q, *, cell=None)` | the (Q, 3) wave vectors that you give, in 1/Å, or in units of the reciprocal lattice vectors of `cell` |

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `length` | (Q,) float64 | 1/Å | the length of the wave vectors of each group, in a shell their mean length |
| `q` | (Q, 3) float64 or None | 1/Å | the wave vectors; `None` for shells |
| `reduced` | (Q, 3) float64 or None | | the wave vectors in units of the reciprocal lattice vectors of the cell, as `Phonons.frequencies` takes them |
| `distances`, `labels` | (Q,) float64, tuple, or None | 1/Å | the position of each wave vector along the path, and the special points, as in a `BandStructure` |
| `indices`, `group`, `counts` | (W, 3), (W,), (Q,) int64 | | every wave vector in units of those of the box, its group, and the size of each group |

The box need not be an exact supercell of `cell`: a strain of up to 5 % is accepted, for
example from thermal expansion.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `waves` | `WaveVectors` | | | the wave vectors |
| `resolution` | float64 | `0.2` | THz | the full width at half maximum of the Gaussian that broadens the spectra; the correlations are computed up to a lag of 1.5 / `resolution` |
| `currents` | bool | `False` | | also compute the longitudinal and transverse currents, from the velocities |
| `incoherent` | bool | `False` | | also compute the correlation of each atom with itself. Use it for a few wave vectors only, because each needs a Fourier transform per atom |

`compute(*runs, interval=None, progress=None, cancel=None)` takes the frames of one run or
of several as [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) does.
The advice there on [how to run](velocity-autocorrelation.md#how-to-run) also holds here.
It covers the time between frames, the length and number of runs, the ensemble and the
drift.

The box must be that of `waves` and must not change. After a run at constant pressure,
record the frames in the mean box. The positions may be wrapped or not.

## Results

`compute` returns a `DynamicStructureFactorResult`, here for Q groups of wave vectors, and
L + 1 lags and frequencies:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `waves` | `WaveVectors` | | the wave vectors |
| `times` | (L + 1,) float64 | ps | the lags |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | the frequency ν, not 2πν, and the energy hν |
| `f` | (Q, L + 1) float64 | | F(q, t), not broadened; `f[:, 0]` is the [static structure factor](structure-factor.md) |
| `s` | (Q, L + 1) float64 | 1/THz | S(q, ν), which is the same at −ν, so that twice its integral is `f[:, 0]` |
| `partial_f`, `partial_s` | dict | | the contributions of each pair of elements; the total is the sum of (a, a) and twice (a, b) |
| `longitudinal`, `transverse` | (Q, L + 1) float64 or None | Å²/ps² per THz | the spectra of the currents along **q**, and across it for one of the two directions; NaN at q = 0 |
| `longitudinal_f`, `transverse_f` | (Q, L + 1) float64 or None | Å²/ps² | the correlations of the currents in time |
| `incoherent`, `incoherent_f` | (Q, L + 1) float64 or None | 1/THz, | the incoherent S(q, ν), and the self intermediate scattering function, which is 1 at t = 0 |
| `partial_incoherent`, `partial_incoherent_f` | dict | | the same two for each element, per atom of that element |
| `f_error`, `s_error`, `longitudinal_error`, `transverse_error`, `incoherent_error` | (Q, L + 1) float64 or None | | standard errors, computed as for the [velocities](velocity-autocorrelation.md#results) and somewhat too small at ν = 0; `incoherent_error` is the error of `incoherent_f` |
| `fractions`, `num_frames`, `num_blocks` | dict, int32, int32 | | the fraction of each element, the number of frames read, and the number of blocks used for the errors |

**As an experiment sees it.** `result.weighted("neutron")` returns S(q, ν) with each pair
of elements multiplied by their coherent scattering lengths, in fm² per THz and atom.
`result.weighted("xray")` uses the form factors at each length, in electrons² per THz and
atom. `weights={"H": 6.6681}` replaces the weight of some elements, as for [total
scattering](total-scattering.md).

## Errors

`WaveVectors` raises `InvalidParameter`

- when the box is not periodic;
- when the box is not a supercell of the cell;
- when a wave vector that you give does not fit the box; the message contains the nearest
  one that does;
- when no wave vector is on the path or in the range.

`compute` raises `InvalidParameter` when the box changes or is not that of `waves`, and in
the same cases as [`VelocityAutocorrelation`](velocity-autocorrelation.md#errors). It
raises `MissingProperty` when the frames have no `velocities` and `currents` is `True`.
`weighted` raises `MissingProperty` when the frames had no elements.

## Definition

Let $\rho_a(\mathbf q, t) = \sum_{j \in a} e^{-i \mathbf q \cdot \mathbf r_j(t)}$ be the
density of element $a$, and
$\mathbf j(\mathbf q, t) = \sum_j \mathbf v_j\, e^{-i \mathbf q \cdot \mathbf r_j(t)}$ the
current. Every frame is a time origin [(Van Hove
1954)](../reference/references.md#vanhove1954), and

$$
F_{ab}(\mathbf q, t) = \frac 1N \operatorname{Re} \langle \rho_a(\mathbf q, t_0 + t)\,
\rho_b^*(\mathbf q, t_0) \rangle , \qquad
S_{ab}(\mathbf q, \nu) = \int_{-\infty}^{\infty} F_{ab}(\mathbf q, t)\, w(t) \cos(2\pi\nu t)\, dt ,
$$

where $w$ is the Gaussian of the resolution, as for the
[velocities](velocity-autocorrelation.md#definition).

**Currents.** The currents are correlated in the same way, along $\hat{\mathbf q}$ and
across it, where the sum over the two directions is halved. At $t = 0$ both are
$k_B T / m$ for one element. The longitudinal spectrum is
$C_L(\mathbf q, \nu) = (2\pi\nu / q)^2 S(\mathbf q, \nu)$.

**Incoherent part.** It is
$F_s = \frac 1N \sum_j \langle e^{-i \mathbf q \cdot (\mathbf r_j(t_0 + t) - \mathbf r_j(t_0))} \rangle$.

**Quantum corrections.** The motion is classical, so S(q, ν) is even in ν. A quantum
harmonic mode differs in two ways. With $x = h\nu / k_B T$, its mean square displacement
is $\frac x2 \coth \frac x2$ times the classical one. Its scattering with loss and with
gain of the energy hν is in the ratio $e^x$ to 1. The classical spectrum multiplied by
$x / (1 - e^{-x})$ is therefore what neutrons that lose the energy hν measure for one
phonon. This factor is not exact beyond harmonic modes, and MDAPY does not apply it.

## Checks

- **Phonons.** We moved a harmonic crystal of two elements by its own
  [phonons](../properties/phonons.md) and compared the frequencies and the density of
  states. The longitudinal lines are within 0.01 THz at every wave vector tested. The
  density of states differs by less than 1 % of its integral.
- **Static structure factor.** F(q, 0) equals the direct
  [`StructureFactor`](structure-factor.md) of the same frames to 10⁻¹¹.
- **Known solutions.** An ideal gas yields $e^{-q^2 k_B T t^2 / 2m}$, and Langevin
  particles yield $e^{-t/\tau}$, within the errors.
- **Another program.** [dynasor](https://dynasor.materialsmodeling.org) [(Berger et al.
  2025)](../reference/references.md#berger2025) computes the same functions from the same
  frames to 10⁻⁹. It counts a pair of elements in both orders, and uses 2πν.

## See also

- [Spin structure factor](spin-structure-factor.md) is the same analysis for magnetic
  moments.
- [Structure factor](structure-factor.md) and [total scattering](total-scattering.md)
  describe the structure without the time.
- [Velocity autocorrelation](velocity-autocorrelation.md) describes the motion of the
  atoms without resolving the wave vectors.
- [Phonons at finite temperature](../properties/thermal-phonons.md) fits force constants
  to a run.
