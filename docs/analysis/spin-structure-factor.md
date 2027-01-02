# Spin structure factor

Neutrons also scatter from the magnetic moments of a crystal. The dynamic structure factor
S(q, ν) of the moments tells how they fluctuate at a wave vector q and a frequency ν. Its
lines are the spin waves, or magnons, at the temperature of the run, with their widths.
This analysis computes it from a trajectory with moments, such as one from [spin-lattice
MD](../simulation/spin-lattice.md) or from any program that writes the moments as vectors.
For the spin waves of moments at rest, without a simulation, use [linear spin-wave
theory](../properties/spin-waves.md).

In MDAPY it is the class `SpinStructureFactor`. The example compares a ferromagnet and an
antiferromagnet at 20 K. They are the same crystal, and only the sign of the exchange
between nearest neighbors differs. The atoms are held in place here. The analysis works in
the same way for moving atoms:

```python
import numpy as np

from mdapy.analysis import SpinStructureFactor, WaveVectors
from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian
from mdapy.properties.phonons import primitive_cell
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, SpinLangevin

a, moment = 2.87, 2.2  # Å, μB
crystal = build_crystal("bcc", a, elements="Fe", repeat=(6, 6, 6))  # 432 atoms
cell = primitive_cell(build_crystal("bcc", a, elements="Fe"))
waves = WaveVectors.path(crystal, cell, "bcc", symmetry=True)
corner = np.round(2 * crystal["positions"][:, 0] / a) % 2 == 0  # one sublattice
hold = Hold(np.ones(len(crystal), dtype=bool))

results = {}
for name, first in (("ferromagnet", 0.002), ("antiferromagnet", -0.002)):
    # J of the first and the second neighbors in eV, at their distances in Å
    spins = SpinHamiltonian(([a * np.sqrt(3) / 2, a], [first, 0.001]), 3.0)
    up = np.where(corner | (first > 0), moment, -moment)
    start = crystal.with_columns(magmoms=np.outer(up, [0, 0, 1]))
    analysis = SpinStructureFactor(waves, resolution=1.0, axis=(0, 0, 1))
    with MolecularDynamics(start, spins, timestep=0.002) as md:
        bath = SpinLangevin(20, 0.1, seed=1)
        md.run(500, controls=[hold, bath])  # a bath sets the temperature
        frames = md.iterate(2000, save_every=5, controls=[hold])  # and is taken off
        results[name] = analysis.compute(frames)

results["ferromagnet"].transverse  # (wave vectors, frequencies) in μB²/THz
```

The next code draws the spectra together with the lines of linear spin wave theory for the
same exchange:

```python
from mdapy.visualization import plot

corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
near, far = a / 2 * corners, a * np.concatenate([np.eye(3), -np.eye(3)])
j1 = 2 * np.cos(waves.q @ near.T).sum(axis=1)  # J(q) of each shell, meV
j2 = 1 * np.cos(waves.q @ far.T).sum(axis=1)
lines = {
    "ferromagnet": 4 * (16 - j1 + 6 - j2) / moment,
    "antiferromagnet": 4 * np.sqrt((6 - j2 + 16) ** 2 - j1**2) / moment,
}
with plot.style():
    fig, axes = plot.figure("double", 65, nrows=1, ncols=2)
    for ax, label, (name, result) in zip(axes, "ab", results.items()):
        plot.dynamic_structure_factor(
            result, "transverse", ax=ax, unit="meV", log=True, vmax=1
        )
        ax.plot(waves.distances, lines[name], "w.", ms=3)
        ax.set_ylim(0, 70)
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-structure-factor", formats=("png",))
```

![Maps of the transverse dynamic structure factor of the moments of a ferromagnet and an antiferromagnet along the path of their zone, with the energies of linear spin wave theory](images/spin-structure-factor.png)

*The spin waves of the ferromagnet (a) and of the antiferromagnet (b) at 20 K. The points
are the energies of linear theory at each wave vector of the box. Each column is one of
these wave vectors, and reaches halfway to its neighbors. The bright spots at H in (b)
come from the magnetic order of the antiferromagnet, whose axis has turned a little away
from z.*

## Parameters

`SpinStructureFactor(waves, resolution=0.2, *, axis=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `waves` | `WaveVectors` | | | the [wave vectors](dynamic-structure-factor.md#wave-vectors) of the box: on a path, in shells of their length, or given by you; q = 0 is the total moment |
| `resolution` | float64 | `0.2` | THz | the full width at half maximum of the Gaussian that broadens the spectra; the correlations are computed up to a lag of 1.5 / `resolution`. 1 THz is 4.136 meV |
| `axis` | (3,) float64 | the mean moment | | the direction of the longitudinal part, as a vector of any length. An antiferromagnet has no mean moment, so give the axis |

`compute(*runs, interval=None, progress=None, cancel=None)` takes the frames of one run or
of several as [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) does.
Each frame needs `magmoms`, (N, 3) float64 in μ<sub>B</sub>. The box must be that of
`waves` and must not change.

- **Ensemble.** A bath of the moments damps them. With a Gilbert damping α, a line of a
  ferromagnet at the frequency ν has a width of 2αν. Reach the temperature with
  [`SpinLangevin`](../simulation/spin-lattice.md) and then record without it, as in the
  example. Never record with `precession=False`, because the moments then do not follow
  their motion in time.
- **Time between frames.** Save at least four frames in the shortest period, which is
  every 0.01 ps for energies up to 100 meV. The exchange fields of iron cause waves of
  some hundred meV, which need a frame every 0.002 ps.
- **Several runs.** At a low temperature a spin wave keeps the energy that it had at the
  start, as a [vibration](velocity-autocorrelation.md#how-to-run) does. One run yields the
  right frequencies of the lines, but reliable heights need several runs with different
  seeds.
- **Direction.** The bath slowly turns the total moment of a small magnet. Runs that are
  averaged must have the same axis. An easy axis or a field in the `SpinHamiltonian` keeps
  it fixed.

## Results

`compute` returns a `SpinStructureFactorResult`, here for Q groups of wave vectors, and
L + 1 lags and frequencies:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `waves` | `WaveVectors` | | the wave vectors |
| `times` | (L + 1,) float64 | ps | the lags |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | the frequency ν, not 2πν, and the energy hν |
| `transverse` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | S(q, ν) across the axis, for one of the two directions; it shows the spin waves |
| `longitudinal` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | S(q, ν) along the axis; at q = 0 and at the wave vectors of the magnetic order it contains the ordered moments as a line at ν = 0 |
| `total` | (Q, L + 1) float64 | μ<sub>B</sub>²/THz | the sum over the three directions |
| `total_error`, `longitudinal_error`, `transverse_error` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | standard errors, computed as for the [velocities](velocity-autocorrelation.md#results) and somewhat too small at ν = 0 |
| `tensor` | (Q, L + 1, 3, 3) float64 | μ<sub>B</sub>²/THz | S(q, ν) of each pair of the components x, y and z |
| `tensor_f` | (Q, L + 1, 3, 3) float64 | μ<sub>B</sub>² | the correlations in time, not broadened; `tensor_f[:, 0]` is the static structure factor |
| `axis` | (3,) float64 or None | | the unit vector of the longitudinal part. When you give no axis and the mean moment is below a tenth of the size of the moments, it is `None`, and so are `longitudinal` and `transverse` |
| `magnetization`, `mean_moment` | (3,) float64, float64 | μ<sub>B</sub> | the mean moment as a vector, and the mean size of the moments |
| `num_frames`, `num_blocks` | int32 | | the number of frames read, and the number of blocks used for the errors |

[`plot.dynamic_structure_factor`](visualization/plots.md) draws `"transverse"`,
`"longitudinal"` or `"total"`.

## Errors

The constructor raises `InvalidParameter` when `axis` is not three numbers, or is zero.
`compute` raises `MissingProperty` when the frames have no `magmoms`. It raises
`InvalidParameter` when `magmoms` contains numbers instead of vectors, and in the same
cases as [`DynamicStructureFactor`](dynamic-structure-factor.md#errors).

## Definition

Let
$\mathbf s(\mathbf q, t) = \sum_j \mathbf m_j(t)\, e^{-i \mathbf q \cdot \mathbf r_j(t)}$.
Every frame is a time origin [(Van Hove 1954b)](../reference/references.md#vanhove1954b).
For the components a and b,

$$
S_{ab}(\mathbf q, \nu) = \frac 1N \int_{-\infty}^{\infty} \operatorname{Re} \langle s_a(\mathbf q, t_0 + t)\,
s_b^*(\mathbf q, t_0) \rangle\, w(t) \cos(2\pi\nu t)\, dt ,
$$

which is symmetric in a and b. $w$ is the Gaussian of the resolution, as for the
[velocities](velocity-autocorrelation.md#definition).

Along a unit vector $\mathbf n$, the longitudinal part is $\mathbf n \cdot S\, \mathbf n$
and the transverse part is $(\operatorname{tr} S - \mathbf n \cdot S\, \mathbf n) / 2$. S
is the same at −ν, and twice its integral over ν is the static structure factor. It does
not show in which sense a wave rotates.

**Linear theory.** The energy of a [`SpinHamiltonian`](../simulation/spin-lattice.md) is
−Σ<sub>i≠j</sub> J<sub>ij</sub> **e**<sub>i</sub> · **e**<sub>j</sub>. Linear theory then
predicts the energy $E = 4\,(J(0) - J(\mathbf q)) / m$ for the waves of a ferromagnet,
which [`Exchange.magnons`](../dft/exchange.md) of the DFT also computes. The weight of the
waves in the transverse part is $2 m k_B T / E$.

**Limits.** The moments are classical, so the waves have no zero-point motion. At a
temperature far below E / k<sub>B</sub> a wave is much more excited than in a real magnet.
The spectra contain the moments only. A neutron experiment also has the magnetic form
factor of the atoms and a factor for the direction of **q**, which MDAPY does not include.

## Checks

- A moment in a field of 100 T precesses at 2.7992 THz, to 10⁻⁴, and appears only across
  the field.
- Moments tilted by 10⁻³ rad on a body-centered lattice have the lines of linear theory to
  3 · 10⁻⁴, in the ferromagnet and in the antiferromagnet.
- At a finite temperature the waves of a ferromagnet lower each other's energies. At 20 K,
  in a box of 128 atoms, the energies of the ferromagnet of the example are 3.8 % below
  linear theory. The correction of first order in the temperature is 3.9 %. It is that of
  [Bloch (1962)](../reference/references.md#bloch1962), with the classical occupation
  $k_B T / E$ of the waves.

## See also

- [Spin-lattice MD](../simulation/spin-lattice.md) describes the runs.
- [Exchange interactions](../dft/exchange.md) computes the J of a ferromagnet with the
  DFT.
- [Dynamic structure factor](dynamic-structure-factor.md) is the same analysis for the
  density of the atoms.
