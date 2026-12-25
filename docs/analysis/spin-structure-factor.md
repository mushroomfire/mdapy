# Spin structure factor

`SpinStructureFactor` gives how the magnetic moments of a trajectory move at the wave
vectors of its box: the dynamic structure factor S(q, ν) of the moments, which neutrons
measure. Its lines are the spin waves, or magnons, at the temperature of the run, with their
widths. It takes the frames of [spin-lattice dynamics](../simulation/spin-lattice.md), or of any
program that writes the moments as vectors.

A ferromagnet and an antiferromagnet, the same crystal with the sign of the exchange of the
nearest neighbors changed, at 20 K. The atoms are held here; moving ones need nothing else:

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

The lines of linear spin wave theory for the same exchange:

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

*The spin waves of the ferromagnet (a) and of the antiferromagnet (b) at 20 K, with the
energies of linear theory at each wave vector of the box as points. Each column is one of
these wave vectors, as wide as half the way to its neighbors. The bright spots at H in (b) are the
order of the antiferromagnet, whose axis has turned a little from z.*

## Parameters

`SpinStructureFactor(waves, resolution=0.2, *, axis=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `waves` | `WaveVectors` | | | the [wave vectors](dynamic-structure-factor.md#wave-vectors) of the box: on a path, in shells of their length or given; q = 0 is the moment of the whole |
| `resolution` | float64 | `0.2` | THz | the full width at half maximum of the Gaussian that broadens the spectra; the lags reach 1.5 / `resolution`. 1 THz is 4.136 meV |
| `axis` | (3,) float64 | the mean moment | | the direction, of any length, of the longitudinal part. An antiferromagnet has no mean moment and needs it |

`compute(*runs, interval=None, progress=None, cancel=None)` takes the frames of a run or of several
as [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) does. Each frame has
`magmoms`, (N, 3) float64 in μ<sub>B</sub>, and the box of `waves`, which stays as it is.

- **Ensemble.** A bath of the moments damps them: with a damping of Gilbert α a line of a
  ferromagnet at the frequency ν is 2αν wide. Reach the temperature with
  [`SpinLangevin`](../simulation/spin-lattice.md) and record without it, as above. Never record with
  `precession=False`: such moments do not move as in time.
- **Time between frames.** At least four frames in the shortest period: 0.01 ps up to
  100 meV. Exchange fields of iron make waves of some hundred meV, which need 0.002 ps.
- **Several runs.** At a low temperature a spin wave keeps the energy it had at the start, as a
  [vibration](velocity-autocorrelation.md#parameters) does: one run gives the lines in their places,
  several with other seeds their heights.
- **Direction.** The bath slowly turns the moment of a small magnet as a whole. Runs that
  are averaged must share an axis: an easy axis or a field in the `SpinHamiltonian` holds it.

## Results

A `SpinStructureFactorResult`, for Q groups of wave vectors and L + 1 lags and frequencies:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `waves` | `WaveVectors` | | the wave vectors |
| `times` | (L + 1,) float64 | ps | the lags |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | ν, not 2πν, and hν |
| `transverse` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | S(q, ν) across the axis, for each of the two directions: the spin waves |
| `longitudinal` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | that along the axis; at q = 0 and at the wave vectors of the magnetic order it holds the ordered moments as a line at ν = 0 |
| `total` | (Q, L + 1) float64 | μ<sub>B</sub>²/THz | the three directions together |
| `total_error`, `longitudinal_error`, `transverse_error` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | standard errors, as for the [velocities](velocity-autocorrelation.md#results), somewhat small at ν = 0 |
| `tensor` | (Q, L + 1, 3, 3) float64 | μ<sub>B</sub>²/THz | that of each two components x, y, z |
| `tensor_f` | (Q, L + 1, 3, 3) float64 | μ<sub>B</sub>² | the correlations in time, not broadened; `tensor_f[:, 0]` is the static one |
| `axis` | (3,) float64 or None | | the unit vector of the longitudinal part. None, and with it the two parts, when none was given and the mean moment is below a tenth of the size of the moments |
| `magnetization`, `mean_moment` | (3,) float64, float64 | μ<sub>B</sub> | the mean moment as a vector, and the mean size |
| `num_frames`, `num_blocks` | int32 | | the frames read, and the blocks behind the errors |

[`plot.dynamic_structure_factor`](visualization/plots.md) draws `"transverse"`, `"longitudinal"` or `"total"`.

## Errors

| Raised | When |
|---|---|
| `MissingProperty` | the frames have no `magmoms` |
| `InvalidParameter` | `magmoms` are numbers, not vectors; `axis` is not three numbers or is zero; and as for the [`DynamicStructureFactor`](dynamic-structure-factor.md#errors) |
| `Cancelled` | the calculation was cancelled |

## Definition

With $\mathbf s(\mathbf q, t) = \sum_j \mathbf m_j(t)\, e^{-i \mathbf q \cdot \mathbf r_j(t)}$ and every
frame a time origin [(Van Hove 1954b)](../reference/references.md#vanhove1954b), for the components a, b,

$$
S_{ab}(\mathbf q, \nu) = \frac 1N \int_{-\infty}^{\infty} \operatorname{Re} \langle s_a(\mathbf q, t_0 + t)\,
s_b^*(\mathbf q, t_0) \rangle\, w(t) \cos(2\pi\nu t)\, dt ,
$$

symmetric in a and b, with the Gaussian $w$ of the resolution of the
[velocities](velocity-autocorrelation.md#definition). Along a unit vector $\mathbf n$ the
longitudinal part is $\mathbf n \cdot S\, \mathbf n$ and the transverse one
$(\operatorname{tr} S - \mathbf n \cdot S\, \mathbf n) / 2$. S is the same at −ν, and twice its integral over
ν is the static structure factor. It does not tell which way a wave turns.

For the energy −Σ<sub>i≠j</sub> J<sub>ij</sub> **e**<sub>i</sub> · **e**<sub>j</sub> of a
[`SpinHamiltonian`](../simulation/spin-lattice.md) linear theory gives the waves of a ferromagnet the energy
$E = 4\,(J(0) - J(\mathbf q)) / m$, as [`Exchange.magnons`](../dft/exchange.md) of the DFT does, and
their transverse part the weight $2 m k_B T / E$. The moments are classical: no wave has a
zero-point motion, and at a temperature well below that of the wave, E / k<sub>B</sub>, it is
far more excited than in a real magnet.

The spectra hold the moments alone: the magnetic form factor of the atoms and the factor of the
direction of **q**, which a neutron experiment also has, are not in them.

## Checks

- A moment in a field of 100 T turns at 2.7992 THz, to 10⁻⁴, and only across the field.
- Moments tilted by 10⁻³ rad on a body-centered lattice have the lines of linear theory to
  3 · 10⁻⁴, in the ferromagnet and in the antiferromagnet.
- At a temperature the waves of a ferromagnet lower the energies of each other. At 20 K those of the
  example's ferromagnet, in a box of 128 atoms, lie 3.8 % below linear theory; the correction
  of first order in the temperature, that of [Bloch (1962)](../reference/references.md#bloch1962)
  with the classical occupation of the waves, $k_B T / E$, is 3.9 %.

## See also

- [Spin-lattice dynamics](../simulation/spin-lattice.md): the runs.
- [Exchange interactions](../dft/exchange.md): the J of a ferromagnet from the DFT.
- [Dynamic structure factor](dynamic-structure-factor.md): that of the atoms.
