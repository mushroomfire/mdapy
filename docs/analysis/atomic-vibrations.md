# Atomic vibrations

Atoms in a solid vibrate around their mean positions, some more than others. This analysis
computes the mean square displacement of each atom from its own mean position, over a run
in which the atoms stay in place. In a crystal it yields the Debye–Waller factors. In a
glass at low temperature it shows which atoms are held loosely, and so where the glass is
likely to rearrange first under load.

In MDAPY it is the class `AtomicVibrations`. If the atoms diffuse, use the [mean squared
displacement](msd.md) instead. For the spectrum of the vibrations, use the [velocity
autocorrelation](velocity-autocorrelation.md).

The example makes a small glass, holds it at 10 K and measures the vibrations. Its
potential,
[`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley), was
not fitted to this alloy and serves only to show the use of the functions.

```python
import numpy as np
from mdapy.analysis import AtomicVibrations
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics, minimize

# a small glass of Cu64Zr36, cooled from 2000 K to 300 K in 12 ps and relaxed
potential = EAM.zhou(["Cu", "Zr"])
alloy = build_crystal("bcc", 3.2, repeat=(7, 7, 7))
alloy = random_alloy(alloy, {"Cu": 0.64, "Zr": 0.36}, seed=2)
with MolecularDynamics(alloy, potential, timestep=0.004) as md:
    md.velocities(2000, seed=1)
    md.run(1000, ensemble="npt", temperature=2000, pressure=0.0)
    md.run(3000, ensemble="npt", temperature=(2000, 300), pressure=0.0)
    glass = md.system
glass = minimize(
    glass, potential, cell="isotropic", max_force=1e-3, max_steps=10_000
).system

# 5 ps to settle at 10 K, then 20 ps measured, in a fixed box
cold = dict(ensemble="nvt", temperature=10, seed=1)
cold.update(thermostat="langevin", thermostat_damping=1.0)
with MolecularDynamics(glass, potential, timestep=0.004) as md:
    md.velocities(20, seed=1)
    md.run(1250, **cold)
    frames = md.iterate(5000, save_every=10, **cold)
    result = AtomicVibrations().compute(frames)  # reads the frames as they come

result.amplitude  # Å², of each atom
result.tensor  # Å², (N, 3, 3), its parts along the axes
glass = glass.with_columns(result)  # the column 'vibration'
```

## Comparison with the first rearrangement under shear { #beside-the-first-rearrangement-under-shear }

Do the loosely held atoms mark the place where the glass gives way? To find out, the
example shears the glass in small steps and minimizes its energy after each step, until
atoms rearrange. This is athermal quasistatic shear, which corresponds to very slow
loading at 0 K. The non-affine displacement $D^2_\text{min}$ of the [atomic
strain](atomic-strain.md) shows where the rearrangement takes place:

```python
from mdapy.analysis import AtomicStrain
from mdapy.transform import affine

step = np.eye(3)
step[0, 1] = -1e-3  # x moves with y
sheared, strain = glass, 0.0
while strain < 0.1:
    after = minimize(
        affine(sheared, step), potential, max_force=1e-3, max_steps=10_000
    ).system
    d2min = AtomicStrain(sheared, 4.0, d2min=True).compute(after).d2min
    sheared, strain = after, strain + 1e-3
    if d2min.max() > 0.5:  # Å²; a step without a rearrangement gives about 0.01
        break

first = int(np.argmax(d2min))
strain  # where the first rearrangement comes
# the fraction of the atoms that vibrate less than the first to move
np.mean(result.amplitude < result.amplitude[first])
```

```python
from mdapy.visualization import render, write_png

# the box moved to put the rearrangement in its middle, and cut open there
middle = glass.box.matrix.sum(axis=0) / 2 + glass.box.origin
x = glass.box.wrap(glass["positions"] - glass["positions"][first] + middle)[0]
view = dict(atoms=x[:, 2] < middle[2] + 0.5, view=(0, 0, -1), box=False)
view.update(width=500, height=500, colormap="magma", radius=1.3)
write_png(
    "images/atomic-vibrations.png",
    np.hstack(
        [
            render(glass.with_columns(positions=x), color=np.log(value), **view)
            for value in (result.amplitude, d2min)
        ]
    ),
)
```

![Vibrations of a glass and its first rearrangement](images/atomic-vibrations.png)

*The glass, cut open at its first rearrangement and seen along z. Left: the vibration at
10 K before any load, from small (dark) to large (bright). Right: $D^2_\text{min}$ of the
first rearrangement under shear. Both colors are on a logarithmic scale.*

**How well this works.** We tested the prediction on 40 other glasses of
Cu<sub>64</sub>Zr<sub>36</sub> with 2000 atoms and the same potential. Each glass was
sheared in six directions with steps of 0.0005. The first rearrangement is the first step
in which an atom has $D^2_\text{min}$ > 0.5 Å². The atom that moved most in it was ranked
among all atoms by each quantity. In the table, C is the fraction of atoms with a smaller
value minus the fraction with a larger one. It is 0 for a random choice and 1 for the atom
with the largest value. "In the top tenth" is how often the atom was among the tenth of
the atoms with the largest values. Each number is a mean over 20 glasses of one cooling
rate, where each glass counts with the mean of its directions, and has its standard error:

| | C, cooled at 500 K/ps | C, at 20 K/ps | in the top tenth, 500 K/ps | at 20 K/ps |
|---|---|---|---|---|
| vibration at 10 K | 0.85 ± 0.03 | 0.87 ± 0.02 | 76 ± 5 % | 80 ± 4 % |
| Voronoi volume | −0.28 ± 0.05 | −0.14 ± 0.05 | 3 ± 2 % | 2 ± 1 % |
| volume minus the mean of its element | 0.00 ± 0.05 | 0.10 ± 0.07 | 8 ± 4 % | 18 ± 5 % |
| the element alone | 0.28 ± 0.03 | 0.22 ± 0.04 | | |

The vibrations therefore predict much that the volume and the element do not. They do not
tell which of the loosely held atoms moves first, because that also depends on the
direction of the load. The numbers hold for the first rearrangement in this model, and not
for later ones.

In very stable glasses, which only swap Monte Carlo produces, indicators based on
vibrations work less well. There the residual plastic strength remains useful, which is
the additional stress that makes the surroundings of an atom yield ([Richard et al.
(2020)](../reference/references.md#richard2020), for models in two dimensions). MDAPY does
not compute it.

!!! warning "Start from a stable minimum"
    A quickly cooled glass that was minimized once may be in a minimum that it leaves at the
    smallest load. The first strain step then only finishes the relaxation. This happened in 7
    of 20 glasses of 2000 atoms cooled at 500 K/ps, which rearranged at a strain of 0.0005 in
    each of six directions. To avoid it, also minimize the last frame of the run at 10 K. If an
    atom has moved to another place, continue from the new minimum and measure its vibrations
    again. The glasses of the table needed up to 4 such runs. Without them, 20 other glasses for
    each rate had a C of 0.67 ± 0.07 at 500 K/ps and 0.79 ± 0.05 at 20 K/ps.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `unwrap` | bool | `True` | | `True`: follow the atoms through the periodic boundaries; `False`: take the positions as they are, already unwrapped |

`compute(frames)` takes the frames of a run: a list, a
[`Trajectory`](../structures/trajectory.md), or [`iterate`](../simulation/records.md) of a
run in progress. It reads them once and keeps none in memory. It matches and unwraps the
atoms as the [mean squared displacement](msd.md#parameters) does.

The box must not change, so run in the `nve` or `nvt` ensemble, not in `npt`. For a glass:

- **Minimize first**, and then keep the temperature at 1 to 10 K. If an atom jumps to
  another place during the run, the jump counts as vibration and hides the rest. At 50 K
  atoms had jumped in all 20 glasses of the table cooled at 500 K/ps, and in 13 of the 20
  cooled at 20 K/ps.
- **Use the `langevin` thermostat.** At such a low temperature the vibrations hardly
  exchange energy. The random forces of this thermostat bring each of them to the
  temperature.
- **Measure for 20 ps or longer.** Shorter runs miss the slow vibrations, which have the
  largest amplitudes.
- **Compare glasses at the same temperature**, with the same potential and the same length
  of run. In the harmonic limit the mean square displacement is proportional to the
  temperature.

## Results

`compute` returns an `AtomicVibrationsResult`, with the atoms in the order of the first
frame:

| Attribute | Type | Meaning |
|---|---|---|
| `amplitude` | (N,) float64 | the mean square displacement of each atom from its mean position in Å², summed over the three axes; written to the column `vibration` |
| `tensor` | (N, 3, 3) float64 | the mean products of the displacements along each pair of axes in Å²; `amplitude` is its trace |
| `mean_positions` | (N, 3) float64 | the mean position of each atom in Å, which may be outside the box |
| `num_frames` | int32 | the number of frames |

The isotropic Debye–Waller factor of crystallography is
$B = 8 \pi^2 \langle u^2 \rangle / 3$ in Å², that is,
`8 * np.pi**2 / 3 * result.amplitude`.

## Errors

`compute` raises `InvalidParameter`

- when there are fewer than two frames;
- when a frame has no atoms;
- when the box of a frame differs from that of the first one;
- when the atoms or their ids differ between frames.

## Definition

Let $\mathbf r_i(t)$ be the unwrapped positions, and $\mathbf c(t)$ the displacement of
the center of mass since the first frame. The displacements are
$\mathbf u_i(t) = \mathbf r_i(t) - \mathbf c(t) - \langle \mathbf r_i - \mathbf c \rangle$,
and

$$
U_i^{ab} = \langle u_i^a u_i^b \rangle , \qquad
\langle u_i^2 \rangle = U_i^{xx} + U_i^{yy} + U_i^{zz} ,
$$

where $\langle \cdot \rangle$ is the mean over the frames. The motion of the center of
mass is subtracted because it is not a vibration, and [phonons](../properties/phonons.md)
do not include it either. The masses come from the `mass` column, or else from the
elements. If the system has neither, all masses are equal.

In a harmonic solid of classical atoms every mode has the same energy $k_B T$, and
therefore

$$
\langle u_i^2 \rangle = \frac{k_B T}{m_i} \sum_k
\frac{\lvert \mathbf e_{k,i} \rvert^2}{\omega_k^2} ,
$$

where the sum is over the modes with frequency $\omega_k > 0$, and $\mathbf e_k$ are the
eigenvectors of the dynamical matrix. For equal masses the sum is the order parameter of
[Tong and Xu (2014)](../reference/references.md#tong2014), which was later called
vibrality.

For small systems, [`Phonons.thermal_displacements`](../properties/phonons.md) computes it
without a run. It includes the zero-point motion of quantum mechanics, which a run of
classical atoms does not have. The two agree at temperatures far above those that
correspond to the frequencies.

!!! quote "Please cite"
    [Tong and Xu (2014)](../reference/references.md#tong2014) for the vibrations as a measure
    of softness; [Richard et al. (2020)](../reference/references.md#richard2020) for the
    comparison of indicators.

## See also

- [Atomic strain](atomic-strain.md) computes the non-affine displacement of each atom.
- [Connected clusters](voronoi-connections.md) finds the icosahedra of a glass.
