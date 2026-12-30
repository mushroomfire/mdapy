# Viscosity of liquids

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there · [LAMMPS](../simulation/in-lammps.md)</p>

The stress in a liquid fluctuates even when nothing moves it. The faster these fluctuations
decay, the more easily the liquid flows. `viscosity` runs [molecular
dynamics](../simulation/running.md) in equilibrium, records the stress and computes the
shear viscosity and the bulk viscosity from its correlation in time, by the Green–Kubo
relations. It works with every calculator that computes the virial.

The example is liquid copper with the [EAM](../simulation/potentials/eam.md) potential of
Zhou et al. A crystal is melted first, and then brought to 1600 K without pressure:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.transport import viscosity
from mdapy.simulation import MolecularDynamics

potential = EAM.zhou(["Cu"], device="cuda")


def liquid_copper(temperature):
    # 4000 atoms at that temperature, in a box of the mean volume
    crystal = build_crystal("fcc", 3.75, elements="Cu", repeat=10)
    with MolecularDynamics(crystal, potential, timestep=0.001) as md:
        md.velocities(6000, seed=1)
        npt = {"ensemble": "npt", "pressure": 0.0}
        md.run(20000, temperature=3000, **npt)  # melt
        md.run(20000, temperature=(3000, temperature), **npt)  # cool
        md.run(60000, temperature=temperature, thermo=20, **npt)
        volume = md.thermo["volume"][-1500:].mean()
        liquid = md.system
    scale = (volume / liquid.box.volume) ** (1 / 3)
    return liquid.with_box(liquid.box.matrix * scale, scale_positions=True)


result = viscosity(liquid_copper(1600), potential, 1600, production=250000, runs=4)
result  # Viscosity(shear 2.392 ± 0.055 mPa s, bulk 0.3206 ± 0.011 mPa s at 1602.38 K)
result.shear, result.shear_error  # mPa s
result.shear_time  # 0.49 ps, where the integral is read
```

`production` is the length of a run in steps, here 250 ps, and `runs` is the number of
independent runs. All four took about five minutes on one V100.

Always look at the integral of the correlation against its upper limit. The viscosity is its
value where the curve is flat:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, axes = plot.figure("double", 70, ncols=2)
    for ax, name, label in zip(axes, ("shear", "bulk"), "ab"):
        running = getattr(result, f"{name}_running")
        error = getattr(result, f"{name}_running_error")
        time = getattr(result, f"{name}_time")
        ax.plot(result.times, running)
        ax.fill_between(result.times, running - error, running + error, alpha=0.3, lw=0)
        ax.axvspan(time, 2 * time, color="0.9", zorder=0)
        ax.set(
            xlim=(0, 6),
            ylim=(0, None),
            xlabel="Correlation time (ps)",
            ylabel=f"{name.capitalize()} viscosity (mPa s)",
        )
        plot.panel_label(ax, label)
    plot.save(fig, "images/viscosity-integral", formats=("png",))
```

![The integrals of the correlations of the shear stress and of the pressure in liquid copper, which rise and then stay flat](images/viscosity-integral.png)

*Liquid copper at 1600 K. a: The integral of the correlation of the shear stress. b: The
same for the pressure, which gives the bulk viscosity. The colored bands are the standard
errors, which grow with the upper limit. The gray bands show where MDAPY reads the
viscosity.*

## Viscosity and temperature

A loop over several temperatures shows how the liquid thickens as it cools. The figure
compares it with the [measured viscosity](../reference/references.md#assael2010) of copper,
$\log_{10}(\eta / \text{mPa s}) = -0.4220 + 1393.4\,\text{K}/T$:

<!-- skip-test -->
```python
import numpy as np

results = [
    viscosity(liquid_copper(t), potential, t, production=250000, runs=4)
    for t in (1400, 1500, 1600, 1700, 1800, 1900)
]
t = np.array([r.temperature for r in results])
shear = np.array([r.shear for r in results])
error = np.array([r.shear_error for r in results])
slope, offset = np.polyfit(1 / t, np.log(shear), 1, w=shear / error)
slope * 8.617e-5  # activation energy in eV, 0.19

line = np.linspace(1356, 1950)
with plot.style():
    fig, ax = plot.figure("single")
    ax.errorbar(t, shear, error, fmt="o", label="MDAPY, EAM")
    ax.plot(line, np.exp(offset + slope / line), c="C0", lw=0.8)
    ax.plot(line, 10 ** (-0.4220 + 1393.4 / line), "k--", label="measured")
    ax.set(xlabel="Temperature (K)", ylabel="Shear viscosity (mPa s)", ylim=(0, None))
    ax.legend()
    plot.save(fig, "images/viscosity", formats=("png",))
```

![The shear viscosity of liquid copper against temperature, computed and measured](images/viscosity.png)

*The shear viscosity of liquid copper at zero pressure. Circles: with the EAM potential,
with standard errors. Blue line: a fit with one activation energy, 0.19 eV. Dashed line:
measured, with 0.28 eV. The potential gives a viscosity that is 7 % too small at 1800 K and
25 % too small at 1400 K, near the melting point.*

## Parameters

`viscosity(system, potential, temperature, *, timestep=0.001, equilibration=10000, production=100000, every=5, runs=1, blocks=5, seed=1, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms of the liquid, with an `element` column, in a box periodic in every direction. They must be molten already. The box is not changed, so it must have the size that belongs to the temperature |
| `potential` | `Calculator` | | | any [calculator](../simulation/potentials/calculators.md) that computes the virial |
| `temperature` | float64 | | K | the temperature |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | int32 | 10000 | | the number of steps at constant temperature at the start of each run |
| `production` | int32 | 100000 | | the number of steps of each run at constant energy during which the stress is recorded |
| `every` | int32 | 5 | | the stress is recorded every so many steps |
| `runs` | int32 | 1 | | the number of independent runs. Each starts from `system` with velocities of its own |
| `blocks` | int32 | 5 | | into how many parts each run is divided to estimate the error. The correlation is computed up to half the length of a part |
| `seed` | int32 | 1 | | the seed of the velocities of the first run. The next runs use the next integers |
| `progress`, `cancel` | | `None` | | [progress and cancellation](../structures/parallelism.md) |

The stress is recorded at constant energy, because a thermostat would change the
fluctuations. At the end of the equilibration, MDAPY scales the velocities so that the
energy is the mean energy at the temperature. The mean temperature of the recorded part, the
`temperature` of the result, is then close to the one you asked for.

**How long to run.** The relative error of the shear viscosity is about
$\sqrt{t / T_\text{tot}}$, where $t$ is `shear_time` and $T_\text{tot}$ the total recorded
time of all runs. For an error of 5 %, record about 400 times `shear_time`. The number of
atoms does not matter for the error. The bulk viscosity has one component where the shear
viscosity has five, so its relative error is about twice as large.

**How often to record.** In the copper above, the correlation of the shear stress falls to
half in 0.05 ps and that of the pressure in 0.02 ps, so every 5 fs is enough. Each record
needs the virial and costs up to one more step. On a V100, a record every 5 steps makes a
run of 4000 atoms 23 % longer and one of 32 000 atoms 14 % longer. On the processor it takes
2 to 9 %.

**How large a box.** The shear viscosity depends little on the size of the box. In a
Lennard-Jones liquid near its triple point, it was 3.13 ± 0.09 with 108 atoms and 3.28 ±
0.02 with 864, in reduced units.

**Mixtures and molecules** need nothing else. The stress is that of the whole box.

### How the integral is read { #where-the-integral-is-read }

The integral must be long enough to include the slowest relaxation of the stress, but its
noise grows with the upper limit. MDAPY takes the first time $t$ at which

- $t$ is at least six times the mean time of the correlation, $\int_0^t t' C(t')\,dt' /
  \int_0^t C(t')\,dt'$, and
- the integral stays within about two standard errors of its value at $t$ until $2t$.

The viscosity is the mean of the integral between $t$ and $2t$. The error is the standard
error of this mean over the blocks and, for the shear viscosity, over the five independent
components of the stress. If the error expected for normally distributed fluctuations is
larger, MDAPY takes that one.

If you prefer another time, read `shear_running` and `shear_running_error` there.

### When there is no viscosity { #glasses-and-crystals }

In a glass or a strongly supercooled liquid, the stress does not relax within the run. A
number computed from such a run would only depend on its length. MDAPY then warns and returns
`nan` for the viscosity, its error and its time. The correlation and the integral are still
in the result. This happens when

- the integral does not become flat within half a block;
- the mean stresses of whole blocks or runs differ more than the integral allows, which
  shows a relaxation slower than half a block;
- the atoms have moved by less than half the distance between them, as in a glass or a
  crystal.

A longer run helps if the liquid relaxes at all. For liquid Cu₅₀Zr₅₀, two runs of 200 ps
gave 4.7 ± 0.3 mPa s at 2000 K and 15 ± 2 mPa s at 1400 K. At 1000 K the integral was still
rising at 20 ps, so the same runs gave `nan`. MDAPY also warns when the temperature at
constant energy is more than 5 % away from the one you asked for. The liquid was then not in
equilibrium, or it crystallized.

!!! warning "A slow relaxation can hide in the noise"

    If a run is less than about a hundred times longer than the slowest relaxation, the slow
    part can be smaller than the noise of the integral. The viscosity is then too small, and no
    check on this run can tell. For a cold liquid, compare with a run several times as long.

### From a stress of your own

`viscosity_from_stress(stress, *, interval, volume, temperature, blocks=5, constant_energy=False)`
does the same with a stress that you have recorded in any molecular dynamics at constant
volume. The example takes it from the [records](../simulation/records.md) of a short run of
liquid argon:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.transport import viscosity_from_stress
from mdapy.simulation import MolecularDynamics

argon = LennardJones({"Ar": (0.0104, 3.405)}, 8.5)  # ε in eV, σ in Å, cutoff
crystal = build_crystal("fcc", 5.8, elements="Ar", repeat=3)  # 108 atoms
with MolecularDynamics(crystal, argon, timestep=0.005) as md:
    md.velocities(1000, seed=1)
    md.run(2000, ensemble="nvt", temperature=500)  # melt
    md.run(2000, ensemble="nvt", temperature=240)
    start = md.step
    md.run(20000, ensemble="nve", thermo=4)
    rows = md.thermo.filter(md.thermo["step"] > start)

own = viscosity_from_stress(
    np.stack(rows["stress"]),
    interval=4 * 0.005,
    volume=crystal.box.volume,
    temperature=rows["temperature"].mean(),
    constant_energy=True,
)
own.shear, own.shear_error  # about 0.16 and 0.01 mPa s
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `stress` | (S, 6) or (R, S, 6) float64 | | GPa | the stress or the pressure tensor of the whole box at equal intervals, of one run or of R runs of the same length. The first three columns are xx, yy and zz. The order of the other three and the sign do not matter |
| `interval` | float64 | | ps | the time between two records |
| `volume` | float64 | | Å³ | the volume |
| `temperature` | float64 | | K | the temperature |
| `blocks` | int32 | 5 | | as above |
| `constant_energy` | bool | `False` | | whether the runs were at constant energy. Only then does the result contain the bulk viscosity |

The runs may also have a Nosé–Hoover thermostat, but only for the shear viscosity. For a
Lennard-Jones liquid with 108 atoms, it was the same with and without the thermostat, while
the bulk viscosity became five times too large, because the pressure then also follows the
fluctuations of the energy. Do not use runs at constant pressure. LAMMPS writes the pressure
in bar in metal units, so multiply it by 10⁻⁴.

## Correcting a diffusion coefficient { #diffusion }

A periodic box slows diffusion, and the effect falls only with the edge $L$ of the box. For
a cubic box, the coefficient of an endless liquid is ([Yeh and Hummer
(2004)](../reference/references.md#yeh2004))

$$
D_\infty = D_L + \frac{2.837297\, k_B T}{6 \pi \eta L}.
$$

`diffusion_correction(length)` of the result returns the second term. Add it to a
coefficient that you computed in a box of that edge from the [mean squared
displacement](../analysis/msd.md) or the [velocity
autocorrelation](../analysis/velocity-autocorrelation.md):

```python
own.diffusion_correction(17.4)  # about 0.18 Å²/ps, for a box of 17.4 Å
```

## Results

`viscosity` and `viscosity_from_stress` return a `Viscosity`. All arrays are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperature` | float64 | K | the temperature |
| `volume` | float64 | Å³ | the volume |
| `shear` | float64 | mPa s | the shear viscosity, `nan` if it has not converged |
| `shear_error` | float64 | mPa s | its standard error |
| `shear_time` | float64 | ps | the time $t$ from which [the integral is read](#where-the-integral-is-read) |
| `times` | (C,) float64 | ps | the time differences of the correlations, from 0 to half a block |
| `shear_correlation` | (C,) float64 | GPa² | the correlation of a shear stress, the mean over the five independent components |
| `shear_running` | (C,) float64 | mPa s | the shear viscosity when the integral ends at each of these times |
| `shear_running_error` | (C,) float64 | mPa s | its standard error, from the blocks |
| `bulk`, `bulk_error`, `bulk_time`, `bulk_correlation`, `bulk_running`, `bulk_running_error` | | | the same for the bulk viscosity, from the pressure less its mean in each run; `None` if the runs were not at constant energy |
| `stress` | (R, S, 6) float64 | GPa | the recorded stress of each run in the order xx, yy, zz, yz, xz, xy, positive under tension |

## Errors

`viscosity` raises `InvalidParameter` when

- `potential` is not a calculator, or does not compute the virial;
- the box is not periodic in every direction;
- the temperature is not positive;
- `equilibration`, `production`, `every` or `runs` is not an integer of at least 1, or
  `blocks` not one of at least 2;
- a block has fewer than 10 records.

It raises `Cancelled` when `cancel` is used, and the errors of
[`MolecularDynamics`](../simulation/running.md).

`viscosity_from_stress` raises `InvalidParameter` when

- `stress` is not (S, 6) or (R, S, 6), or contains values that are not finite;
- `interval`, `volume` or `temperature` is not positive;
- `blocks` is not an integer of at least 2, or a block has fewer than 10 records.

`diffusion_correction` raises it when `length` is not positive.

## Definition

The shear viscosity at the temperature $T$ in a box of the volume $V$ is

$$
\eta = \frac{V}{10\, k_B T} \int_0^\infty \sum_{\alpha\beta}
\langle \sigma^{0}_{\alpha\beta}(0)\, \sigma^{0}_{\alpha\beta}(t) \rangle\, dt,
$$

where $\sigma^0$ is the traceless part of the stress tensor, $\alpha$ and $\beta$ are x, y
and z, and $k_B$ is the Boltzmann constant. The sum over the nine products is twice the sum
over five independent components, $\sigma_{yz}$, $\sigma_{xz}$, $\sigma_{xy}$,
$(\sigma_{xx} - \sigma_{yy})/2$ and $(2\sigma_{zz} - \sigma_{xx} -
\sigma_{yy})/\sqrt{12}$, so all of them have the correct weight and the result does not
depend on the axes ([Daivis and Evans (1994)](../reference/references.md#daivis1994)). The
bulk viscosity is

$$
\zeta = \frac{V}{k_B T} \int_0^\infty \langle \delta P(0)\, \delta P(t) \rangle\, dt,
$$

where $\delta P$ is the pressure less its mean, at constant energy, volume and number of
atoms ([Zwanzig (1965)](../reference/references.md#zwanzig1965)). The correlation at each
time difference is averaged over all starting times in the run, and the integrals are
computed with the trapezoidal rule.

**How it was checked.** For a Lennard-Jones liquid near its triple point (temperature 0.722
and density 0.8442 in reduced units), the shear viscosity of 864 atoms was 3.28 ± 0.02 in 80
runs. [Viscardy et al. (2007)](../reference/references.md#viscardy2007) published 3.25 ±
0.03 for the same number of atoms, and [Meier et al.
(2004)](../reference/references.md#meier2004) 3.26 ± 0.03 for an endless liquid. The bulk
viscosity was 1.16 ± 0.02. [Palla et al. (2008)](../reference/references.md#palla2008) found
1.22 ± 0.03 with a slightly different cutoff of the force. The results of the 80 runs
scatter by 0.18, and the mean error that MDAPY states is 0.17. At the temperature 2 and the
density 0.8, the shear viscosity was 1.88 ± 0.02. Sheared at a rate of 0.1 with
`fix nvt/sllod` of LAMMPS, the same liquid gave 1.88 ± 0.02. On the same recorded stress, the
correlation agrees with `fix ave/correlate` of LAMMPS to rounding.

!!! quote "Please cite"

    [Daivis and Evans (1994)](../reference/references.md#daivis1994); [Yeh and Hummer
    (2004)](../reference/references.md#yeh2004) for the correction of the diffusion.
