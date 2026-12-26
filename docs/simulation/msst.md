# Multiscale shock technique

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix msst`</p>

To follow in time what happens to a material behind a shock front, without simulating the
front itself, use `run(..., ensemble="msst")`. It compresses a small periodic box along one
axis in the same way as a steady shock wave of a given velocity compresses the matter that
it passes. This is the method of `fix msst` in LAMMPS [(Reed et al.
2003)](../reference/references.md#reed2003).

The length of the box along the axis follows an equation of motion. It drives the stress
along the axis to the Rayleigh line of the shock velocity $U_s$,

$$
P - P_0 = \rho_0 U_s^2 \left(1 - \frac{V}{V_0}\right),
$$

while the atoms keep the energy of the Hugoniot. For MSST you choose the shock velocity and
obtain the pressure. For the [Hugoniostat](hugoniostat.md) you choose the pressure and
obtain the shock velocity.

In this example copper, at 300 K and zero pressure at first, is shocked along z at 4.62,
4.91 and 5.08 km/s for 20 ps:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=8)  # 2048 atoms
with MolecularDynamics(crystal, copper, timestep=0.001) as md:
    md.velocities(600, seed=1)
    md.run(10000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system

runs = {}
for speed in (46.2, 49.1, 50.8):  # Å/ps
    with MolecularDynamics(warm, copper, timestep=0.001) as md:
        md.run(
            20000,
            ensemble="msst",
            barostat="z",
            shock_velocity=speed,
            msst={"mu": 1.0},
        )
        runs[speed] = md.thermo
```

Plot the pressure along z and the particle velocity over time:

<!-- skip-test -->
```python
import numpy as np

from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    for speed, thermo in runs.items():
        pressure = -np.stack(thermo["stress"].to_numpy())[:, 2]
        a.plot(thermo["time"], pressure, label=f"{speed / 10:.2f} km/s")
        b.plot(thermo["time"], thermo["particle_velocity"] / 10)
    a.set(xlabel="Time (ps)", ylabel="Pressure along z (GPa)")
    a.legend()
    b.set(xlabel="Time (ps)", ylabel="Particle velocity (km/s)")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/msst", formats=("png",))
```

![The pressure along z and the particle velocity of copper behind shocks of three velocities](images/msst.png)

*a: Pressure along z over time. It overshoots as the box starts to move and settles within 3
ps, at 9.7, 19.4 and 29.4 GPa over the last 10 ps. b: Particle velocity over time. It
settles at 0.24, 0.46 and 0.67 km/s.*

The temperatures settle at 353, 398 and 445 K. The three shock velocities are those that the
[Hugoniostat](hugoniostat.md) found at 10, 20 and 30 GPa. MSST leads to the same states: its
pressures agree with these to within 3 %. The distances from the Rayleigh line and from the
Hugoniot average to within 0.01 GPa and 0.1 K.

## Parameters

The ensemble `"msst"` of [`run` and `iterate`](running.md#running) uses these of their
parameters:

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `barostat` | str | | | the axis of the shock, `"x"`, `"y"` or `"z"`. The box must be periodic in every direction, with its first vector along x and its second in the xy plane |
| `shock_velocity` | float64 | | Å/ps | the velocity of the shock, 0 or larger |
| `msst` | dict | `None` | | settings, any of: `"q"`, the mass of the box in amu²/Å⁴ (default 10); `"mu"`, an artificial viscosity in amu/(Å ps) that damps the motion of the box (default 0); `"tscale"`, the fraction of the kinetic energy of the atoms that is transferred to the box at the start, to set off the compression (default 0.01) |
| `hugoniot` | (float64, float64, float64) | `None` | eV, Å³, GPa | the reference state: its internal energy, its volume and its pressure along the axis. `None` for the state at the start of the run |

`thermo` records these columns in addition to the usual ones:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `hugoniot` | float64 | K | the distance from the Hugoniot, defined as for the [Hugoniostat](hugoniostat.md#parameters) |
| `rayleigh` | float64 | GPa | how far the pressure along the axis lies above the Rayleigh line |
| `particle_velocity` | float64 | Å/ps | the velocity of the matter behind the shock, $U_s (1 - V/V_0)$ |
| `lagrangian_position` | float64 | Å | the position of the box in the matter at rest, relative to where the shock reached it. It is negative and falls by $U_s V/V_0$ every ps |
| `msst_energy` | float64 | eV | the energy of the motion of the box and of the work of the shock. Its sum with `total_energy` is conserved, up to the error of the integrator, when `"mu"` is 0 and as long as the volume stays below $V_0$ |

## How it acts

- **Integrator.** MSST replaces the usual integrator. The volume, its rate of change and the
  velocities of the atoms change as in `fix msst` of LAMMPS. The box is scaled along the
  axis about its middle, and the velocities along the axis are scaled with it. The other
  lengths and the tilts of the box stay fixed.
- **Start of a run.** MDAPY takes the reference state, unless you pass `hugoniot`. It then
  transfers the fraction `"tscale"` of the kinetic energy to the rate of change of the
  volume, in the direction of compression, and the temperature falls by the same fraction.
  This happens at the start of every run. If a run continues another one, pass the same
  `hugoniot` again.
- **Damping.** Without `"mu"` the box oscillates about the state behind the shock. A
  viscosity damps this oscillation. The pressure, temperature and particle velocity at which
  the box settles do not depend on `"q"` and `"mu"`, which only change how fast it gets
  there.
- **No front.** The crystal is compressed homogeneously. The pressure at which it starts to
  flow therefore depends on the size of the box and the length of the run.
- **In LAMMPS** the ensemble is `fix msst` with `q`, `mu` and `tscale`, and with `hugoniot`
  also `p0`, `v0` and `e0`. These runs agree with those of MDAPY step by step.

## Errors

`run` and `iterate` raise `InvalidParameter` for `"msst"` when

- `shock_velocity` is missing or negative, or `barostat` names no axis;
- a pressure, a temperature or any control is given;
- the box is not periodic in every direction, its first vector is not along x, or its second
  is not in the xy plane;
- a `movable` column holds atoms, or the system has moving [magnetic
  moments](spin-lattice.md);
- the calculator does not compute virials;
- `msst` is not a dict of `"q"`, `"mu"` and `"tscale"`, `"q"` is not positive, `"mu"` is
  negative, or `"tscale"` is not between 0 and 1.

They also raise it when `shock_velocity` or `msst` is given to another ensemble.
