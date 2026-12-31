# Electronic stopping from TDDFT

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#electronic-stopping)</p>

!!! warning "Experimental"
    This feature is new and has been checked on hydrogen in aluminum and in lithium fluoride.
    Its interface may still change.

A fast atom loses energy to the electrons it passes. How much it loses per length of its
path is the electronic stopping power, and `electronic_stopping` computes it from first
principles. It moves one atom, the projectile, through a crystal at a constant velocity.
The electrons follow in real time according to time-dependent density functional theory
(TDDFT), and the function measures the energy they gain.

The resulting table can be passed directly to
[`ElectronicStopping`](../simulation/electronic-stopping.md), the control that adds the
friction of the electrons to a molecular dynamics simulation. The example computes the
stopping power for a proton in aluminum, along the middle of a [100] channel:

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_stopping
from mdapy.simulation.controls import ElectronicStopping
from mdapy.visualization import plot

a = 4.05  # Å
crystal = build_crystal("fcc", a, elements="Al", repeat=(4, 2, 2))
start = [[a / 4, a / 4, a / 4]]  # in the middle of a channel along [100]
system = System(
    np.vstack([crystal["positions"], start]),
    crystal.box,
    elements=["Al"] * len(crystal) + ["H"],
)

dft = DFT(680.0, kpoints=(1, 2, 2))
energies = [2e3, 6e3, 14e3, 25e3, 50e3, 100e3, 225e3]  # eV
s = electronic_stopping(system, dft, energies, direction=(1, 0, 0), distance=16.0,
                        restart="stopping", log="stopping.log")  # fmt: skip
s.stopping  # eV/Å
s.force_stopping  # eV/Å, from the force on the proton

control = ElectronicStopping({"H": s.table()})

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    for i in (1, 3, 5):
        left.plot(s.paths[i], s.forces[i], label=f"{energies[i] / 1e3:g} keV")
    left.set(xlabel="path (Å)", ylabel="force against the motion (eV/Å)")
    left.legend()
    right.semilogx(s.energies / 1e3, s.stopping, "o-")
    right.set(xlabel="energy (keV)", ylabel="stopping power (eV/Å)", ylim=(0, None))
    plot.save(fig, "images/stopping-power-aluminium", formats=("png",))
```

![The force on a proton along its path through aluminum at three energies, and its stopping power](images/stopping-power-aluminium.png)

*Left: the force that slows the proton down. It rises and falls as the proton passes the
planes of atoms. Right: the stopping power, which is the mean of this force. PBE; the seven
energies take 18 minutes on a GH200.*

## Parameters

```text
electronic_stopping(system, dft, energies, direction, *, projectile=-1, distance=20.0,
                    skip=4.0, step=0.05, timestep=5e-6, corrections=0, restart=None,
                    log=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal, with the projectile at the start of its path. It must be periodic along a, b and c and have an `element` column |
| `dft` | `DFT` | | | the calculator of the ground state |
| `energies` | (E,) float64 | | eV | the kinetic energies of the projectile, positive and ascending |
| `direction` | (3,) float64 | | | the direction of its velocity, of any length |
| `projectile` | int32 | -1 | | the index of the projectile among the atoms; -1 means the last atom |
| `distance` | float64 | 20.0 | Å | the length of its path |
| `skip` | float64 | 4.0 | Å | the length at the start of the path that is left out of the averages |
| `step` | float64 | 0.05 | Å | the largest step of the path |
| `timestep` | float64 | 5e-6 | ps | the largest time step. It limits the step below a speed of 10 000 Å/ps, which is 5 keV for hydrogen; above it, `step` does |
| `corrections` | int32 | 0 | | how many times each step is repeated with the potential found at its end |
| `restart` | str or os.PathLike | `None` | | a folder in which the ground state and the state of the run are saved, to [continue later](#long-runs) |
| `log` | str, os.PathLike or stream | `None` | | where to write a line for every step |

To convert an energy into a velocity, MDAPY uses the mass in the `mass` column or, without
one, the mass of the element of the projectile.

## Results

`electronic_stopping` returns a `StoppingPower`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `projectile` | str | | the element of the projectile |
| `direction` | (3,) float64 | | the unit vector of its velocity |
| `energies` | (E,) float64 | eV | as given |
| `velocities` | (E,) float64 | Å/ps | the speed at each energy |
| `stopping` | (E,) float64 | eV/Å | the stopping power, from the energy gained |
| `force_stopping` | (E,) float64 | eV/Å | the same from the force on the projectile |
| `skip` | float64 | Å | the length at the start of the path that is left out of the averages |
| `paths` | tuple of (T,) float64 | Å | for each energy, the distance traveled at each step |
| `gains` | tuple of (T,) float64 | eV | for each energy, the energy gained since the start, at each step |
| `forces` | tuple of (T,) float64 | eV/Å | for each energy, the force on the projectile against its velocity, at each step |

`table()` returns `(energies, stopping)` in the form that `ElectronicStopping` expects for
the element of the projectile. `ElectronicStopping` accepts no negative stopping power.
Averaging can leave one in an insulator below its threshold, and the table then contains 0
instead.

Choose the range of energies for the simulation:

- **Begin at a low enough energy.** Below the first energy of the table,
  `ElectronicStopping` has no friction, and also none below its own `min_energy` (10 eV by
  default). In a metal, the stopping power at low energy is proportional to the speed.
- **End at a high enough energy.** An atom faster than the last energy stops the simulation.

`averaged(skip, distance=None)` averages the same runs over another part of their paths.

## How it is computed

**The motion.** The atoms of the crystal stay in place and the projectile keeps its
velocity. The result is therefore the stopping power of the electrons at one velocity,
without the recoil of the atoms.

**The electrons.** The bands start from the ground state with the projectile at rest at its
starting point. They then follow

$$
i \frac{\partial \psi}{\partial t} = H[n(t), \mathbf{R}(t)]\, \psi ,
$$

with the occupations of the ground state. The exchange-correlation potential at each time
is that of the density at this time (the adiabatic approximation, [Runge and Gross
1984](../reference/references.md#runge1984)). A moving atom breaks the symmetry of the
crystal and also the symmetry between **k** and −**k**, so all wave vectors of the mesh
are computed.

**The steps.** Each step applies the exponential of the Hamiltonian at the midpoint of the
step ([Castro et al. 2004](../reference/references.md#castro2004)). The exponential is
summed in Chebyshev polynomials ([Tal-Ezer and Kosloff
1984](../reference/references.md#talezer1984)) to 1e-10, and the potential at the midpoint
is extrapolated from the last three steps. The error falls with the square of the step.

**The moving projectors.** The projectors of the moving atom's pseudopotential have the
phase exp(i**v**·**r**) of its motion ([Stengel et al.
2026](../reference/references.md#stengel2026)). Without this phase, an atom that moves
together with its electrons would behave differently from an atom at rest. For hydrogen,
the phase changes the stopping power by 0.1 % at 6 keV, 0.3 % at 25 keV and 1.4 % at 100
keV.

**Energy and force.** The stopping power is computed in two independent ways:

- `gains` is the total energy of the electrons in the field of the atoms at each step, minus
  its value at the start.
- The force on the projectile is minus the derivative of this energy with respect to its
  position, at fixed bands and velocity (the Hellmann–Feynman force). It includes the local
  pseudopotential, the projectors with their phase, the core charge and the other ions.
  `forces` is its component against the velocity.

Only the moving atom makes the Hamiltonian depend on time. The energy gained must
therefore equal the work of the force that keeps the projectile at its velocity, which is
the integral of `forces` along the path. The difference between the two comes from the
finite step and falls with its square: `stopping` and `force_stopping` differ by 0.1 to
0.2 % with the default `step` and by 0.01 % with 0.0125 Å.

**The average.** Both are averaged from `skip` to the end of the path with a sin² window. If
the path crosses two or more planes of atoms, this removes the rise and fall between the
planes, whatever their distance.

## What to converge

| What | How you see it | What to do |
|---|---|---|
| the start of the path: the electrons need a few Å to adjust to the moving atom | `averaged(4.0, 14.0)` differs from `averaged(6.0, 16.0)`, two windows of the same length | a larger `skip`, or a longer path |
| the length of the path | `averaged(4.0, 12.0)` differs from `averaged(4.0)` | a larger `distance`, in a cell that is longer along the path |
| the width of the cell across the path: the projectile meets its own wake, and long plasmons do not fit into the cell | a wider cell changes the result, at high speed first | a wider cell |
| the energy levels of the cell, which are too far apart for a slow projectile | the stopping power falls below the line S ∝ v | more k-points, a larger cell |
| the steps | `stopping` and `force_stopping` differ | a smaller `step`; at low speed a smaller `timestep` |

**The path must not return to its own line.** Otherwise the projectile meets electrons
that it has already disturbed, because the cell is periodic. `electronic_stopping` warns
when a path comes within 1 Å of its earlier line. In the example, the cell is 16.2 Å long
and the path 16 Å.

**The result depends on the line through the crystal.** In the middle of a channel, the
projectile does not meet any cores. If you need a table for atoms that move in all
directions, average over several lines, including some that pass close to the atoms, and
compute each line separately. Close to the atoms, the core electrons matter too. With the
3 electrons per atom in the pseudopotential of aluminum used here, the stopping power of
hydrogen away from the channels is too small above about 50 keV ([Schleife et al.
2015](../reference/references.md#schleife2015)).

## What it works with { #what-it-does-not-do }

`electronic_stopping` works with norm-conserving pseudopotentials and LDA, PBE or PBEsol,
without spin or with collinear moments. It raises `InvalidParameter` for:

- ultrasoft and PAW pseudopotentials, r2SCAN, HSE06 and DFT+U;
- spin-orbit coupling, noncollinear moments, spin spirals, `total_magnetization`,
  `constrain_moments` and `relax_moments`;
- `charge`, `dipole_correction`, `excitation`, `electron_temperature` and `rescue`;
- an `ecutrho` above four times `encut`;
- more processes (`comm`) than pairs of spin and k-point.

Two effects are missing. The atoms do not move under the forces. And the functional does not
remember the density at earlier times, so the friction that this memory would cause at low
speed is left out (a consequence of the adiabatic approximation).

## Long runs

Hydrogen in 256 atoms of aluminum takes 3.6 s per step on a GH200, or 20 minutes for one
energy. Set `restart` for such runs. The folder then contains the ground state and, updated
every five minutes, the bands of the run. If a job ends, repeat the same call to continue.
Energies that are already done are read from the folder, and you can add new ones. A folder
from another system, calculator or path raises an error.

With the `comm` of the calculator, several GPUs share the k-points and the spins of a run,
as in a [single calculation](gpus.md#one-configuration-on-several-gpus). Only the first
process writes the log and the files. A run that stopped can go on with another number of
GPUs.

The energies in a list do not depend on each other. You can therefore divide them among
several jobs that run at the same time, each with its own folder.

`log` gets a line as soon as each step is finished, and `numpy.loadtxt` can read it. The
columns are the energy of the projectile, the step, the time in fs, the path in Å, the
energy gained and the work of the force in eV, the force in eV/Å, the largest error of the
norm of a band, and the seconds since the start.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `dft` is not a `DFT`, or uses something [listed above](#what-it-does-not-do); the energies are not positive and ascending; `direction` is not a vector; `projectile` is not an atom; `distance`, `step` or `timestep` is not positive; `skip` leaves fewer than 8 steps; `corrections` is below 0; the `restart` folder belongs to another run |
| `MissingProperty` | the system has no `element` column |
| `CalculationFailed` | the self-consistent calculation does not converge, or the bands lose their norm |
| `MemoryError` | the GPU has too little memory. 256 atoms of aluminum need 26 GB |

## See also

- [`ElectronicStopping`](../simulation/electronic-stopping.md) applies the friction in
  molecular dynamics, and the [two-temperature model](../simulation/two-temperature.md)
  can receive the energy.
- [Hot electrons](hot-electrons.md) computes the tables for the two-temperature model.
- [SRIM](http://www.srim.org) computes the stopping of ions in matter from measurements.

If you use this function, please cite
[Schleife et al. (2015)](../reference/references.md#schleife2015), who compared the method
with measurements for hydrogen and helium in aluminum, and the papers named in
[How it is computed](#how-it-is-computed).
