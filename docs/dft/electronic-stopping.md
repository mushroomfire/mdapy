# Electronic stopping from TDDFT

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#electronic-stopping)</p>

!!! warning "Experimental"
    New in this version and checked on hydrogen in aluminium and in lithium fluoride;
    its interface may still change.

A fast atom loses energy to the electrons it passes. `electronic_stopping` computes how
much, from the electrons themselves: it takes one atom, the projectile, through a
crystal at a constant velocity, lets the electrons follow in real time by
time-dependent density functional theory, and gives the energy they gain per length of
the path, the electronic stopping power. Its table goes straight into
[`ElectronicStopping`](../simulation/electronic-stopping.md), the friction of the
electrons in molecular dynamics. A proton in aluminium, along the middle of a [100]
channel:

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

![The force on a proton along its path through aluminium at three energies, and its stopping power](images/stopping-power-aluminium.png)

*Left: the force that holds the proton back, which rises and falls as it passes the
planes of atoms. Right: the stopping power, the mean of that force. PBE; the seven energies take 18 minutes on a GH200.*

## Parameters

```text
electronic_stopping(system, dft, energies, direction, *, projectile=-1, distance=20.0,
                    skip=4.0, step=0.05, timestep=5e-6, corrections=0, restart=None,
                    log=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal and the projectile where its path starts, periodic along a, b and c, with an `element` column |
| `dft` | `DFT` | | | the calculator of the ground state |
| `energies` | (E,) float64 | | eV | the kinetic energies of the projectile, positive and ascending |
| `direction` | (3,) float64 | | | the direction of its velocity, of any length |
| `projectile` | int32 | -1 | | the index of the projectile among the atoms; -1, the last |
| `distance` | float64 | 20.0 | Å | the length of its path |
| `skip` | float64 | 4.0 | Å | the length at the start of the path that the averages leave out |
| `step` | float64 | 0.05 | Å | the largest step of the path |
| `timestep` | float64 | 5e-6 | ps | the largest time step; it is the one that counts below 10 000 Å/ps, for hydrogen 5 keV |
| `corrections` | int32 | 0 | | how often each step is taken again from the potential at its own end |
| `restart` | str or os.PathLike | `None` | | a folder that keeps the ground state and the state of the run |
| `log` | str, os.PathLike or stream | `None` | | a line of every step |

The mass that turns an energy into a velocity is that of the element of the
projectile, or of a `mass` column.

## Results

`StoppingPower` holds:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `projectile` | str | | the element of the projectile |
| `direction` | (3,) float64 | | the unit vector of its velocity |
| `energies` | (E,) float64 | eV | as given |
| `velocities` | (E,) float64 | Å/ps | the speed at each energy |
| `stopping` | (E,) float64 | eV/Å | the stopping power, from the energy gained |
| `force_stopping` | (E,) float64 | eV/Å | the same from the force on the projectile |
| `skip` | float64 | Å | the start of the path that the averages leave out |
| `paths` | tuple of (T,) float64 | Å | for each energy, the length of the path at each step |
| `gains` | tuple of (T,) float64 | eV | the energy gained since the start |
| `forces` | tuple of (T,) float64 | eV/Å | the force on the projectile against its velocity |

`table()` gives `(energies, stopping)` as `ElectronicStopping` takes them for the
element of the projectile. Below the first energy of a table `ElectronicStopping` has
no friction, so the table should start low enough; in a metal the stopping power is
proportional to the speed there. `averaged(skip, distance=None)` averages the same runs
over another part of their paths.

## How it is computed

- The atoms of the crystal stay where they are and the projectile keeps its velocity,
  so that the stopping power is that of the electrons at one velocity, without the
  recoil of the atoms.
- The bands start from the ground state with the projectile at rest at its first place, and follow
  $$i \frac{\partial \psi}{\partial t} = H[n(t), \mathbf{R}(t)]\, \psi ,$$
  with the occupations of the ground state and the exchange and correlation of the
  density at each time (the adiabatic approximation of
  [Runge and Gross 1984](../reference/references.md#runge1984)). A moving atom leaves
  neither the symmetry of the crystal nor that of **k** and −**k**, so the whole mesh
  of wave vectors is carried.
- A step is the exponential of the Hamiltonian at its midpoint
  ([Castro et al. 2004](../reference/references.md#castro2004)), summed in Chebyshev
  polynomials ([Tal-Ezer and Kosloff 1984](../reference/references.md#talezer1984)) to
  1e-10; the potential there is extrapolated from the last three steps. The error
  falls with the square of the step.
- The projectors of the moving atom's pseudopotential carry the phase
  exp(i**v**·**r**) of its motion
  ([Stengel et al. 2026](../reference/references.md#stengel2026)). Without it an atom
  and the electrons that move with it would not be the atom at rest. For hydrogen it
  changes the stopping power by 0.1 % at 6 keV, 0.3 % at 25 keV and 1.4 % at 100 keV.
- `gains` is the total energy of the electrons in the field of the atoms at each step,
  less that at the start. `forces` is minus the derivative of that energy by the place of
  the projectile with the bands and the velocity held (the force of Hellmann and
  Feynman: the local pseudopotential, the projectors with their phase, the core charge
  and the other ions), taken against the velocity. Only the moving atom makes the
  Hamiltonian depend on time, so the integral of `forces` along the path, the work of
  whatever holds the projectile at its velocity, is the energy gained. The two are
  computed independently, and what the steps leave between them falls with the square of
  the step: 0.1 to 0.2 % between `stopping` and `force_stopping` with the default
  `step`, 0.01 % with 0.0125 Å.
- Both are averaged from `skip` to the end of the path under a window sin², which takes
  out the rise and fall over the planes of atoms without knowing their period, once the
  path holds two or more of them.

## What to converge

| What | How it shows | What to do |
|---|---|---|
| the start: the electrons need the first few Å to settle around the moving atom | `averaged(6.0)` differs from `averaged(4.0)` beyond the rise and fall that a longer path removes | a larger `skip` |
| the length of the path | the same | a longer `distance`, in a cell longer along it |
| the size of the cell across the path: the projectile meets its own wake, and long plasmons do not fit | a wider cell gives another value, first at high speed | a wider cell |
| the levels of the cell, too far apart for a slow projectile | the stopping power falls below the line S ∝ v | more k-points, a larger cell |
| the steps | `stopping` and `force_stopping` part | a smaller `step`; at low speed a smaller `timestep` |

The path must not come back to where it was: through the periodic cell the projectile
would run into the electrons it has disturbed. `electronic_stopping` warns when a path
comes within 1 Å of its own line again. In the example the cell is 16.2 Å long and the path 16 Å.

What a crystal gives depends on the line. In the middle of a channel the projectile
meets no cores; a table for atoms going in all directions is the average over lines
that pass the atoms closely too, run one by one. There the core electrons matter as
well: with the 3 electrons per atom that the pseudopotential of aluminium has here, the
stopping power of hydrogen off the channels is too small above about 50 keV
([Schleife et al. 2015](../reference/references.md#schleife2015)).

## What it does not do

It takes norm-conserving pseudopotentials with LDA, PBE or PBEsol, without spin or with
collinear moments, on one GPU for each call. Ultrasoft and PAW pseudopotentials,
r2SCAN, HSE06, DFT+U, spin-orbit coupling, charged cells, `excitation`, `relax_moments`,
`rescue`, constrained moments and several GPUs are refused.
The atoms do not move by the forces, and the functional has no memory of the density at earlier
times, whose friction the adiabatic approximation leaves out at low speed.

## Long runs

Hydrogen in 256 atoms of aluminium takes 3.6 s a step on a GH200, 20 minutes for an
energy. With
`restart` the folder keeps the ground state and, every five minutes, the
bands of the run, and the same call goes on from there after a job ends; energies
that are done are read back, and new ones can be added. A folder of another system,
calculator or path is refused. The energies of a list are independent: jobs side by
side, each with its own folder, share them out.

`log` gets a line of each step as it is done, which `numpy.loadtxt` reads: the energy
of the projectile, the step, the time in fs, the path in Å, the energy gained and the work of the force
in eV, the force in eV/Å, the largest error of the norm of a band, and
the seconds since the start.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `dft` is not `DFT`, or has what the propagation lacks; energies that are not positive and ascending; a `direction` that is not a vector; a `projectile` that is not an atom; `distance`, `step` or `timestep` that is not positive; a `skip` that leaves fewer than 8 steps; `corrections` below 0; a `restart` of another run |
| `MissingProperty` | the system has no `element` column |
| `CalculationFailed` | the self-consistent field does not converge, or the bands lose their norm |
| `MemoryError` | the GPU has too little memory: 256 atoms of aluminium take 26 GB |

## See also

- [`ElectronicStopping`](../simulation/electronic-stopping.md), the friction in
  molecular dynamics, and the [two-temperature model](../simulation/two-temperature.md)
  that the energy can go to
- [Hot electrons](hot-electrons.md), the tables of that model
- [SRIM](http://www.srim.org), the stopping of ions in matter from measurements

If you use it, cite [Schleife et al. (2015)](../reference/references.md#schleife2015),
who compared the method with measurements for hydrogen and helium in aluminium, and
the papers of the steps above.
