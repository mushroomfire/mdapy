# Laser pulses from TDDFT

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#laser-pulses)</p>

!!! warning "Experimental"
    This feature is new and has been checked on silicon and aluminum. Its interface may
    still change.

A femtosecond laser pulse excites the electrons of a crystal before the atoms can move. How
much energy the electrons take depends on the photon energy, on the strength of the field
and, in a strong field, on processes that absorb several photons at once.
`laser_excitation` computes this energy from first principles. The electrons follow the
field of the pulse in real time according to time-dependent density functional theory
(TDDFT), so weak and strong fields are treated alike.

The example sends a pulse of blue light, 3.1 eV or 400 nm, through silicon:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import LaserPulse, laser_excitation
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
dft = DFT(400.0, kpoints=(8, 8, 8), smearing="fixed")
pulse = LaserPulse(3.1, field=0.3, duration=0.01, polarization=(0, 0, 1))
run = laser_excitation(silicon, dft, pulse, restart="laser", log="laser.log")
run.absorbed_energy  # eV per atom
run.absorbed_density  # J/m³
run.excited_electrons[-1]  # per cell

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.plot(run.times * 1e3, run.field[:, 2])
    left.set(xlabel="time (fs)", ylabel="field (V/Å)")
    right.plot(run.times * 1e3, run.energies / len(silicon))
    right.set(xlabel="time (fs)", ylabel="energy gained (eV/atom)")
    plot.save(fig, "images/laser-silicon", formats=("png",))
```

![The field of a laser pulse in silicon, and the energy that the electrons gain](images/laser-silicon.png)

*Left: the field of the pulse. Right: the energy that the electrons have gained. It rises and
falls with the field, and what is left after 10 fs is absorbed: 0.53 eV per atom. PBE; 2
minutes on a V100.*

## The pulse

```text
LaserPulse(photon_energy=None, *, wavelength=None, field=None, intensity=None, duration,
           polarization, envelope="cos4", phase=0.0)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `photon_energy` | float64 | | eV | the photon energy; or give `wavelength` |
| `wavelength` | float64 | | nm | the wavelength in vacuum |
| `field` | float64 | | V/Å | the peak electric field; or give `intensity` |
| `intensity` | float64 | | W/cm² | the peak intensity cε<sub>0</sub>E²/2 of this field |
| `duration` | float64 | | ps | the whole length of the pulse. The field is zero afterwards |
| `polarization` | (3,) float64 or complex128 | | | the direction of the field, of any length. A complex vector gives circular or elliptic light, such as `(1, 1j, 0)` |
| `envelope` | str | `"cos4"` | | the envelope of the vector potential: `"cos4"` or `"cos2"` |
| `phase` | float64 | 0.0 | rad | the phase of the field at the middle of the pulse. With 0, the field has its peak there |

The attribute `fwhm` is the full width at half maximum of the intensity in ps: 0.26 of
`duration` with `"cos4"` and 0.36 with `"cos2"`. `vector_potential(times)` and
`electric_field(times)` return the pulse at any time, and `spectrum(energies)` returns its
energy at each photon energy. `LaserPulse.from_vector_potential(times, values)` makes a
pulse of any other form.

**The field is that inside the crystal.** It includes the response of the crystal and is
weaker than the field of the incoming light. For light at normal incidence from vacuum, the
field behind the surface is

$$
E = \frac{2}{|1 + n + i\kappa|}\, E_\text{in} ,
$$

where n + iκ is the `refractive_index` of the [optical spectrum](dielectric-function.md).
`intensity` is also computed from the field inside and without the refractive index. This
is the usual convention in such calculations.

## Parameters

```text
laser_excitation(system, dft, pulse, *, after=0.002, timestep=1e-5, corrections=0,
                 shift=True, move_atoms=False, restart=None, log=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal. It must be periodic along a, b and c and have an `element` column |
| `dft` | `DFT` | | | the calculator of the ground state |
| `pulse` | `LaserPulse` | | | the pulse |
| `after` | float64 | 0.002 | ps | how long to continue after the pulse. The absorbed energy is the average over this time |
| `timestep` | float64 | 1e-5 | ps | the largest time step, at most a tenth of the period of the light |
| `corrections` | int32 | 0 | | how many times each step is repeated with the potential found at its end |
| `shift` | bool | `True` | | shift the mesh of k-points by half a step, see [The mesh](#the-mesh) |
| `move_atoms` | bool | `False` | | let the atoms move, see [Atoms that move](#atoms-that-move) |
| `restart` | str or os.PathLike | `None` | | a folder in which the ground state and, every five minutes, the state of the run are saved. The same call continues from there |
| `log` | str, os.PathLike or stream | `None` | | where to write a line for every step |

## Results

`laser_excitation` returns a `LaserExcitation`. Its energies count from the start of the
run.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `pulse` | `LaserPulse` | | as given |
| `times` | (T,) float64 | ps | the times of the steps |
| `field` | (T, 3) float64 | V/Å | the electric field |
| `current` | (T, 3) float64 | A/m² | the density of the electric current |
| `energies` | (T,) float64 | eV per cell | the energy gained |
| `work` | (T,) float64 | eV per cell | the work of the field on the current |
| `excited_electrons` | (T,) float64 | per cell | the electrons that have left the bands they started in. NaN during the pulse and when the atoms move |
| `absorbed_energy` | float64 | eV per atom | the energy gained, averaged over the time after the pulse |
| `absorbed_density` | float64 | J/m³ | the same per volume |
| `positions` | (T, N, 3) float64 | Å | the positions of moving atoms, not folded back into the cell. `None` for atoms at rest |
| `velocities` | (T, N, 3) float64 | Å/ps | their velocities, or `None` |

`work` and `energies` are two independent measures of the same energy. Their difference
shows the error of the time step and falls with its square. `laser_excitation` warns if it
exceeds 1 % of the largest gain.

## Weak and strong fields

In a weak field, each electron absorbs one photon, and the absorbed energy is proportional to
the square of the field. Photons of 1.55 eV (800 nm) are too small for the direct gap of
silicon, which is 2.5 eV with PBE. Two of them are absorbed together, and the energy grows
with the fourth power of the field:

| Field (V/Å) | Intensity (W/cm²) | 3.1 eV: absorbed (eV/atom) | 1.55 eV: absorbed (eV/atom) |
|---:|---:|---:|---:|
| 0.05 | 3.3 × 10<sup>10</sup> | 0.0418 | 0.00023 |
| 0.1 | 1.3 × 10<sup>11</sup> | 0.152 | 0.0036 |
| 0.2 | 5.3 × 10<sup>11</sup> | 0.417 | 0.046 |
| 0.4 | 2.1 × 10<sup>12</sup> | 0.573 | 0.437 |
| 0.8 | 8.5 × 10<sup>12</sup> | 3.34 | 3.60 |

*Silicon, the calculator of the first example, pulses of 10 fs.* Doubling the field from 0.05 to
0.1 V/Å multiplies the absorbed energy by 3.6 at 3.1 eV and by 15 at 1.55 eV. From 0.2 to
0.4 V/Å, blue light hardly adds energy: the states that 3.1 eV connects are already
emptied and filled, and the field drives electrons back down.

## Metals and the two-temperature model

Give a metal an `electron_temperature`. The energy absorbed then tells how hot the electrons
are once they have collided, which is where a simulation with the [two-temperature
model](../simulation/two-temperature.md) begins:

<!-- skip-test -->
```python
import numpy as np

from mdapy.properties.electronic import hot_electrons

aluminum = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
warm = DFT(400.0, kpoints=(24, 24, 24), electron_temperature=6000.0)
red = LaserPulse(1.55, field=0.5, duration=0.01, polarization=(0, 0, 1))
absorbed = laser_excitation(aluminum, warm, red, shift=False).absorbed_energy

temperatures = np.arange(1000.0, 40001.0, 1000.0)
cold = DFT(400.0, kpoints=(12, 12, 12))
hot = hot_electrons(aluminum, cold, temperatures, method="fixed-dos", mesh=16)
start = np.interp(6000.0, hot.temperatures, hot.energy)
np.interp(start + absorbed, hot.energy, hot.temperatures)  # K
```

The electrons absorb 1.14 eV per atom and end at 16 400 K. On a V100 the pulse takes
4 minutes and the table of energies 2.

**The mesh of a metal** needs care, because few states take part. The absorbed energy in
eV per atom, with meshes through Γ and shifted ones side by side that take the same time:

| k-points: Γ / shifted | computed | 6000 K, 0.2 V/Å | 6000 K, 0.5 V/Å | 12 000 K, 0.5 V/Å |
|---|---|---:|---:|---:|
| 12 × 12 × 12 / 8 × 8 × 8 | 294 / 288 | 0.192 / 0.235 | 1.16 / 1.07 | 1.12 / 1.03 |
| 18 × 18 × 18 / 12 × 12 × 12 | 900 / 936 | 0.134 / 0.129 | 1.08 / 1.14 | 1.04 / 1.09 |
| 24 × 24 × 24 / 16 × 16 × 16 | 2028 / 2176 | 0.157 / 0.127 | 1.14 / 0.93 | 1.09 / 0.91 |
| 32 × 32 × 32 / 20 × 20 × 20 | 4624 / 4200 | 0.147 / 0.174 | 1.02 / 1.16 | 0.98 / 1.10 |

*Aluminum, 1.55 eV, 10 fs, with `timestep=2e-5`.*

The energies scatter from mesh to mesh, and neither kind of mesh is better. A higher
electron temperature hardly reduces this. Start with 6000 K, compute two or three dense meshes and
take their spread as the uncertainty. With `shift=False`, a mesh of the same cost has 1.5
times as many points along each direction.

## A spectrum from one kick

`kick_spectrum` computes the dielectric function in real time. A sudden weak kick of the
field excites all transitions at once, and the current that follows contains the whole
spectrum. The potential follows the density, so the result includes the response of the
electrons to each other, the local fields. [`dielectric_function`](dielectric-function.md)
leaves this out:

<!-- skip-test -->
```python
import numpy as np

from mdapy.properties.electronic import kick_spectrum

w = np.arange(1.0, 8.0, 0.02)
kick = kick_spectrum(silicon, dft, w, direction=(0, 0, 1), sigma=0.15)
alone = kick_spectrum(
    silicon, dft, w, direction=(0, 0, 1), sigma=0.15, interacting=False
)

with plot.style():
    fig, ax = plot.figure("single", 60)
    ax.plot(w, kick.epsilon.imag, label="TDDFT")
    ax.plot(w, alone.epsilon.imag, "--", label="independent electrons")
    ax.set(xlabel="photon energy (eV)", ylabel="Im ε")
    ax.legend()
    plot.save(fig, "images/laser-kick", formats=("png",))
```

![The absorption of silicon from the current after a kick, with and without the response of the electrons to each other](images/laser-kick.png)

*The imaginary part of the dielectric function of silicon. The response of the electrons
lowers the dielectric function at low energy from 13.5 to 12.9. PBE; 3 minutes for each
curve on a V100.*

```text
kick_spectrum(system, dft, energies, direction, *, sigma=0.1, damping=None,
              interacting=True, timestep=1e-5, corrections=0, shift=True, restart=None,
              log=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `energies` | (W,) float64 | | eV | the photon energies, positive |
| `direction` | (3,) float64 | | | the direction of the kick, of any length |
| `sigma` | float64 | 0.1 | eV | the width of the Gaussian that broadens each transition. The run lasts 4.5 ħ/`sigma`, which is 0.03 ps by default |
| `damping` | float64 | `None` | eV | the damping ħ/τ of the free carriers. Required for a metal |
| `interacting` | bool | `True` | | `False` keeps the potential of the ground state, for independent electrons |

The other parameters are those of `laser_excitation`. The result is a `KickSpectrum`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `direction` | (3,) float64 | | the unit vector of the kick |
| `energies` | (W,) float64 | eV | as given |
| `epsilon` | (W,) complex128 | | the dielectric function along the direction. A positive imaginary part means absorption |
| `plasma_frequency` | float64 | eV² | ħ²ω<sub>p</sub>² of the free carriers |
| `energy_loss` | (W,) float64 | | −Im 1/ε for a small momentum along the direction |
| `times`, `current` | (T,) float64 | ps, A/m² | the current after the kick |

In an insulator, `plasma_frequency` should be zero. What is left shows that the mesh is too
coarse. `epsilon` leaves it out.

## Atoms that move

With `move_atoms=True`, the atoms move under the forces of the excited electrons, of the
other atoms and of the field. They start with the `velocities` of the system, or at rest if it
has none. The energy gained then includes their motion, and the work includes that done on the
ions. A moving atom breaks the symmetry of the crystal, so the whole mesh is computed.

One run gives the motion from one starting point, in a cell that repeats: all copies of
an atom move alike. For a temperature, average over several starting points in a larger cell.

## The mesh

**Converge the mesh first.** It matters more than the time step or the cutoff. The field
moves the electrons through the Brillouin zone, and a coarse mesh gives a false current. For
the silicon of the first example, the absorbed energy in eV per atom is:

| k-points | 4 × 4 × 4 | 6 × 6 × 6 | 8 × 8 × 8 | 10 × 10 × 10 | 12 × 12 × 12 |
|---|---:|---:|---:|---:|---:|
| computed | 40 | 126 | 288 | 550 | 936 |
| absorbed | 0.545 | 0.528 | 0.531 | 0.536 | 0.532 |

**The shift.** By default, the mesh is shifted by half a step, away from Γ, where the crystal
keeps its symmetry. In a crystal with a gap, the shifted mesh is about as good as one with
twice as many points along each direction. The calculator itself is unchanged: `compute`
still uses the mesh through Γ.

**Symmetry.** Only the operations that leave the field unchanged reduce the number of
k-points: eight in a cubic crystal with the field along [001], two for circular light in this
plane. The states at **k** and −**k** differ in a field. In a face-centered cubic cell,
the shifted mesh is completed with its images under these operations. It then holds up to 4 N³
points, of which the symmetry leaves about as many as of the N³ alone. With
`symmetry=False` in the `DFT`, and with `move_atoms=True`, all of them may have to be computed.

## How it is computed

**The field.** It enters as a uniform vector potential **A**(t) with **E** = −d**A**/dt
([Bertsch et al. 2000](../reference/references.md#bertsch2000), [Yabana et al.
2012](../reference/references.md#yabana2012)). The bands follow

$$
i \frac{\partial \psi}{\partial t} = \left[ \tfrac{1}{2} (\mathbf{p} + \mathbf{A})^2
+ V_\text{loc} + V_\text{Hxc}[n(t)] + e^{-i\mathbf{A}\cdot\mathbf{r}} V_\text{NL}
e^{i\mathbf{A}\cdot\mathbf{r}} \right] \psi
$$

in atomic units, so the projectors of the pseudopotentials feel the field too. The current is
the derivative of the energy with respect to **A** and contains the part of the projectors.

**The steps** are those of [electronic stopping](electronic-stopping.md#how-it-is-computed): the
exponential of the Hamiltonian at the midpoint, summed in Chebyshev polynomials. The
k-points of small cells are computed together.

**What is missing.** The functional knows only the density at the same time (the adiabatic
approximation). The electrons do not collide with each other or with the vibrations of the
atoms. Their distribution after the pulse is therefore not a thermal one, the free carriers
of a metal give back the energy that the field lends them, and an indirect gap absorbs only at
the energies of the direct transitions. LDA and PBE gaps are too small, so
compare with experiments at a photon energy corrected by the error of the gap.

## What it works with { #limits }

Both functions work with norm-conserving pseudopotentials and LDA, PBE or PBEsol, without spin
or with collinear moments, at 0 K or with an `electron_temperature`. They raise
`InvalidParameter` for:

- ultrasoft and PAW pseudopotentials, r2SCAN, HSE06, DFT+U and the functionals of hot electrons;
- spin-orbit coupling, noncollinear moments, spin spirals, `total_magnetization`,
  `constrain_moments` and `relax_moments`;
- `charge`, `dipole_correction`, `excitation` and `rescue`;
- an electron temperature of 34 800 K or more, and an `ecutrho` above four times `encut`;
- more processes (`comm`) than pairs of spin and k-point.

With `comm`, several GPUs share the k-points and the spins. Two GPUs take 0.50 and four 0.25
of the time of one for silicon with 12 × 12 × 12 k-points.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `dft` is not a `DFT`, or uses something [listed above](#limits); two or none of `photon_energy` and `wavelength`, or of `field` and `intensity`, are given; a parameter is out of its range; `timestep` is more than a tenth of the period of the light; a kick of a metal has no `damping`; the `restart` folder belongs to another run |
| `MissingProperty` | the system has no `element` column |
| `CalculationFailed` | the self-consistent calculation does not converge, or the bands lose their norm |
| `MemoryError` | the GPU has too little memory |

## See also

- [Optical spectra](dielectric-function.md) gives the refractive index and the reflected
  part of the light.
- The [two-temperature model](../simulation/two-temperature.md) follows the heat from the
  electrons to the atoms, and [Hot electrons](hot-electrons.md) computes its tables.

If you use these functions, please cite
[Yabana et al. (2012)](../reference/references.md#yabana2012), and for `kick_spectrum`
[Bertsch et al. (2000)](../reference/references.md#bertsch2000).
