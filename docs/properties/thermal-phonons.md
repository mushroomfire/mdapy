# Phonons at finite temperature

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there · [LAMMPS](../simulation/in-lammps.md)</p>

In a hot crystal, the atoms move so far from their places that their vibrations are no
longer harmonic, and the crystal has expanded. Both change the frequencies, and [harmonic
phonons](phonons.md) do not include either. `thermal_phonons` runs [molecular
dynamics](../simulation/running.md) at the temperature and finds the force constants that
describe the forces on the moving atoms best. If you already have frames from other
dynamics, such as *ab initio* molecular dynamics, use
[`phonons_from_frames`](#from-frames-of-any-dynamics).

The example is copper with the EAM potential of Mishin et al., from the file
[`Cu_mishin1.eam.alloy`](https://github.com/lammps/lammps/blob/develop/potentials/Cu_mishin1.eam.alloy)
of LAMMPS. The 120 ps of dynamics with 256 atoms take about half a minute:

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell, thermal_phonons
from mdapy.simulation import minimize

potential = EAM("Cu_mishin1.eam.alloy")
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)

cold = phonons(cell, potential)
hot = thermal_phonons(cell, potential, 1000.0)  # a Phonons, as phonons gives
hot.band_structure("fcc")
hot.dos(20)
hot.thermal([1000.0])
```

`thermal_phonons` returns a [`Phonons`](phonons.md#results), so you get band structures,
densities of states and thermodynamic properties in the same way as for harmonic phonons.

To compare the two sets of bands, the script below stretches the path of the hot crystal.
The hot crystal is larger, so its path in reciprocal space is shorter. After the stretch the
special points coincide:

<!-- skip-test -->
```python
from mdapy.visualization import plot

at_rest = cold.band_structure("fcc")
with plot.style():
    fig, ax = plot.figure("single")
    for result, name, color in ((cold, "at rest", "0.6"), (hot, "1000 K", "#0072B2")):
        bands = result.band_structure("fcc")
        along = bands.distances * at_rest.distances[-1] / bands.distances[-1]
        lines = ax.plot(along, bands.frequencies, color=color, lw=1.2)
        lines[0].set_label(name)
    bands = at_rest
    ax.set_xticks([d for d, _ in bands.labels], [label for _, label in bands.labels])
    for d, _ in bands.labels:
        ax.axvline(d, color="0.8", lw=0.6)
    ax.set_xlim(bands.distances[0], bands.distances[-1])
    ax.set_ylim(0, None)
    ax.set_ylabel("Frequency (THz)")
    ax.legend(frameon=False, loc="upper right")
    plot.save(fig, "images/thermal-phonons", formats=("png",))
```

![Phonons of copper at rest and at 1000 K](images/thermal-phonons.png)

*Phonon bands of copper, harmonic (gray) and at 1000 K (blue). At 1000 K the frequencies are
9 to 17 % lower. The crystal has expanded by 5.5 % in volume, and the atoms move further
from their places.*

**When to use it.** The atoms in molecular dynamics are classical. Well below the Debye
temperature, where quantum effects matter, use [self-consistent
phonons](self-consistent-phonons.md), or harmonic phonons with the [quasi-harmonic
approximation](quasi-harmonic.md).

## Parameters

`thermal_phonons(cell, potential, temperature, *, supercell=None, pressure=0.0, timestep=0.001, equilibration=10.0, production=100.0, num_frames=200, symmetry=None, seed=1, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cell` | `System` | | | the relaxed cell of the crystal, periodic in every direction, with an `element` column. The primitive cell needs the fewest frames |
| `potential` | `Calculator` | | | any calculator of energies and forces. The dynamics run in MDAPY, or in LAMMPS with a [LAMMPS calculator](../simulation/potentials/lammps.md) |
| `temperature` | float64 | | K | the temperature |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | the supercell in which the atoms move, with the same default as in [`phonons`](phonons.md#parameters) |
| `pressure` | float64 or `None` | 0 | GPa | the pressure at which the size of the box is determined first. With `None` the box of `cell` is kept |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | float64 | 10 | ps | the time of each equilibration |
| `production` | float64 | 100 | ps | the time over which the frames are recorded |
| `num_frames` | int32 | 200 | | the number of frames |
| `symmetry` | bool or `None` | `None` | | whether to average the force constants over the symmetry operations of the crystal, found by [spglib](../analysis/space-group.md). `None` means `True` |
| `seed` | int32 | 1 | | the seed of the random numbers |
| `progress` | callable | `None` | | called as `progress(done, total)` with the steps run |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which raises `Cancelled` |

The simulation has these steps:

1. Under the pressure, a Nosé–Hoover thermostat and barostat bring the box to its mean size
   at the temperature. The mean box keeps the symmetry of the crystal. With `pressure=None`
   this step is left out.
2. The atoms are equilibrated in this box with a Langevin thermostat, and then the frames
   are recorded. A Langevin thermostat is used because a Nosé–Hoover thermostat does not
   sample nearly harmonic vibrations correctly.
3. The force constants are fitted to the forces in the frames.

The `cell` of the result has the mean box at the temperature.

## From frames of any dynamics

`phonons_from_frames(cell, frames, *, supercell, symmetry=None)` fits the force constants to
your own frames:

<!-- skip-test -->
```python
from mdapy.properties.phonons import phonons_from_frames

result = phonons_from_frames(cell, frames, supercell=4)
```

| Name | Type | Default | Meaning |
|---|---|---|---|
| `cell` | `System` | | the cell of the crystal at the volume of the frames, with the atoms at their ideal places, periodic in every direction, with an `element` or a `mass` column |
| `frames` | iterable of `System` | | frames of the supercell with a `forces` column. Take them far enough apart in time that they differ |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | how often the cell is repeated in the frames, or the integer matrix |
| `symmetry` | bool or `None` | `None` | as for `thermal_phonons` |

The atoms of each frame must be in the order of the supercells that MDAPY makes, one cell
after the other, with the third vector of the cell varying fastest. If your frames have
another order, use `force_constants`, which matches the atoms by position. At least 3 frames
for each atom of the cell are needed, and more give a better fit.

**Which function to use.** [`force_constants`](force-constants.md) can fit the same frames,
with `force_constants(cell, frames).phonons()`. It uses the symmetry already in the fit, and
therefore needs fewer frames. An example is copper in 4 × 4 × 4 primitive cells with random
displacements of 0.08 Å, about those near room temperature. `force_constants` needs 3 to 5
frames to come within 0.2 THz of the result of 200 frames, and `phonons_from_frames` needs
10 to 20. With 200 frames the two agree to 0.006 THz. `phonons_from_frames` is the better
choice for cells with many atoms and little symmetry, such as special quasirandom
structures, for which the fit of `force_constants` needs too much memory.

## Errors

`thermal_phonons` raises

- `InvalidParameter` when the box is not periodic in every direction, the temperature or a
  time is not positive, `num_frames` or `seed` is below 1, `potential` is not a calculator,
  there are too few frames for the force constants, or the dynamics fail;
- `MissingProperty` when the system has no `element` column;
- `Cancelled` when it is cancelled.

`phonons_from_frames` raises `InvalidParameter` when the box is not periodic in every
direction, an atom has neither element nor mass, a frame has another number of atoms than
the supercell, there are too few frames, or `supercell` is not valid. It raises
`MissingProperty` when a frame has no forces.

## Definition

Let $u_i$ be the displacement of atom $i$ from its place and $f_i$ the force on it. The
force constants $\Phi$ minimize

$$
\sum_\mathrm{frames} \sum_i \Big| f_i + \sum_{j \ne i} \Phi_{ij} (u_j - u_i) \Big|^2,
$$

and are the same in every cell of the supercell. Only differences of displacements appear,
so moving the whole crystal costs no energy ([Hellman et al.
(2011)](../reference/references.md#hellman2011)). MDAPY then makes the force constants
symmetric under the exchange of the two atoms of a pair and, with `symmetry`, averages them
over the symmetry operations of the crystal that map the supercell onto itself.

!!! quote "Please cite"
    [Hellman et al. (2011)](../reference/references.md#hellman2011) for the method.
