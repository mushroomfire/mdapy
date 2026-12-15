# Phonons at finite temperature

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there · [LAMMPS](../simulation/in-lammps.md)</p>

`mdapy.properties.phonons.thermal_phonons(cell, potential, temperature)` gives the
phonons of a crystal at a temperature from [molecular dynamics](../simulation/running.md): the
force constants that best give the forces on the moving atoms. They hold what [harmonic phonons](phonons.md) leave out: the vibrations
feel the crystal away from its minimum, and the box has the size it has at that
temperature. `phonons_from_frames` does the same with frames from any dynamics,
such as *ab initio* molecular dynamics.

Copper with the EAM potential of Mishin et al., the file
[`Cu_mishin1.eam.alloy`](https://github.com/lammps/lammps/blob/develop/potentials/Cu_mishin1.eam.alloy)
of LAMMPS, which MDAPY's [EAM](../simulation/potentials/eam.md) reads; the dynamics run in MDAPY. The 120 ps of
dynamics of 256 atoms take about half a minute:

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

The result is a [`Phonons`](phonons.md#results): its frequencies, band structures,
densities of states and thermal properties are read as those of harmonic phonons.

The bands of copper at rest and hot. The hot crystal is larger, so its path through
the Brillouin zone is shorter in reciprocal space; its bands are drawn along the path
of the crystal at rest, stretched by the ratio of the lengths, so that the special
points meet:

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

*Copper with the EAM potential of Mishin et al.: the bands at rest, and at 1000 K,
softer by 9 to 17 %, as the crystal has expanded by 5.5 % in volume and the atoms
feel their neighbors further from where they rest.*

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cell` | `System` | | | the cell of the crystal, relaxed, periodic in every direction, with an `element` column; best its primitive cell |
| `potential` | `Calculator` | | | the interaction: any calculator of energies and forces; the dynamics run in MDAPY, or in LAMMPS for a [LAMMPS calculator](../simulation/potentials/lammps.md) |
| `temperature` | float64 | | K | the temperature |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | as in [`phonons`](phonons.md); by default the supercell nearest a cube that is at least twice the cutoff of the potential thick in every direction, and on the GPU twice the cutoff and the skin of 1 Å of the neighbor list, as its dynamics needs |
| `pressure` | float64 or `None` | 0 | GPa | the pressure at which the box takes its mean size first, with the symmetry of the crystal; `None` to keep the box of `cell` |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | float64 | 10 | ps | the time of each equilibration |
| `production` | float64 | 100 | ps | the time over which the frames are taken |
| `num_frames` | int32 | 200 | | the number of frames |
| `symmetry` | bool or `None` | `None` | | average the force constants over the symmetry operations of the crystal, found by [spglib](../analysis/space-group.md): `True`, `False`, or by default whenever spglib is installed |
| `seed` | int32 | 1 | | the seed of the random numbers |
| `progress` | callable | `None` | | called as `progress(done, total)` with the steps run |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which raises `Cancelled` |

The box first takes its mean size under the pressure with a Nosé–Hoover thermostat
and barostat; then a Langevin thermostat, which samples the vibrations as a
Nosé–Hoover one does not, keeps the atoms at the temperature while the frames are
taken. The `cell` of the result has the mean box at the temperature. The vibrations are
those of classical atoms, as in molecular dynamics, so well below the Debye
temperature [harmonic phonons](phonons.md) with the
[quasi-harmonic approximation](quasi-harmonic.md) are better.

## From frames of any dynamics

`phonons_from_frames(cell, frames, *, supercell, symmetry=None)` takes the atoms of
the supercell with a `forces` column, in the order `phonons` makes them: cells of
atoms in the order of `cell`, the third vector varying fastest. Frames are best far
enough apart in time to differ.

<!-- skip-test -->
```python
from mdapy.properties.phonons import phonons_from_frames

result = phonons_from_frames(cell, frames, supercell=4)
```

| Name | Type | Default | Meaning |
|---|---|---|---|
| `cell` | `System` | | the cell of the crystal with the atoms at their places at the volume of the frames, periodic in every direction, with an `element` or a `mass` column |
| `frames` | iterable of `System` | | the atoms of the supercell, with `forces` |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | repeats of the cell |
| `symmetry` | bool or `None` | `None` | as above |

For a crystal of some symmetry, [`force_constants`](force-constants.md) fits the same
frames with the symmetry of the crystal and the sum rule exact, from fewer of them, and
takes their atoms in any order: `force_constants(cell, frames).phonons()`. For copper in
4 × 4 × 4 primitive cells, with frames of random displacements of 0.08 Å as of a crystal
near room temperature, 3 to 5 frames give frequencies within 0.2 THz of those of 200
frames, where `phonons_from_frames` needs 10 to 20; with 200 frames the two agree to
0.006 THz. `phonons_from_frames` serves any crystal, also those of little symmetry with
many atoms in the cell, such as special quasirandom structures, which are too large for
the fit of `force_constants`.

## Definition

With $u_i$ the displacement of atom $i$ from its place and $f_i$ the force on it,
the force constants $\Phi$ minimize

$$
\sum_\mathrm{frames} \sum_i \Big| f_i + \sum_{j \ne i} \Phi_{ij} (u_j - u_i) \Big|^2,
$$

the same in every cell of the supercell, so that the crystal can translate freely
([Hellman et al. (2011)](../reference/references.md#hellman2011)). They are then made
symmetric under the exchange of the atoms of a pair and, with `symmetry`, averaged
over the symmetry operations of the crystal.

## Errors

`thermal_phonons` raises `InvalidParameter` for a box that is not periodic in every
direction, a temperature or a time that is not positive, a `potential` that is not a
calculator, too few frames for the force constants, or if the dynamics fail;
`MissingProperty` for a system without an `element` column; `Cancelled` when
cancelled. `phonons_from_frames` raises `InvalidParameter` for a frame with another
number of atoms, too few frames or an invalid supercell, and `MissingProperty` for a
frame without forces.

!!! quote "Please cite"
    [Hellman et al. (2011)](../reference/references.md#hellman2011) for the method.
