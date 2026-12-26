# Minimum energy paths

<p class="runs-on" markdown>**Runs on** the processor, on [many processes](#on-many-processes) · the [GPU](gpu.md) with a potential there · any calculator, each image a calculation of its own</p>

How high is the barrier when a vacancy jumps, or when one crystal structure turns into
another? If you know the state before and the state after the event, `neb` finds the minimum
energy path between them, and with it the barrier. If you only know the state before, use
the [dimer method](dimer.md).

The method is the nudged elastic band ([Jónsson et al.
(1998)](../reference/references.md#jonsson1998)). It places a chain of configurations, the
*images*, between the two states and relaxes all of them together until they lie on the
path. The image of highest energy climbs to the saddle point ([Henkelman et al.
(2000)](../reference/references.md#henkelman2000a)). The barrier is its energy minus the
energy of the initial state.

In this example, a vacancy in copper jumps to a neighboring site:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize, neb
from mdapy.visualization import plot

potential = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
x = crystal["positions"]
neighbor = np.argmin(np.linalg.norm(x - [a / 2, a / 2, 0.0], axis=1))
hopped = x.copy()
hopped[neighbor] = x[0]  # the neighbor in the place of atom 0
keep = np.arange(len(crystal)) > 0  # atom 0 leaves the vacancy

# the two states, each relaxed: the vacancy before and after the hop
initial = minimize(crystal.filter(keep), potential, max_force=1e-4).system
final = crystal.with_columns(positions=hopped).filter(keep)
final = minimize(final, potential, max_force=1e-4).system

band = neb(initial, final, potential, images=5, max_force=1e-3)
print(f"{band.barrier:.3f} eV after {band.steps} steps")  # 0.551 eV after 82 steps

distance, energy = band.profile()
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(distance, energy - band.energies[0], color="0.5")
    ax.plot(band.distances, band.energies - band.energies[0], "o")
    ax.set_xlabel("Distance along the band (Å)")
    ax.set_ylabel("Energy (eV)")
    plot.save(fig, "images/neb", formats=("png",))
```

![The band of a vacancy hop in copper](images/neb.png)

*Energy along the path. The points are the two states and the five images between them, and
the line is the energy between the images.*

The middle image has climbed to the saddle point. There the jumping atom squeezes between
the four atoms that are neighbors of both its old and its new site. The barrier is 0.551 eV
with Zhou's EAM.

## Before you start

- **Relax both states** with [`minimize`](minimize.md) and the same calculator. They must be
  minima of the energy.
- **Keep the atoms in the same order** in both states.
- **Start near the path you are looking for.** The band finds the path closest to its start.
  If two paths connect the states, pass your own starting images as `images`.
- **Use `interpolation="idpp"` when atoms rotate**, as in a molecule or a group on a
  surface. By default the band starts on the straight line between the states, which would
  bring such atoms too close to each other. With `"idpp"`, the starting images are first
  relaxed on the image dependent pair potential of [Smidstrup et al.
  (2014)](../reference/references.md#smidstrup2014). It keeps the distance of each pair of
  atoms within 6 Å near the value interpolated between the two states.

## Parameters

`mdapy.simulation.neb(initial, final, calculator, *, images=5, climb=True, spring=1.0, interpolation="linear", max_force=0.01, max_steps=1000, max_step=0.1, timestep=0.001, cell=None, pressure=0.0, max_stress=1e-2, callback=None, log=None, log_every=10, comm=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `initial`, `final` | `System` | | | the two states, relaxed, with the same atoms in the same order and the same box, and with a `mass` or an `element` column. To keep atoms still along some directions, add a `movable` column, (N, 3) bool, to the initial state that is False there. With `cell`, each state has its own box, see [Changing boxes](#changing-boxes) |
| `calculator` | `Calculator` or sequence of `Calculator` | | | computes the energies and the forces, and with `cell` the virial. With one calculator for each image, the images are computed at the same time, see [Calculators](#calculators) |
| `images` | int32 or sequence of `System` | 5 | | the number of images between the states, or the images to start from, for example from an earlier band |
| `climb` | bool | True | | whether the image of highest energy climbs to the saddle point |
| `spring` | float64 | 1.0 | eV/Å² | the constant of the springs between the images (`Kspring` in `fix neb` of LAMMPS) |
| `interpolation` | str | `"linear"` | | how the starting images are made: `"linear"` or `"idpp"`, see [above](#before-you-start). Each atom takes the shortest way through the periodic boundaries |
| `max_force` | float64 | 0.01 | eV/Å | the band has converged when the force of the band on every atom of the images is smaller than this |
| `max_steps` | int32 | 1000 | | largest number of steps |
| `max_step` | float64 | 0.1 | Å | the largest distance that an atom moves along x, y or z in one step |
| `timestep` | float64 | 0.001 | ps | the first time step of FIRE |
| `cell` | str | `None` | | how the box of each image may change along its periodic directions, as in [`minimize`](minimize.md#relaxing-the-box): `None` (not at all), `"isotropic"` (by one factor), `"axes"` (by a factor along each Cartesian axis) or `"full"` (by any strain without rotation) |
| `pressure` | float64 | 0.0 | GPa | the pressure on the boxes, with `cell`. The energies of the band are then enthalpies |
| `max_stress` | float64 | 1e-2 | GPa | with `cell`, every component of the stress of the band on the boxes must also be smaller than this |
| `callback` | callable | `None` | | a function called after each step as `callback(step, images, energies, max_force)`, where `images` is the band as a tuple of `System`. If it returns True the band stops |
| `log` | str, path or stream | `None` | | a file, which is overwritten, or a stream to write a log to, in the format of the [log of molecular dynamics](records.md#log). See [The log](#the-log) |
| `log_every` | int32 | 10 | | number of steps between two rows of the log |
| `comm` | mpi4py communicator | `None` | | the processes that share the images, by default all that MPI started. With `MPI.COMM_SELF` each process computes a band of its own. You also need it for a LAMMPS calculator that runs on several processes. See [On many processes](processes.md#a-simulation-on-each-process) |

### The log

The log starts with a heading and ends with a line that says how the band ended. Every
`log_every` steps, and at the last step, it has a row with `step`, `max_force` (eV/Å),
`barrier` (eV), `highest` (the image of highest energy), `max_stress` (GPa, with `cell`) and
`wall` (s).

## Results

`neb` returns an `NEBResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `images` | tuple of `System` | the band, including the two states at its ends. Each image has the `forces` of the calculator as a column and its `energy` in `info`. With `cell`, each has its own box and its `virial` in `info` |
| `energies` | (M,) float64 | the energy of each image in eV, or the enthalpy with `cell` |
| `distances` | (M,) float64 | the distance of each image from the first one along the band in Å. This is the sum of the lengths of the steps between images, over all atoms. See also [Shifts of whole images](#shifts-of-whole-images) and [Changing boxes](#changing-boxes) |
| `barrier` | float64 | the highest energy of the band minus the energy of the initial state, in eV |
| `highest` | int32 | the index of the image of highest energy, which is at the saddle point with `climb` |
| `converged` | bool | whether the largest force of the band is below `max_force` and, with `cell`, the largest stress below `max_stress` |
| `steps` | int32 | number of steps taken |
| `max_force` | float64 | the largest force of the band on an atom of an image, in eV/Å |
| `max_stress` | float64 or None | the largest component of the stress of the band on the box of an image, in GPa. `None` without `cell` |

`profile(points=200)` returns the energy between the images as `(distances, energies)`.
Between two neighboring images it is a cubic that passes through both energies, with the
slopes that follow from the forces along the band. For the barrier of the reverse event, use
`band.energies.max() - band.energies[-1]`.

## The band

**Forces.** Each image feels the forces of the potential across the band only, because their
part along the band is removed. Along the band, it feels the springs to its two neighbors.
The force of the springs is their constant times the difference between the distances to the
next and to the previous image. The images therefore slide down to the path and stay evenly
spaced along it.

**Direction of the band.** The tangent at an image points to its neighbor of higher energy
([Henkelman and Jónsson (2000)](../reference/references.md#henkelman2000b)). At a maximum or
a minimum of the energy it is a mixture of both directions, weighted by the energies. This
keeps the band free of kinks.

**Climbing image.** The image of highest energy feels no springs, and the force along the
band acts on it with the opposite sign. It therefore moves up along the band and down across
it until it reaches the saddle point, where all forces vanish. With `climb=False` the
highest image stays somewhat below the saddle point. `profile` then gives a better estimate
of the barrier.

**Relaxation.** All images move together as one system, by the FIRE 2.0 dynamics of
[`minimize`](minimize.md) and with the masses of the atoms. This is also how LAMMPS relaxes
a band with `neb`, `fix neb` and `min_style fire`. There is one difference: LAMMPS first
relaxes the band without a climbing image and then lets the image climb that is highest at
that moment. In MDAPY, as in ASE, the image that is currently highest climbs from the start.
Both reach the same saddle point.

### Shifts of whole images

When all atoms of an image move together, neither its energy nor its forces change, but the
springs would count this shift as a distance. A final state that is shifted as a whole would
then pull the band off its path. Small rounding errors in the sum of the forces would also
carry the images away.

MDAPY therefore removes these shifts, as proposed by [Melander et al.
(2015)](../reference/references.md#melander2015). It subtracts the mean displacement of the
atoms from the steps between images, the tangents and `distances`, and the mean force from
the forces of the band.

It does not do so in two cases, in which the place of the atoms matters:

- some atoms are held by a `movable` column;
- the calculator is `Springs`, which ties atoms to places, alone or in an `Overlay`.

MDAPY cannot see other interactions that tie atoms to places. Examples are a LAMMPS
calculator with `fix spring/self`, a wall or an electric field, an ASE calculator with an
external field, or your own calculator. In such a case, hold one atom with `movable`, and
the shifts count again.

## Changing boxes

In a phase transition the box changes together with the atoms. With `cell`, `neb` finds such
paths at a given `pressure`, using the generalized solid-state band of [Sheppard et al.
(2012)](../reference/references.md#sheppard2012). The energies of the band are then
enthalpies, the energy plus the pressure times the volume. At the saddle point, no force
acts on the atoms, and the stress of the box balances the pressure.

The example is the Bain path, which turns bcc into fcc. The cube of bcc with its two atoms
is stretched along one axis until c/a = √2. In tungsten with this potential, both structures
are minima at 0 and at 10 GPa:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize, neb
from mdapy.visualization import plot

potential = EAM.zhou(["W"])
bcc = build_crystal("bcc", 3.165, elements="W")  # two atoms, c/a = 1
# the same two atoms at c/a = √2: fcc, its cubic box turned by 45° about z
fcc = bcc.with_box(
    bcc.box.matrix @ np.diag([0.89, 0.89, 0.89 * 2**0.5]), scale_positions=True
)

with plot.style():
    fig, ax = plot.figure("single", 70)
    for pressure in (0.0, 10.0):
        # each state a minimum of the enthalpy, its box free along its axes
        ends = [
            minimize(s, potential, cell="axes", pressure=pressure,
                     max_force=1e-6, max_stress=1e-5).system
            for s in (bcc, fcc)
        ]  # fmt: skip
        band = neb(
            *ends, potential, images=7, cell="axes", pressure=pressure,
            max_force=1e-4, max_stress=1e-4,
        )  # fmt: skip
        a, _, c = np.diag(band.images[band.highest].box.matrix)
        # 0.0 GPa: 0.190 eV/atom at c/a 1.233; 10.0 GPa: 0.254 eV/atom at c/a 1.295
        print(f"{pressure} GPa: {band.barrier / 2:.3f} eV/atom at c/a {c / a:.3f}")
        distance, enthalpy = band.profile()
        (line,) = ax.plot(distance, (enthalpy - band.energies[0]) / 2,
                          label=f"{pressure:g} GPa")  # fmt: skip
        ax.plot(band.distances, (band.energies - band.energies[0]) / 2, "o",
                color=line.get_color())  # fmt: skip
    ax.set_xlabel("Distance along the band (Å)")
    ax.set_ylabel("Enthalpy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/neb_bain", formats=("png",))
```

![The path of Bain in tungsten at two pressures](images/neb_bain.png)

*Enthalpy along the Bain path from bcc (left) to fcc (right) in tungsten with Zhou's EAM, at
0 and 10 GPa.*

The pressure raises the saddle point from 0.190 to 0.254 eV per atom and moves it toward
fcc, from c/a = 1.233 to 1.295. To check the result, the enthalpy was minimized over the box
at fixed c/a. The maximum of this curve agrees with the saddle point to 1e-9 eV.

!!! warning "Larger boxes may find another path"
    With two atoms, the crystal stays tetragonal along the whole band. In a larger box, the
    atoms can also shuffle against each other. In tungsten with Zhou's EAM, the tetragonal
    crystal is unstable to such shuffles from about c/a = 1.2 on. A band that starts on the
    tetragonal path stays there only as long as nothing breaks its symmetry. The rounding of
    single precision on a GPU is enough to break it. The band then finds a lower path with a
    lower saddle point.

**Conditions for the states.** Each state must be a minimum of the enthalpy, so relax it
with `minimize` and the same `cell` and `pressure`. The box of the final state must follow
from the initial one by a strain that `cell` allows, as fcc follows from bcc along the axes
here. The final box may also be rotated. MDAPY removes this rotation, so the final image of
the result has the orientation of the initial state.

**The variables of an image** are the same as in `minimize` with `cell`: the positions of
the atoms in the box of the initial state, and the strain from that box to the box of the
image. The strain counts as three more atoms with the mean mass. It is scaled so that a step
of the strain is about as long as a step of an atom (the "Jacobian" of Sheppard et al.). The
springs, the tangent, the climbing image and `distances` treat all these variables alike.

## Calculators

**One calculator for all images** is the fastest choice for the potentials of MDAPY. The
images are computed one after another, each on all threads or on the GPU. A step of the band
takes about as long as computing each image once.

**One calculator for each image** makes sense for programs that run on their own, such as
[VASP](potentials/vasp.md). The images are then computed at the same time, each in its own
thread. Give each calculator a directory of its own, and request enough processors for all
of them:

<!-- skip-test -->
```python
from mdapy.calculators import VASP

incar = {"ENCUT": 400, "EDIFF": 1e-6, "ISMEAR": 1, "SIGMA": 0.2}
command = "srun --exact -n 32 vasp_std"  # 32 processes for each image
calculators = [
    VASP(incar, kpoints=(2, 2, 2), command=command, directory=f"neb/{k:02d}")
    for k in range(1, 6)
]
band = neb(initial, final, calculators, images=5, max_force=0.05)
```

A band of a machine-learned potential is a good start for a DFT band. Pass its images as
`images=band.images[1:-1]`, and the VASP band starts close to its final path.

## On many processes

When you start the script with `mpirun` or `srun`, as for [molecular
dynamics](processes.md), the processes share the images. Image k is computed on process k
modulo the number of processes. Every process has the whole band at each step and returns
the whole result, which is the same as on one process, to the last bit. The main process
writes the log. If the `callback` of one process asks to stop, all stop. With one calculator
for each image, each process uses the calculators of its own images:

<!-- skip-test -->
```bash
MDAPY_NUM_THREADS=1 mpirun -np 5 python band.py  # one image on each process
```

## Errors

`neb` raises `InvalidParameter` when

- the states differ in their atoms, their elements or their box. With `cell` the boxes may
  differ, but not their periodic directions, and the final box must follow from the initial
  one by a strain that `cell` allows;
- the starting images do not fit the states, or the number of images is below 1;
- `interpolation` or `cell` is unknown;
- `spring`, `max_force`, `max_step`, `timestep`, `log_every` or, with `cell`, `max_stress`
  is not positive, or `max_steps` is negative;
- the calculators do not compute energies and forces, and with `cell` virials, or there is
  not exactly one for each image;
- the log cannot be written;
- the processes of one band hold different states or parameters, or they share the images
  while a LAMMPS calculator runs on several processes too.

It raises [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)
when the states have neither masses nor elements, and
[`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed) when an
energy or a force is not finite.

!!! quote "Please cite"
    [Henkelman et al. (2000)](../reference/references.md#henkelman2000a), [Henkelman and
    Jónsson (2000)](../reference/references.md#henkelman2000b), with `interpolation="idpp"`
    [Smidstrup et al. (2014)](../reference/references.md#smidstrup2014), with `cell`
    [Sheppard et al. (2012)](../reference/references.md#sheppard2012), and for the shifts of
    whole images [Melander et al. (2015)](../reference/references.md#melander2015).
