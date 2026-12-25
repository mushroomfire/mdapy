# Logs, labels and restarts

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

Each computation of the [DFT](dft.md) can write its steps to a log, keeps every parameter it took with its result, and can save its ground state for the next one to start from. Labels of a training set carry all of it into their files.

## The log and the parameters of each computation

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read, write

dft = DFT(300.0, kpoints=(2, 2, 2), sigma=0.2, log="dft.log")
system = read("al4.xyz")
write("labels.xyz", dft.compute(system, ("energy", "forces", "virial")).attach(system))
```

```text
# MDAPY 2.2.0, DFT, 2026-11-25 13:15:35
# engine: MDAPY on NVIDIA RTX A2000 12GB, compute capability 8.6
# machine: 12th Gen Intel(R) Core(TM) i5-12600K, 16 logical CPUs, 16 usable, 31.0 GB of memory
#
# calculation 1: 4 atoms, Al 4; mesh 2 2 2, 6 k-points, 8 operations, 10 bands, grid 24 24 24
# parameters: {"mdapy": "2.2.0", "arguments": {"encut": 300.0, "ecutrho": 1200.0, "kpoints": [2, 2, 2], "kspacing": 0.25, "smearing": "gaussian", "sigma": 0.2, "magmoms": null, "hubbard": {}, "functional": "pbe_pw", "tolerance": 1e-06, "max_iterations": 100, "mixing": 0.7, "magnetic_mixing": 1.0, "kerker": 1.5, "preconditioner": "kerker", "bands": 10, "seed": 0, "restart": false, "symmetry": true, "moment_radius": null, "precision": "double", "kernels": "mdapy"}, "pseudopotentials": {"Al": {"file": "Al_std.upf", "sha256": "b02eaa07c5d98f5eeae1bec4155854a7a94ea3635ca6b42e914f3f7ebd6912fb"}}, "internal": {"offset": [0.0, 0.0, 0.0], "minimum": 0.0, "history": 8, "metric_weight": 20.0, "davidson_iterations": 100, "davidson_basis": 2, "correct_forces": true, "magnetic_kerker": 0.0, "atomic_start": true, "kpoint_threads": 0, "first_tolerance": 0.0, "conditioning": 1000000.0, "output_energies": false, "adaptive_damping": false, "first_held": 0, "hold": 0.27211386245988, "hold_steps": 12}, "environment": {}, "gpu": "NVIDIA RTX A2000 12GB", "processes": 1}
# calculation  step         free_energy     change   residual  magnetization  absolute      fermi  davidson      wall
            1     1       -250.09668526        nan   4.48e-01         0.0000    0.0000     8.0558        39      0.11
            1     2       -250.00546055   9.12e-02   8.03e-02         0.0000    0.0000     8.0607        30      0.16
            1     3       -249.97892058   2.65e-02   8.11e-05         0.0000    0.0000     8.0699        22      0.21
            1     4       -249.97899110  -7.05e-05   4.58e-07         0.0000    0.0000     8.0696        38      0.25
            1     5       -249.97899131  -2.10e-07   2.63e-08         0.0000    0.0000     8.0696        36      0.29
# calculation 1: converged in 5 steps, 0.86 s; energy -249.978991 eV, largest force 0.184590 eV/Å, pressure -4.4583 GPa
```

`log` takes a path, or a stream such as `sys.stdout`. The first computation of a
calculator writes the file anew, and the next ones add to it. The heading names MDAPY,
the GPU and the machine. Each computation then writes:

- a line with its atoms, the mesh and its irreducible k-points, the operations of the
  symmetry, the bands and the FFT grid;
- its parameters as one line of JSON, when they differ from the last ones written;
- a row for every step of the self-consistent field, the steps in single precision of
  `precision="mixed"` marked where they begin and end, and with spin the steps whose
  magnetization stays that of `magmoms`;
- with [`rescue`](scf.md#rescuing-a-field), where a field did not converge, the attempt that
  follows, of how many, and what it changes;
- its end: the steps, the seconds, the energy, the largest force and, with the virial,
  the pressure, and how far apart the energies of the last input and output densities are;
  or, if it stopped, where and why.

Lines that are not rows start with `#`, so that `numpy.loadtxt("dft.log")` reads the rows
of every computation as one table; its first column tells them apart.

| Column | Unit | Meaning |
|---|---|---|
| `calculation` | | the number of the computation among those of the calculator, `last["calculation"]` |
| `step` | | the step of the self-consistent field, from 1 |
| `free_energy` | eV | the free energy of the step, of its input density (Harris–Foulkes); that of the last step is the label |
| `change` | eV | from the step before, `nan` for the first |
| `residual` | eV | the Hartree energy of the change of the density, which `tolerance` bounds |
| `magnetization` | Bohr magneton | the moment of the cell, 0 without spin |
| `absolute` | Bohr magneton | the integral of the absolute magnetization over the cell, which also counts moments that cancel; 0 without spin |
| `fermi` | eV | the Fermi level |
| `davidson` | | the iterations of the eigensolver, summed over the k-points and spins |
| `wall` | s | the seconds since the self-consistent field began |

The log costs the run nothing it does not already have. The numbers of a step are those
the self-consistent field keeps of each step, already on the processor, so
nothing more comes from the GPU. Without a log, no step is reported. Under MPI the first
process writes; threads that share a GPU give each calculator its own file.

## What each label keeps

Each computation keeps every parameter it took in `last["parameters"]`, its defaults and
`"auto"` resolved: the mixing, `ecutrho`, the mesh, the bands, the symmetry, the precision
and the kernels, as they ran. Its result keeps them in `info["dft"]`, which `attach` puts
into the frame and `write` into each frame of an extended XYZ file. A label so says how it
was computed, with or without a log. With spin the result also keeps `magnetization` and
`absolute_magnetization` in its `info`, so that the magnetic states of the labels of a set
can be compared from the file. A later version of MDAPY, whose defaults may change,
computes a label again from its record:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read

frame = read("labels.xyz")
record = frame.info["dft"]
again = DFT(pseudopotentials="pseudo-dojo", **record["arguments"])
print(again.compute(frame).energy, frame.info["energy"])
```

| Key | Meaning |
|---|---|
| `mdapy` | the version of MDAPY |
| `arguments` | the arguments of `DFT` that give the same computation: those of the [parameters of `DFT`](dft.md#parameters) but `pseudopotentials`, `gpu`, `comm`, `log` and `start`; `kpoints` is the mesh itself, also where `kspacing` chose it, beside `smearing` and `sigma` |
| `pseudopotentials` | of each element, the name of its file and its SHA-256: another file of the same name is another pseudopotential |
| `internal` | the settings of the self-consistent field that `DFT` does not take, such as the steps of the history of Pulay's mixing, by their names inside, in eV and Å as the rest |
| `environment` | the variables `MDAPY_DFT_*` that were set |
| `constraint_radii`, `constraint_inner_radii` | with `constrain_moments`, the outer and the inner radius in Å of the spheres of each element, between which their edge falls smoothly to zero; the moments depend on them |
| `gpu`, `processes` | the GPU, and the processes of `comm` |
| `commit` | the commit of the sources of MDAPY (`"mdapy"`) and of its GPU part (`"gpu"`), with `-dirty` when they had changes not committed, `"unknown"` when built outside a git checkout |
| `noncollinear_gga` | with noncollinear spins and PBE, PBEsol or HSE06, the form of the gradient correction ([noncollinear spins](noncollinear.md)): `"multicollinear"` with the window of `|m|/n` between `below` and `above` and the `pairs` of directions, or with spin-orbit coupling and moments that start parallel `"axis"` with the `axis` |

The result of a computation adds to `last["parameters"]`, in its `info["dft"]`:

| Key | Meaning |
|---|---|
| `iterations` | the steps of the self-consistent field |
| `accuracy` | the Hartree energy of the change of the density at the last step in eV, at most `tolerance` |
| `moments` | with spin, a dict of what the moments are: `magmoms` is `"sphere"` when they are those within the spheres of `sphere_radius` (Å), and `"constraint"` when they are those of the spheres of the constraint, with `constrain_moments` or `hessian`; `sphere_radius` is the radius |
| `rescue` | after a [rescue](scf.md#rescuing-a-field), its remedy, steps and settings, and what became of the moments; `arguments` are then those of the first attempt |
| `energy_less_constraint` | with `constrain_moments`, whether `energy` is that of the result less `constraint_energy`: true with `"penalty"`, false with the exact constraint |

The record gives the same computation, not the same digits: another GPU, or other
kernels, add in another order, and the results agree to the tolerance.

## The ground state in a file

`save` writes the ground state of the last computation, and `start` takes it up again:
the first computation then starts from its density, and from the occupations of the
projectors of PAW or DFT+U, in place of those of the free atoms, as to compute the same
structure with another tolerance or more steps of the self-consistent field. Its first
step solves the bands tightly in that potential, and it converges in a few steps: 4 atoms
of aluminium in 3 instead of 7, PAW silicon in 4 instead of 10.

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read

system = read("al32.xyz")
dft = DFT(500.0, kspacing=0.2)
dft.compute(system)
dft.save("al32.npz")

tighter = DFT(500.0, kspacing=0.2, tolerance=1e-9, start="al32.npz")
result = tighter.compute(system)  # in a few steps
```

The file is NumPy's `.npz`, which `numpy.load(path)` reads without pickles. The file
is written whole or not at all, by the first process under MPI. It holds:

| Array | Shape | Unit | Meaning |
|---|---|---|---|
| `format`, `version` | | | `"MDAPY DFT ground state"` and 1, the version of the file |
| `parameters` | | | the record of the computation, as `last["parameters"]`, as JSON |
| `elements` | (N,) str | | the atoms |
| `cell`, `positions` | (3, 3), (N, 3) float64 | Å | the rows of the cell, and the atoms as given |
| `energy`, `fermi` | float64 | eV | the free energy and the Fermi level |
| `forces` | (N, 3) float64 | eV/Å | the forces |
| `density` | (spins, n1, n2, n3) float64 | electrons/Å³ | on the FFT grid of the density, with the augmentation charges; with spin, up then down |
| `kpoints`, `weights` | (K, 3), (K,) float64 | | the irreducible k-points in fractions of the reciprocal vectors, and their weights, adding to 1 |
| `eigenvalues` | (spins, K, bands) float64 | eV | the bands |
| `occupations` | (spins, K, bands) float64 | | of each band, from 0 to 1 (Methfessel–Paxton and Marzari–Vanderbilt a little beyond); a band holds 2 electrons without spin, 1 with |
| `becsum` | (spins, pairs) float64 | | with PAW or DFT+U, the occupations of the projectors |
| `magnetic_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | with spin, as `last["magnetic_moments"]` |
| `fermi_levels` | (2,) float64 | eV | with `total_magnetization`, the Fermi levels of spin up and down |

The eigenvalues are those of the last step of the field, which solves the bands that hold
electrons tightly and the empty ones loosely, as they do not enter the density: in a sheet of
aluminium the first agreed with bands solved to the end within 1e-6 eV, the empty ones within
4e-3 eV; the lowest empty one of silicon within 3e-4 eV. A gap read from the file has the
error of its empty band. The [electronic structure](electronic-structure.md) solves every
band to the end, but does not take constrained moments yet.

`spins` is 1 without spin and 2 with; of spinors ([noncollinear magnetism](noncollinear.md))
the density and `becsum` have four parts, that of the electrons and those of the magnetization
along x, y and z, and the bands one. The wave functions are not kept: the density
takes a computation back to its ground state in a few steps.

A computation started from a file must be of its elements, in the same order, its cell
and atoms to 1e-6 Å (an atom moved by a vector of the cell is the same), its
pseudopotentials by their SHA-256, and its charge; and, as the density is on its
grid, of its cutoffs, symmetry and spin. `InvalidParameter` says which differs. `save` before a computation
raises `InvalidParameter`, as does a file that is not a ground state or one of a later
version.

## Bands, densities of states and fields in files

`write_electronic` writes one result of the [electronic structure](electronic-structure.md) to
a file and `read_electronic` gives it back, to compute it on a cluster and to draw it on
another machine, which needs no GPU:

<!-- skip-test -->
```python
from mdapy.properties.electronic import (
    electronic_structure,
    read_electronic,
    write_electronic,
)

structure = electronic_structure(system, dft)
write_electronic("bands.npz", structure.band_structure("fcc"))
write_electronic("dos.npz", structure.projected_dos())
write_electronic("potential.npz", structure.electrostatic_potential())

potential = read_electronic("potential.npz")  # a VolumetricField
z, mean = potential.planar_average("z")
```

They take an `ElectronicBandStructure`, `UnfoldedBandStructure`, `ElectronicDOS`,
`ProjectedDOS` or `VolumetricField`. The file is NumPy's `.npz`, which `numpy.load` reads
without pickles: `format`, `"MDAPY electronic structure"`; `version`, 1; `kind`, the name of the
class; and an array for each attribute of the class, `labels` and `channels` as JSON, and
the box of a field as `cell` and `origin`. `InvalidParameter` is raised for
another result, and for a file that is not one of these, is damaged or is of a later version.
[Cube files](fields.md#cube-and-vasp-files) take a field to other programs.

## In molecular dynamics

The DFT's log and that of the dynamics go to two files:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read
from mdapy.simulation import MolecularDynamics

dft = DFT(500.0, kspacing=0.3, restart="second_order", log="dft.log")
with MolecularDynamics(read("al32.xyz"), dft, timestep=0.002, log="md.log") as md:
    md.velocities(300, seed=1)
    md.run(1000, ensemble="nvt", temperature=300, thermo=10)
```

`md.log` holds a row every 10 steps of the dynamics; `dft.log` holds every step of the
self-consistent field of each of them. The same file for both raises
`InvalidParameter`. A thousand steps of about ten steps of the self-consistent field each
make some 10 000 rows, about 1.5 MB.
