# Logs, labels and restarts

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

The [DFT](dft.md) leaves three kinds of record. A log shows every step of a calculation
while it runs. Every result contains the parameters it was computed with, and so does each
label of a training set in its file. And you can save a ground state, so that a later
calculation starts from it.

## The log and the parameters of each computation

Set `log` to the name of a file, or to a stream such as `sys.stdout`:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read, write

dft = DFT(300.0, kpoints=(2, 2, 2), sigma=0.2, log="dft.log")
system = read("al4.xyz")
write("labels.xyz", dft.compute(system, ("energy", "forces", "virial")).attach(system))
```

For four atoms of aluminium the log looks like this:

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

The first calculation of a calculator starts the file anew, and later ones add to it. The
heading names the version of MDAPY, the GPU and the machine. Each calculation then writes:

- one line with the atoms, the mesh and the number of irreducible k-points, the number of
  symmetry operations, the bands and the FFT grid;
- its parameters as one line of JSON, if they differ from the last ones written;
- one row for every step of the self-consistent field. Two kinds of steps are marked where
  they begin and end: the steps in single precision with `precision="mixed"`, and with
  spin the steps that keep the magnetization at `magmoms`;
- with [`rescue`](scf.md#rescuing-a-field), if a field does not converge, a line that says
  which attempt follows, how many there are and what it changes;
- a last line with the number of steps, the seconds, the energy, the largest force, the
  pressure if the virial was computed, and how far apart the energies of the last input
  and output densities are. If the calculation stopped early, the line says where and why.

All lines except the rows start with `#`, so `numpy.loadtxt("dft.log")` reads the rows of
all calculations as one table. The first column tells the calculations apart.

| Column | Unit | Meaning |
|---|---|---|
| `calculation` | | the number of the calculation, counted from the first of the calculator, as in `last["calculation"]` |
| `step` | | the step of the self-consistent field, from 1 |
| `free_energy` | eV | the free energy of the step, computed from its input density (Harris–Foulkes). The value of the last step is the energy of the label |
| `change` | eV | the change of the free energy since the previous step; `nan` in the first step |
| `residual` | eV | the Hartree energy of the change of the density, which must fall below `tolerance` |
| `magnetization` | Bohr magneton | the moment of the cell, 0 without spin |
| `absolute` | Bohr magneton | the integral of the absolute magnetization over the cell, which also counts moments that cancel; 0 without spin |
| `fermi` | eV | the Fermi level |
| `davidson` | | the number of iterations of the eigensolver, summed over the k-points and spins |
| `wall` | s | the time since the self-consistent field began |

Writing a log does not slow the calculation down, because it only writes numbers that
MDAPY already has on the processor. Under MPI only the first process writes. If several
threads share a GPU, give each calculator a log file of its own.

## What each label keeps

A label says how it was computed, whether you write a log or not. After each calculation,
`last["parameters"]` contains every parameter as it was really used, with defaults and
`"auto"` replaced by their values: the mixing, `ecutrho`, the mesh, the bands, the
symmetry, the precision and the kernels. The result has the same record in `info["dft"]`.
`attach` puts it into the frame, and `write` into each frame of an extended XYZ file. With
spin, `info` also contains `magnetization` and `absolute_magnetization`, so that you can
compare the magnetic states of the labels from the file alone.

The record also lets a later version of MDAPY, which may have other defaults, repeat the
calculation:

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
| `arguments` | the arguments of `DFT` that repeat the calculation: all [parameters of `DFT`](dft.md#parameters) except `pseudopotentials`, `gpu`, `comm`, `log` and `start`, and except `spin_orbit`, which the record does not contain yet, so pass it yourself. `kpoints` is the mesh itself, even if `kspacing` chose it |
| `pseudopotentials` | for each element, the name of the file and its SHA-256, which tells apart two different files of the same name |
| `internal` | settings of the self-consistent field that are not arguments of `DFT`, under their internal names and in eV and Å. An example is the number of earlier steps that Pulay mixing uses |
| `environment` | the environment variables `MDAPY_DFT_*` that were set |
| `constraint_radii`, `constraint_inner_radii` | with `constrain_moments`, the outer and the inner radius in Å of the spheres of each element. The weight of a sphere falls smoothly to zero between them, and the moments depend on both |
| `gpu`, `processes` | the name of the GPU, and the number of processes in `comm` |
| `commit` | the git commit from which MDAPY (`"mdapy"`) and its GPU part (`"gpu"`) were built. `-dirty` is added if there were uncommitted changes, and it is `"unknown"` for a build outside a git checkout |
| `noncollinear_gga` | with noncollinear spins and PBE, PBEsol or HSE06, the form of the gradient correction ([noncollinear spins](noncollinear.md)). It is `"multicollinear"` with the window of `|m|/n` between `below` and `above` and the `pairs` of directions, or, with spin-orbit coupling and moments that start parallel, `"axis"` with the `axis` |

`info["dft"]` of a result contains a few more keys than `last["parameters"]`:

| Key | Meaning |
|---|---|
| `iterations` | the number of steps of the self-consistent field |
| `accuracy` | the Hartree energy of the change of the density at the last step in eV, at most `tolerance` |
| `moments` | with spin, a dict that says how the moments are defined. `magmoms` is `"sphere"` if they were integrated in spheres of the radius `sphere_radius` (Å). It is `"constraint"` if they were integrated in the spheres of the constraint, as with `constrain_moments` or `hessian` |
| `rescue` | after a [rescue](scf.md#rescuing-a-field), the remedy, its steps and settings, and what became of the moments. `arguments` are then those of the first attempt |
| `energy_less_constraint` | with `constrain_moments`, whether `constraint_energy` was subtracted from `energy`: true with `"penalty"`, false with the exact constraint |

The record repeats the calculation, but not every digit. Another GPU or other kernels add
numbers in another order, so the results agree only within the tolerance.

## The ground state in a file

You may want to repeat a calculation of the same structure with a smaller tolerance or
more steps. `save` writes the ground state of the last calculation to a file, and the
argument `start` reads it back. The first calculation of the new calculator then starts
from this density, and with PAW or DFT+U also from the occupations of the projectors,
instead of from free atoms. It converges in a few steps: 4 atoms of aluminium take 3
instead of 7, and PAW silicon takes 4 instead of 10.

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

The file has NumPy's format `.npz`, and `numpy.load(path)` reads it without pickles. It is
written either completely or not at all, and under MPI by the first process. It contains:

| Array | Shape | Unit | Meaning |
|---|---|---|---|
| `format`, `version` | | | `"MDAPY DFT ground state"` and 1, the version of the file |
| `parameters` | | | the record of the calculation, `last["parameters"]`, as JSON |
| `elements` | (N,) str | | the element of each atom |
| `cell`, `positions` | (3, 3), (N, 3) float64 | Å | the cell vectors as rows, and the positions as you gave them |
| `energy`, `fermi` | float64 | eV | the free energy and the Fermi level |
| `forces` | (N, 3) float64 | eV/Å | the forces |
| `density` | (spins, n1, n2, n3) float64 | electrons/Å³ | the density on its FFT grid, including the augmentation charges; with spin, up first and then down |
| `kpoints`, `weights` | (K, 3), (K,) float64 | | the irreducible k-points in fractions of the reciprocal vectors, and their weights, adding to 1 |
| `eigenvalues` | (spins, K, bands) float64 | eV | the bands |
| `occupations` | (spins, K, bands) float64 | | the occupation of each band, from 0 to 1, or slightly outside this range with Methfessel–Paxton and Marzari–Vanderbilt. A full band holds 2 electrons without spin and 1 with spin |
| `becsum` | (spins, pairs) float64 | | with PAW or DFT+U, the occupations of the projectors |
| `magnetic_moments` | (N,) float64; noncollinear (N, 3) float64 | Bohr magneton | with spin, the same as `last["magnetic_moments"]` |
| `fermi_levels` | (2,) float64 | eV | with `total_magnetization`, the Fermi levels of spin up and down |

`spins` is 1 without spin and 2 with collinear spin. With [noncollinear
magnetism](noncollinear.md) the bands have one part, but the density and `becsum` have
four: the electrons, and the magnetization along x, y and z. The file does not contain the
wave functions, because the density alone brings a calculation back to its ground state in
a few steps.

Be careful if you read a band gap from this file. The eigenvalues come from the last step
of the self-consistent field, which solves the empty bands only loosely, because they do
not enter the density. In a sheet of aluminium, the bands that hold electrons agreed with
fully converged ones within 1e-6 eV, but the empty ones only within 4e-3 eV. The lowest
empty band of silicon agreed within 3e-4 eV. The [electronic
structure](electronic-structure.md) converges every band, but it does not support
constrained moments yet.

A calculation can only start from a file that belongs to the same system and settings.
These must agree:

- the elements, in the same order, and the charge;
- the cell and the positions, to 1e-6 Å, where an atom may be moved by a vector of the cell;
- the pseudopotentials, by their SHA-256;
- the cutoffs, the symmetry and the spin, because the density is stored on its grid.

Otherwise `InvalidParameter` says what differs. The same error is raised if you call
`save` before any calculation, or if the file is not a ground state or comes from a later
version.

## Bands, densities of states and fields in files

You can compute an [electronic structure](electronic-structure.md) on a cluster and draw
it on another machine, which needs no GPU for this. `write_electronic` writes one result
to a file, and `read_electronic` reads it back:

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

These functions work with an `ElectronicBandStructure`, `UnfoldedBandStructure`,
`ElectronicDOS`, `ProjectedDOS` or `VolumetricField`. The file again has the format
`.npz`, and `numpy.load` reads it without pickles. It contains `format`
(`"MDAPY electronic structure"`), `version` (1), `kind` (the name of the class) and an
array for each attribute of the class. `labels` and `channels` are stored as JSON, and the box of a
field as `cell` and `origin`. `InvalidParameter` is raised for any other result, and for a
file that is not one of these, is damaged or comes from a later version. To take a field
to other programs, write a [cube file](fields.md#cube-and-vasp-files).

## In molecular dynamics

If you run molecular dynamics with the DFT, the DFT and the dynamics each write a log of
their own:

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

`md.log` gets one row for every 10 steps of the dynamics, while `dft.log` gets one for
every step of every self-consistent field. If each of the 1000 time steps takes about ten
of them, this makes some 10 000 rows, or about 1.5 MB. The two logs must be different
files, otherwise `InvalidParameter` is raised.
