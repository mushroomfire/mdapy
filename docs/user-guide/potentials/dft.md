# Plane-wave DFT

!!! warning "Under development"
    MDAPY's density functional theory is new. It takes norm-conserving,
    ultrasoft and PAW pseudopotentials, runs on one NVIDIA GPU (or AMD GPU, built
    from source) per configuration, and its speed is still being worked on. Its results are those of Quantum ESPRESSO on the same
    input, as [below](#how-the-results-compare-with-quantum-espresso).

<!-- skip-test -->
```python
from pathlib import Path

from mdapy.calculators import DFT
from mdapy.io import read, write

dft = DFT(
    600.0,  # eV, the cutoff of the plane waves
    pseudopotentials="pseudo-dojo/nc-sr-04_pbe_standard",  # Al.upf, Ni.upf, ...
    kspacing=0.2,  # 1/Å
    smearing="marzari-vanderbilt",
    sigma=0.1,  # eV
    magmoms={"Ni": 0.6},
)
frames = []
for path in sorted(Path("structures").glob("*.xyz")):
    system = read(path)
    frames.append(dft.compute(system, ("energy", "forces", "virial")).attach(system))
write("train.xyz", frames)  # the energy, virial, forces and parameters of each frame
```

The bands of a crystal at any wave vectors and its density of states follow from its
self-consistent field, as the [electronic structure](../properties/electronic-structure.md).

`DFT(encut, *, ecutrho=None, pseudopotentials=None, kpoints=None, kspacing=0.25,
smearing="gaussian", sigma=0.1, magmoms=None, hubbard=None, functional=None, tolerance=1e-6,
max_iterations=100, mixing=None, magnetic_mixing=1.0, kerker=1.5, preconditioner="kerker",
bands=None, seed=0, gpu=None, restart=False, symmetry=None, precision="double",
kernels="mdapy", comm=None, log=None, start=None)` computes the
energies, forces and virials of periodic cells by Kohn–Sham density functional
theory in plane waves, on an NVIDIA GPU, as a [calculator](calculators.md) of
MDAPY. It suits the labels of training sets: configurations of up to a few
hundred atoms, one at a time. It runs in the [GPU part](../simulation/gpu.md#installing-the-gpu-part)
of MDAPY, the package `mdapy-cuda12` for GPUs from the V100 on, on MDAPY's own kernels:

```bash
pip install "mdapy[cuda12]"
```

To compare them with NVIDIA's cuBLAS, cuFFT and cuSOLVER (`kernels="vendor"`), the extra
`cuda12-vendor` installs those from NVIDIA's packages with the GPU part,
`pip install "mdapy[cuda12-vendor]"` (see
[NVIDIA's libraries for the DFT](../../getting-started/installation.md#nvidias-libraries-for-the-dft)).

For an AMD GPU the same sources are compiled with HIP of [ROCm](https://rocm.docs.amd.com)
6 into the package `mdapy-rocm6`, in a clone of MDAPY:

```bash
pip install ./rocm6 -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

`gfx90a` names the MI200 series. The build needs HIP, hipBLAS, hipFFT and hipSOLVER of
ROCm, the run the HIP runtime, as `module load rocm` gives it on a cluster, and
`kernels="vendor"` the libraries of ROCm too, which it loads from the folders of
`LD_LIBRARY_PATH`, `$ROCM_PATH/lib` or `/opt/rocm/lib`.
Without the GPU part, or the libraries of the vendor for `kernels="vendor"`, `DFT` raises
an error that says what to install.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `encut` | float64 | | eV | the kinetic energy cutoff of the plane waves, as VASP's ENCUT |
| `ecutrho` | float64 | 4 `encut`, 8 with ultrasoft or PAW pseudopotentials | eV | the cutoff of the density, as QE's ecutrho |
| `pseudopotentials` | mapping or path | `$MDAPY_PSEUDO_DIR` | | UPF files by element, or a folder with `{element}.upf` or one `{element}_*.upf` of each element |
| `kpoints` | (3,) int32 | `None` | | a Gamma-centered mesh of k-points |
| `kspacing` | float64 | 0.25 | 1/Å | without `kpoints`, the largest spacing of the mesh, 2π included, as VASP's KSPACING |
| `smearing` | str | `"gaussian"` | | `"gaussian"`, `"fermi-dirac"`, `"methfessel-paxton"` (first order), `"marzari-vanderbilt"`, or `"fixed"` for insulators |
| `sigma` | float64 | 0.1 | eV | the width of the smearing |
| `magmoms` | mapping or (N,) float64 or (N, 3) float64 | `None` | Bohr magneton | the first magnetic moments, by element or one per atom; with numbers the spins are collinear, with vectors noncollinear ([below](#noncollinear-magnetism)); the magnetization stays theirs for the first steps, while the density settles ([below](#the-first-moments-and-the-magnetic-state)) |
| `hubbard` | mapping of str to (str, float64) | `None` | eV | DFT+U: for an element the label of one of its pseudo-orbitals, such as `"3d"`, and U |
| `spin_orbit` | bool | `False` | | spin-orbit coupling on spinors, with fully relativistic pseudopotentials ([below](#spin-orbit-coupling)) |
| `functional` | str | that of the pseudopotentials, as Quantum ESPRESSO takes it | | `"pbe"`, `"pbe_pw"`, `"pbesol"`, `"pbesol_pw"`, `"lda_pw"`, `"lda_pw_mod"`, `"r2scan"` ([below](#the-r2scan-meta-gga)) or `"hse"` ([below](#the-hse06-hybrid)) |
| `tolerance` | float64 | 1e-6 | eV | the self-consistent field stops when the energy changes by less and the Hartree energy of the change of the density is below it |
| `max_iterations` | int32 | 100 | | the steps of the self-consistent field before it fails |
| `mixing` | float64 | None | | the share of the residual of the density taken at each step; None for 0.7 without spin, as Quantum ESPRESSO, and 0.4 with it |
| `magnetic_mixing` | float64 | 1.0 | | with spin, the share of the residual of the magnetization taken at each step, as VASP's AMIX_MAG |
| `kerker` | float64 | 1.5 | 1/Å | the wave vector of Kerker's preconditioner of the mixing, 0 for none |
| `preconditioner` | str | `"kerker"` | `"kerker"`, `"ldos"` | of the mixing of the total density: `"ldos"` from the local density of states at the Fermi level of each step ([Herbst and Levitt 2021](../../reference/references.md#herbst2021)), which screens the metal and not the vacuum or the insulator of a cell: slabs, surfaces, and magnetic alloys whose moments Kerker's lets wander or fall |
| `bands` | int32 | `None` | | bands per k-point and spin; by default four or 10 % more than the occupied ones for fixed occupations, else the larger of 1.2 N/2 and N/2 + 4 for N electrons |
| `symmetry` | bool | `None` | | the symmetry of the crystal, found by [spglib](https://spglib.readthedocs.io): the irreducible k-points alone, the density, the occupations of the projectors, the forces and the stress made symmetric; with vectors of the moments or spin-orbit coupling that of the magnetic group; by default when spglib is installed |
| `seed` | int32 | 0 | | seed of the random first bands |
| `gpu` | int32 | `None` | | the GPU of this process, by its index among those it sees; by default the first |
| `restart` | bool or str | `False` | `True`, `"atomic"`, `"second_order"` | start each computation from the bands and the density of the last, as the steps of a relaxation or of molecular dynamics may; `"second_order"` extrapolates the density from the last three computations ([Arias et al. 1992](../../reference/references.md#arias1992)), fewer iterations along molecular dynamics; labels of a training set should start cold |
| `hirshfeld` | bool | `False` | | also Hirshfeld's charge of each atom, and with spin its moment (of magnetized spinors a vector), as the columns `hirshfeld_charge` and `hirshfeld_moment` of a result ([below](#charges-and-moments-of-the-atoms)) |
| `bader` | bool | `False` | | also Bader's charge, volume and with spin moment of each atom (of magnetized spinors a vector), as the columns `bader_charge` and `bader_moment` of a result ([below](#charges-and-moments-of-the-atoms)) |
| `dipole_correction` | int32 or str | `None` | `0`, `1`, `2`, `"x"`, `"y"`, `"z"` | for a slab, or a molecule, with vacuum along that cell vector: a sawtooth potential cancels the field of the dipoles of its periodic images ([below](#slabs-and-the-dipole-correction)) |
| `moment_radius` | float64 | `None` | Å | with spin, the radius of the spheres within which the magnetic moment of each atom is integrated; by default half the shortest distance between two atoms of the cell, their periodic images included, the same for all atoms, so that the spheres do not overlap; with `constrain_moments`, the outer radius of the spheres of the constraint |
| `constrain_moments` | bool or str | `False` | `True`, `"exact"`, `"penalty"` | with `magmoms`, hold the moment of each atom, that of a sphere around it, at its value in `magmoms`: `True` or `"exact"` to 1e-4 Bohr magneton, `"penalty"` by the energy `constraint_strength` (M − m)² alone, which leaves M short of m, as Quantum ESPRESSO's `constrained_magnetization = "atomic"`; of noncollinear spins and spin-orbit coupling the vectors ([below](#moments-held-by-a-constraint)) |
| `constraint_strength` | float64 | 1.0 | eV per Bohr magneton² | λ, the strength of the constraint |
| `relax_moments` | bool | `False` | | with `magmoms` of collinear spin, relax the moments of a field that does not converge (experimental, [below](#relaxing-the-moments-of-a-field-that-does-not-converge)) |
| `basis_correction` | bool or float64 | `False` | eV per atom | add the Pulay stress to the virial: `True` estimates dE/dln(`encut`) at each computation from two more fields at lower cutoffs, a number gives it ([below](#the-pulay-stress)) |
| `precision` | str | `"double"` | `"double"`, `"mixed"`, `"auto"` | `"mixed"`: the first steps of the self-consistent field in single precision, the last in double, for GPUs of little double precision (most cards for games and workstations); the label is that of double precision, `last["single_steps"]` the steps in single precision. `"auto"`: mixed on those GPUs, double on V100, A100, H100 and GH200. Mixed precision holds about a tenth more of the GPU's memory at its peak: a cell that only just fits in double runs with `"double"` |
| `kernels` | str | `"mdapy"` | `"mdapy"`, `"vendor"` | Whose kernels run on the GPU. `"mdapy"`: those of MDAPY, the fast Fourier transforms, the dense linear algebra (the products of matrices and the triangular solves), the Hermitian eigensolver and the Cholesky factorization, which is all the DFT takes from the libraries of the vendor, which it does not load; only sizes of a grid given that are not products of 2, 3, 5 and 7 go to the FFT of the vendor. `"vendor"`: the GPU libraries of the vendor throughout (cuFFT, cuBLAS and cuSOLVER on NVIDIA GPUs, of the extra `cuda12-vendor`; hipFFT, hipBLAS and hipSOLVER on AMD GPUs). The results agree to rounding; `last["provenance"]` keeps which one ran |
| `comm` | mpi4py communicator | `None` | | processes that compute each configuration together, one GPU each, sharing its k-points and spins, and where they are more than those, the plane waves of the bands of each ([below](#many-gpus)); every process calls `compute` with the same system and gets the whole result; without `gpu` each takes the GPU of its rank on its machine |
| `log` | path or stream | `None` | | where every step of the self-consistent field of each computation is written, with the parameters it took ([below](#the-log-and-the-parameters-of-each-computation)) |
| `start` | path | `None` | | a ground state that `save` wrote, which the first computation starts from ([below](#the-ground-state-in-a-file)) |

| Attribute or method | Meaning |
|---|---|
| `cutoff` | 0: the calculator needs no neighbor list |
| `compute(system, properties, *, neighbors=None)` | the free energy in eV, the forces in eV/Å and, when asked, the virial in eV; `neighbors` is not used |
| `last` | of the last computation: `iterations`, `restarted`, `fermi` (eV), `top_occupation` (the largest occupation of the highest band, a fraction of a full band: above about 1e-3 the bands are too few, more with `bands`), `magnetization` and `absolute_magnetization` (Bohr magnetons, with spin; noncollinear, `magnetization` a (3,) float64 vector), `magnetic_moments` ((N,) float64 Bohr magnetons, with spin: the magnetization density, spin up minus spin down, integrated within a sphere of `moment_radius` around each atom, in the order of the atoms; noncollinear, (N, 3) float64 vectors) and `moment_radius` (Å, the radius used), `held_steps` (with spin, the first steps whose magnetization stayed that of `magmoms`) and `moments_lost` (with spin, whether the moments it started with are gone, [below](#the-first-moments-and-the-magnetic-state)), with `constrain_moments` `magnetic_moments` those of the spheres of the constraint, `constraint_radii` ((N,) float64 Å, their outer radii), `constraint_energy` (eV), `constraint_fields` ((N,) float64 eV per Bohr magneton) and `constraint_steps` ([below](#moments-held-by-a-constraint)), with `relax_moments` and a relaxation `moment_relaxation` (a dict of the largest field of each held field, eV per Bohr magneton, their strengths, eV per Bohr magneton², their steps and those of the free field), with `hirshfeld` `hirshfeld_charges` ((N,) float64 elementary charges) and with spin `hirshfeld_moments` ((N,) float64 Bohr magnetons), with `bader` `bader_charges`, `bader_volumes` (Å³) and with spin `bader_moments`, with `dipole_correction` `dipole` (e·Å, the dipole of the cell across the vacuum, the ions positive), `net_force` (eV/Å), `kpoints`, `grid`, `gpu_memory` (the [memory of the GPU](#memory-of-the-gpu) in MiB), `provenance`, `calculation` (its number among the computations of the calculator) and `parameters` (every parameter it took, [below](#the-log-and-the-parameters-of-each-computation)) |
| `log`, `start` | the log and the ground state given |
| `save(path)` | writes the ground state of the last computation ([below](#the-ground-state-in-a-file)) |

The system must be periodic along a, b and c and have an `element` column. The
energy is the free energy of the smearing, VASP's TOTEN. `provenance` holds
what makes the labels of a set comparable: the SHA-256 of each pseudopotential,
the cutoff, the mesh, the smearing and its width, the functional, the spins, the
grid and the bands. Labels of a set should share them. It also holds the
`kernels`, which changes the results by rounding alone. With MDAPY's kernels
the same computation on the same GPU gives the same numbers to the last bit at
each run; the libraries of the vendor do not promise it when the k-points are
solved side by side.

The magnetic moments are those of the smooth density on the grid, with the
augmentation charges of ultrasoft and PAW pseudopotentials but not the one-center
corrections of PAW, within spheres that do not overlap: they depend on the radius, and
their sum is less than `magnetization`, which counts the whole cell. Compare them across
labels of a set only with the same `moment_radius`.

### Charges and moments of the atoms

With `hirshfeld=True` each computation also shares the density among the atoms as
Hirshfeld did: each point of the grid goes to the atoms in proportion to the densities
their free atoms, those of the pseudopotentials, have there. The charge of an atom is its
valence less the electrons of its share, and with spin its moment is its share of the
magnetization. They are in `last` and become the columns `hirshfeld_charge` (elementary
charges) and `hirshfeld_moment` (Bohr magnetons) of a result, and so of each frame that
`attach` and `write` give:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import write

dft = DFT(600.0, magmoms={"Fe": 2.5, "Ni": 0.6}, hirshfeld=True)
frame = dft.compute(system, ("energy", "forces", "virial")).attach(system)
frame["hirshfeld_charge"], frame["hirshfeld_moment"]
write("labels.xyz", frame)  # with the two columns
```

The shares cover the whole cell, so the charges add up to zero in a neutral cell and the
moments to `magnetization`, whatever the cell; the augmentation charges of ultrasoft and
PAW pseudopotentials count, the one-center corrections of PAW do not. Unlike the moments in
spheres, they need no radius, and they change smoothly as the atoms move, as the labels of
a model of charges and moments need. They depend on the pseudopotentials, whose free atoms
set the shares: compare them across labels computed with the same files.

With `bader=True` each computation also shares the density by Bader's surfaces of zero
flux, as [`ElectronicStructure.bader`](../properties/electronic-structure.md#results) does:
`last` holds `bader_charges`, `bader_volumes` (Å³) and with spin `bader_moments`, and a
result the columns `bader_charge` and `bader_moment`. Bader's charges are larger than
Hirshfeld's, which share every point among all atoms near it, and they jump when a
surface of zero flux passes a saddle of the density as the atoms move.

### Slabs and the dipole correction

A slab whose two surfaces differ, such as one with molecules adsorbed on one side, carries
a dipole across the vacuum. Its periodic images then put a false field in the vacuum and
across the slab. With `dipole_correction` along the cell vector across the vacuum, a
sawtooth potential cancels that field
([Neugebauer and Scheffler 1992](../../reference/references.md#neugebauer1992),
[Bengtsson 1999](../../reference/references.md#bengtsson1999)), as Quantum ESPRESSO's
`dipfield` does:

<!-- skip-test -->
```python
dft = DFT(500.0, kpoints=(8, 8, 1), dipole_correction="z")
result = dft.compute(slab, ("energy", "forces", "virial"))
dft.last["dipole"]  # e·Å, across the vacuum
```

The sawtooth rises with a slope that cancels the field everywhere but in a narrow region in
the middle of the widest gap between the atoms along that vector, where it falls back:
a tenth of the cell, or a third of the gap when that is less. The gap must be at least
5 Å, so that the density of the surfaces does not reach the jump. Each density of the
self-consistent field has its own dipole and its own sawtooth, as the Hartree potential
does. The energy holds that of the correcting field, 2πp²/Ω for a dipole p in a cell of
volume Ω; the forces hold its push on the ions; the virial holds the change of that
energy with the strain, where Quantum ESPRESSO gives no stress with the correction. The potential is then flat on
both sides of the slab, and the work functions of its two surfaces
([`work_function`](../properties/electronic-structure.md#results)) differ by the step of
the dipole layer. A slab alike on both sides has no dipole, and the correction changes
nothing.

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
- its end: the steps, the seconds, the energy, the largest force and, with the virial,
  the pressure; or, if it stopped, where and why.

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

### What each label keeps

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
| `arguments` | the arguments of `DFT` that give the same computation: those of the table above but `pseudopotentials`, `gpu`, `comm`, `log` and `start` |
| `pseudopotentials` | of each element, the name of its file and its SHA-256: another file of the same name is another pseudopotential |
| `internal` | the settings of the self-consistent field that `DFT` does not take, such as the 8 steps of the history of Pulay's mixing, by their names inside, in eV and Å as the rest |
| `environment` | the variables `MDAPY_DFT_*` that were set |
| `gpu`, `processes` | the GPU, and the processes of `comm` |

The record gives the same computation, not the same digits: another GPU, or other
kernels, add in another order, and the results agree to the tolerance.

### The ground state in a file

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
| `magnetic_moments` | (N,) float64 | Bohr magneton | with spin, as `last["magnetic_moments"]` |

`spins` is 1 without spin and 2 with. The wave functions are not kept: the density
takes a computation back to its ground state in a few steps.

A computation started from a file must be of its elements, in the same order, its cell
and atoms to 1e-6 Å (an atom moved by a vector of the cell is the same), and its
pseudopotentials by their SHA-256; and, as the density is on its grid, of its cutoffs,
symmetry and spin. `InvalidParameter` says which differs. `save` before a computation
raises `InvalidParameter`, as does a file that is not a ground state or one of a later
version.

### In molecular dynamics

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

## Many GPUs

A configuration runs on one GPU. Many configurations, as the labels of a
training set, share the GPUs of a machine as processes of their own, one GPU
each, started by `mpirun`:

<!-- skip-test -->
```python
from mpi4py import MPI

from mdapy.calculators import DFT
from mdapy.io import read, write

rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
dft = DFT(600.0, kspacing=0.2, gpu=rank % 4)  # 4 GPUs on each machine
mine = [read(f"structures/{i}.xyz") for i in range(rank, 1000, size)]
labelled = [dft.compute(s, ("energy", "forces", "virial")).attach(s) for s in mine]
write(f"train-{rank}.xyz", labelled)
```

A small cell leaves most of a GPU idle. Its k-points are solved side by side on threads
of the processor by themselves, and several configurations share one GPU from threads of
one process, each with a calculator of its own:

<!-- skip-test -->
```python
from concurrent.futures import ThreadPoolExecutor

from mdapy.calculators import DFT
from mdapy.io import read_trajectory, write

structures = list(read_trajectory("structures.xyz"))


def label(part):
    dft = DFT(600.0, kspacing=0.2)
    return [dft.compute(s, ("energy", "forces", "virial")).attach(s) for s in part]


with ThreadPoolExecutor(4) as pool:
    parts = list(pool.map(label, [structures[i::4] for i in range(4)]))
write("train.xyz", [s for part in parts for s in part])
```

Four to eight threads fill a GPU with cells of a few dozen atoms; a cell of hundreds of
atoms fills it alone. Configurations side by side hold the sum of their
[memory](#memory-of-the-gpu).

One configuration of many k-points or of two spins can also run on several GPUs:
with `comm`, the processes share its pairs of spin and k-point, each GPU holding
the bands of its own, and every process gets the whole result. This pays when a
configuration has at least as many such pairs as GPUs.

<!-- skip-test -->
```python
from mpi4py import MPI

from mdapy.calculators import DFT
from mdapy.io import read

dft = DFT(600.0, kpoints=(4, 4, 4), magmoms={"Fe": 2.5}, comm=MPI.COMM_WORLD)
result = dft.compute(read("fe54.xyz"), ("energy", "forces", "virial"))
if MPI.COMM_WORLD.Get_rank() == 0:
    print(result.energy)
```

Where the processes are more than the pairs, as for a large cell at Γ, the processes of
each pool form a band group: they share the plane waves of its bands, each holding its
part of every band and of the projectors of the atoms, and solve them together step by
step. A group spreads the memory of a cell over its GPUs, so that a cell too large for
one GPU runs on several, and it pays for cells of hundreds of atoms; a cell of a few
dozen runs slower on several GPUs than on one. The GPUs of a group on one machine pass
their data to each other directly; a group across machines passes it through the
processors and gains little. The pools come first: of 8 processes and 2 pairs, 2 pools
of 4. The bands of noncollinear spins and of spin-orbit coupling, spinors, form band
groups alike, each process holding its rows of both components. The
[electronic structure](../properties/electronic-structure.md#results) of a `DFT` with
`comm` shares its wave vectors among the processes too: its band structures, densities
of states and dielectric response.

<!-- skip-test -->
```python
# mpirun -np 2 python silicon.py, on a machine of two GPUs
from mpi4py import MPI

from mdapy.build import build_crystal
from mdapy.calculators import DFT

si = build_crystal("diamond", 5.431, elements="Si", repeat=(5, 5, 5))  # 1000 atoms
dft = DFT(300.0, kpoints=(1, 1, 1), comm=MPI.COMM_WORLD)
result = dft.compute(si, ("energy", "forces"))
```

With NVIDIA's collective library NCCL installed, a package of its own as mpi4py is,

```bash
pip install nvidia-nccl-cu12
```

the GPUs of a band group pass their data through it, and the transposes of the bands
around their Fourier transforms overlap with the transforms. It is found when the group
forms; without it, or where processes of a group share a GPU, MDAPY passes the data
itself, with the same results. Silicon of 512 atoms at Γ on four V100 joined through
the processors takes 109.6 s on one GPU, 43.8 s on four without NCCL and 38.2 s with it
(2.9 times one GPU).

## Memory of the GPU

A configuration holds on the GPU the bands of each of its k-points and spins, n plane
waves by the bands in complex numbers of 16 bytes, with n about $\Omega\,(2E)^{3/2}/6\pi^2$
for a cell of Ω bohr³ and `encut` E in hartree (half of that at Γ alone, where the bands
are real); they take most of its memory when it has many k-points. Besides them it
holds the projectors of the atoms, the basis of the eigensolver (twice the bands), the
boxes of the Fourier transforms (256 MiB at most) and the densities and potentials on
the grid. The CUDA context takes 0.3 to 0.6 GiB more, and the libraries of the vendor
(`kernels="vendor"`) about 0.4 GiB for each host thread that solves k-points on an H100
or GH200 (0.05 GiB on a V100): small cells of many k-points run eight. Measured on a
GH200 with the libraries of the vendor in double precision, for cells perturbed as those
of a training set, so that time reversal alone reduces their k-points:

| Cell | Cutoff, kspacing | k-points × spins | Bands | In use (GiB) | On the GPU (GiB) |
|---|---|---|---:|---:|---:|
| Al4, fcc | 600 eV, 0.15 1/Å | 666 × 1 | 10 | 0.4 | 4.4 |
| Al32 | 600 eV, 0.15 1/Å | 112 × 1 | 58 | 2.4 | 3.5 |
| Al108 | 600 eV, Γ | 1 × 1 | 195 | 2.6 | 3.6 |
| Al108 | 600 eV, 0.15 1/Å | 36 × 1 | 195 | 10.3 | 11.4 |
| Fe16, bcc, 3 μB | 900 eV, 0.2 1/Å | 112 × 2 | 154 | 6.4 | 7.8 |
| Fe54, bcc, 3 μB | 900 eV, 0.2 1/Å | 36 × 2 | 519 | 25.0 | 26.8 |

"In use" is the peak of the arrays of the DFT, "on the GPU" that of the device, with the
context and the libraries. Mixed precision holds 5 to 10 % more. Configurations side by
side hold the sum of theirs: eight Al32 at once hold 19.2 GiB and fit a V100 of 32 GB,
sixteen do not. A run keeps what it uses in a memory pool and gives back to the device,
at its end, what the pool holds beyond the use of its steps: a process holds the memory
of its last runs, not the most it ever took. The pool of HIP gives freed memory back
sooner, as soon as it holds more of it than is in use. `last["gpu_memory"]` holds the largest at
the end of the steps, in MiB: `in_use` by the arrays of the DFT and `reserved` by its
pool, of the whole process, the configurations of its threads together, and `device`
in use on the GPU, by the CUDA context, the libraries and other processes too. See
[the measurements](../../performance/dft.md#memory).

## What it computes

- **Plane waves** of kinetic energy up to `encut` at each k-point of the mesh;
  k-points related by time reversal count once. The bands live on the FFT grid
  of four times the cutoff, the density and the potentials on that of
  `ecutrho`, chosen as Quantum ESPRESSO chooses them: along each vector at
  least 2 m + 1 points, m the largest Miller index of the sphere, with 2, 3
  and 5 as the only factors, and with the symmetry a multiple of the
  denominators of its fractional translations (4 in diamond). When the mesh is Γ alone, as for
  large cells, the bands are real: they keep half of the plane waves, the
  other half being their complex conjugates, with real Fourier transforms and
  real products of the bands, for the same results in less time and half the
  memory.
- **Pseudopotentials:** in UPF 2, norm-conserving, ultrasoft or PAW, with
  their projectors, the core charge of the nonlinear core correction and,
  ultrasoft and PAW, their augmentation charges by angular momentum
  (`q_with_l`, as the files of a recent `ld1.x` or of atompaw); and in UPF 1,
  norm-conserving or ultrasoft, such as GBRV's, whose augmentation charges are
  pseudized inside `rinner` as Quantum ESPRESSO pseudizes them. Every file of
  SSSP 1.3 is read, and its folder can be given as `pseudopotentials`. The
  tested ones are PseudoDojo's norm-conserving tables, the ultrasoft and PAW
  files of pslibrary 1.0.0, GBRV's ultrasoft tungsten and atompaw's lanthanum.
- **Ultrasoft pseudopotentials** solve H ψ = ε S ψ with the overlap
  S = 1 + Σ |β⟩ q ⟨β|; the strengths of the projectors of each atom follow the
  potential at every step, and the density adds the augmentation charges.
- **PAW** adds to that the one-center terms of each atom, on its radial mesh:
  the all-electron and pseudo densities of the occupations of its projectors,
  their Hartree and exchange-correlation energies, and the strengths these
  add to the projectors. The occupations are mixed along with the density, as
  Quantum ESPRESSO mixes them. The energy is Quantum ESPRESSO's total energy,
  without the energy of the frozen core.
- **Exchange and correlation:** LDA (Perdew–Wang), PBE and PBEsol, with and
  without spin. `"pbe_pw"` is PBE on Perdew and Wang's correlation with the
  constants of their paper, as Quantum ESPRESSO's PBE, and the default for PBE
  pseudopotentials. `"pbe"` uses those of libxc; the two differ by about 1e-6 of
  the correlation energy, 0.01 to 0.25 meV per atom. `"pbesol_pw"` and `"pbesol"`
  are PBEsol likewise; a PBEsol run may take PBE
  pseudopotentials, as Quantum ESPRESSO's `input_dft` does, but PBEsol ones
  are better. `"r2scan"` is the meta-GGA r2SCAN ([below](#the-r2scan-meta-gga)) and `"hse"`
  the hybrid HSE06 ([below](#the-hse06-hybrid)).
- **DFT+U** of [Dudarev et al. (1998)](../../reference/references.md#dudarev1998):
  E_U = Σ (U/2) Tr[n(1 − n)] over the Hubbard atoms and spins, n the
  occupations of the pseudo-orbital named in `hubbard` on Quantum ESPRESSO's
  atomic projectors, the pseudo-orbitals as they are, not orthogonalized
  ([Cococcioni and de Gironcoli 2005](../../reference/references.md#cococcioni2005)).
  As Quantum ESPRESSO on reading a pseudopotential, a pseudo-orbital whose norm in the
  file (with the overlap of an ultrasoft or PAW one) is off one by more than 1e-6 is
  divided by it: the 3d of the semicore ultrasoft nickel of pslibrary by 1 + 1.3e-5,
  which the occupations take twice.
  The occupations start as Quantum ESPRESSO starts them, the majority spin
  filled first, and are mixed with the density; the forces and the stress
  include them. U belongs to its projectors: values fitted with those of
  other codes, such as the spheres of VASP's PAW or the orthogonalized
  orbitals of Quantum ESPRESSO's linear response, do not carry over. With
  ultrasoft and PAW pseudopotentials the projectors are S φ, the
  pseudo-orbitals times the overlap, as Quantum ESPRESSO's; the forces and the
  stress then include the change of S φ with the projectors of the atoms
  around.
- **The self-consistent field:** the bands by block Davidson, from the
  pseudo-orbitals of the free atoms at the start, the density from the free atoms made
  neutral (a file that holds the density of an ion, such as GBRV's Ni with 16 of its 18
  electrons, gets the missing ones in its most diffuse s pseudo-orbital) and mixed
  by Pulay's method in the metric of Kresse and Furthmüller with Kerker's
  preconditioner. A run that does not converge raises. With `restart`, a run
  starts from the bands of the last, plane wave by plane wave, and from its
  density with the free atoms moved from where they were to where they are
  (`restart=True`, Quantum ESPRESSO's `pot_extrapolation='atomic'`); with
  `restart="second_order"` the density less its free atoms is extrapolated
  from the last three runs, d(t+1) = d(t) + α (d(t) − d(t−1)) + β (d(t−1) −
  d(t−2)), α and β fitted to the displacements of the atoms (one step: the
  atomic; two: α = 1, β = 0). A run of other k-points, bands, spins or a number of atoms starts cold.
- **Symmetry:** the operations of the crystal that keep its atoms, their
  kinds and first moments, found by spglib to 1e-5 bohr. The k-points of the
  mesh reduce to the irreducible ones, k equivalent to R^T k and to −k. The
  output density is the average of its images on the sphere of reciprocal
  space, so the fractional translations need not fit the FFT grid; the
  occupations of the projectors and the one-center strengths of PAW are averaged
  with the rotations of the real harmonics, and the forces and the stress over
  the operations. A configuration without symmetry, as most of a training set,
  runs on the mesh with time reversal alone.
- **Forces** with Quantum ESPRESSO's correction for a density not quite
  self-consistent. Their mean, which only the FFT grid leaves, is taken out
  and kept in `last["net_force"]`.
- **The dipole correction** adds the sawtooth to the potential of each density, its
  energy and its forces on the ions, and the derivative of its energy under a strain at
  fixed fractions of the charges; with ultrasoft and PAW pseudopotentials the strengths
  of the projectors and the stress of the augmentation charges see the sawtooth too, as
  they see the rest of the potential.
- **The virial** is the derivative of the energy under a strain that keeps the
  Miller indices of the plane waves, as Quantum ESPRESSO's and VASP's stresses are.
  Energies at a fixed cutoff, as the labels of different volumes are, take more plane
  waves in a larger cell, and their derivative differs from it by the Pulay stress of
  the incomplete basis ([below](#the-pulay-stress)).

The constructor raises `InvalidParameter` for a cutoff, width, tolerance or
mesh that is not positive, an unknown smearing, or a folder that does not
exist. `compute` raises `InvalidParameter` for a box that is not periodic
along a, b and c, an element without a pseudopotential, or a moment for each
atom of the wrong number; `ValueError` for a Hubbard orbital that is not in
the file; `MissingProperty` without an `element` column; `MemoryError` when
the GPU runs out of memory, its message the memory the bands of every k-point
and spin take at most and what brings it down (a larger `kspacing`, a lower
`encut`, or several GPUs sharing the k-points through `comm`);
and [`CalculationFailed`](../../reference/api/utilities.md#mdapy.errors.CalculationFailed)
when the self-consistent field does not converge, with its last energies, or when with
spin it converges to more absolute magnetization than there are electrons: a state no
density can have, where its steps ran away (seen with the semicore datasets of nickel of
pslibrary in cells of several atoms at the default mixing; 0.2 and 0.3 keep them).

### The Pulay stress

A strained cell keeps the plane waves of its sphere in the derivative that gives the
virial. At a fixed cutoff a cell under a strain ε holds instead the plane waves of a
cutoff strained alike: an expansion lets more in, and the energy falls with them. The
pressure of energies at a fixed cutoff, −dE/dV over volumes computed alike, is
therefore that of the virial less

$$
\frac{2}{3V}\frac{\partial E}{\partial \ln E_\text{cut}},
$$

the Pulay stress of the incomplete basis
([Francis and Payne (1990)](../../reference/references.md#francis1990)), with $V$ the volume
and $E_\text{cut}$ `encut`; it vanishes as the cutoff converges, and the energy falls
with the cutoff, so a virial without it is too low, and cells relaxed with it too
small. With `basis_correction=True` each computation with the virial runs two more
fields, at cutoffs of the plane waves and the density lower by $e^{-0.05}$ and
$e^{-0.1}$ from its density on the same grids, takes the derivative of the three
energies and adds $-\frac{2}{3}\,\partial E/\partial \ln E_\text{cut}$ to the
diagonal of the virial. It depends little on the structure: for a set of labels,
estimate it once and give it as a number, in eV per atom, which costs nothing more:

<!-- skip-test -->
```python
dft = DFT(250.0, basis_correction=True)
dft.compute(cell, ("energy", "forces", "virial"))
derivative = dft.last["basis_derivative"]  # eV per atom
labels = DFT(250.0, basis_correction=derivative)  # the same correction, no more fields
```

`last["basis_correction"]` holds the (3, 3) virial added, in eV. Silicon at 250 eV,
well below the cutoff its PseudoDojo pseudopotential wants, has a Pulay stress of
0.7 GPa: the pressure of its energies at that cutoff over nine volumes, which equal
those of Quantum ESPRESSO to 1e-6 eV, is 2.07 GPa; the virial gives 1.34 GPa without
the correction and 2.15 GPa with it. Forces need no correction: the plane
waves do not move with the atoms.

## When the self-consistent field does not converge

The defaults suit bulk cells, magnetic ones included. Cells of metal and vacuum, surfaces,
vacancies, random packings and concentrated magnetic alloys such as CrCoNi converge
better with the preconditioner of the local density of states, which screens the metal and
not the vacuum; dilute magnetic alloys with PAW, such as FeNi, better with the default:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.errors import CalculationFailed

dft = DFT(600.0, preconditioner="ldos")
try:
    result = dft.compute(slab, ("energy", "forces", "virial"))
except CalculationFailed:  # slower still: a smaller share of the residual, more steps
    dft = DFT(600.0, preconditioner="ldos", mixing=0.2, max_iterations=200)
    result = dft.compute(slab, ("energy", "forces", "virial"))
print(dft.last["iterations"])
```

## The first moments and the magnetic state

A magnet has more than one self-consistent state: moments of other sizes and signs, and
always the state without moments. `magmoms` chooses among them, by the signs and the sizes
of the moments the atoms start with. Give each atom about the moment it is expected to
carry, with its sign:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6})
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"], dft.last["absolute_magnetization"])
print(dft.last["magnetic_moments"], dft.last["held_steps"])
```

For the first steps the magnetization stays that of `magmoms`, and the total density alone
is mixed: until the Hartree energy of the residual of the total density is below 0.27 eV
per atom, 12 steps at most. `last["held_steps"]` counts these steps, and the log marks
where they begin and end. In the potential of superposed free atoms, which the first
step has, the bands do not carry the moments they are given, however tightly they are
solved. In a cell of Co2CrNi started as above, with 3.6 Bohr magnetons on Co and Ni and −1
on Cr, the first step returns 0.6 and −0.5, the second 2.2 and −0.1, and the steps after,
as the density settles, 2.0 and −1.2: near the 2.1 and −2.2 of the ferrimagnet the cell
converges to. A magnetization mixed from the first steps has lost its start before the
density is right, and the run ends where those steps left it, in a state of smaller
moments or none, tens of meV per atom too high. A computation from a ground state
(`restart`, `start`) holds nothing: its magnetization is that of its state.

What tells a wrong state:

- A computation whose moments are gone at its end warns, and `last["moments_lost"]` is
  `True`: the absolute magnetization is below 0.05 Bohr magnetons for each atom that
  started with a moment. That is the state without spin, the ground state of a cell that
  is not magnetic and otherwise a stationary state above it.
- `last["magnetic_moments"]` gives the moment of each atom, and the log the magnetization
  and the absolute magnetization of every step. With each label, `info["magnetization"]`
  and `info["absolute_magnetization"]` go into the file: compare them across the labels of
  a set, and start the cells of a set alike.
- Two patterns of signs are two states, whatever the sizes. Where the order is not known,
  as for atoms of chromium, manganese or fcc iron that neighbour each other, compute the
  patterns and keep the lowest:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

patterns = {
    "ferrimagnetic": {"Cr": -1.0, "Co": 1.5, "Ni": 0.6},
    "ferromagnetic": {"Cr": 1.0, "Co": 1.5, "Ni": 0.6},
}
states = {}
for name, magmoms in patterns.items():
    dft = DFT(600.0, magmoms=magmoms)
    states[name] = (dft.compute(cell).energy, dft.last["magnetic_moments"])
lowest = min(states, key=lambda name: states[name][0])
```

## Moments held by a constraint

With `constrain_moments`, the moment of each atom is held at its value in `magmoms`. The
energy, the forces and the virial are those of the cell with those moments, a state the
self-consistent field would leave without the hold: the energy of moments larger or
smaller than the ground state's, as in the longitudinal fluctuations of a magnet heated
toward its Curie point, or labels of moments, energies and forces for a model of both:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

for m in (1.6, 2.0, 2.4, 2.8):
    dft = DFT(600.0, magmoms={"Fe": m}, constrain_moments=True, moment_radius=1.2)
    energy = dft.compute(cell).energy
    print(m, energy, dft.last["magnetic_moments"], dft.last["constraint_fields"])
```

The moment of atom I is M<sub>I</sub> = Σ w(|r − τ<sub>I</sub>|) m(r) dV over the grid, m
the magnetization density, w 1 within the inner radius of its sphere and 0 beyond the
outer one, 1.2 times longer, between them a cubic of zero slope at both ends. By default
the outer radius is 0.99 of half the distance from the atom's species to the nearest
atom, periodic images included, as Quantum ESPRESSO takes it, so that no two spheres meet;
`moment_radius` gives one for all atoms. The values are the moments of those spheres,
which depend on their radii. The energy of the constraint,
Σ μ0<sub>I</sub> (M<sub>I</sub> − m<sub>I</sub>) + λ (M<sub>I</sub> − m<sub>I</sub>)²
with λ the `constraint_strength`, puts the field
μ<sub>I</sub> = μ0<sub>I</sub> + 2λ (M<sub>I</sub> − m<sub>I</sub>) into the potential
of each sphere, w μ<sub>I</sub> added to that of spin up and taken from that of spin down.

- `True` or `"exact"`: the self-consistent field runs again from its last density, each
  μ0<sub>I</sub> raised by 2λ (M<sub>I</sub> − m<sub>I</sub>), until every moment is
  within 1e-4 Bohr magneton of its value; `last["constraint_steps"]` counts the runs. The
  energy of the constraint is then below 1e-5 eV, and the energy that of the held state.
  A larger λ reaches the values in fewer runs; after 50 the computation raises
  `CalculationFailed`.
- `"penalty"`: one self-consistent field with λ (M<sub>I</sub> − m<sub>I</sub>)² alone,
  Quantum ESPRESSO's `constrained_magnetization = "atomic"` with its `lambda`. The moments
  stop short of their values, the nearer the larger λ, and the energy holds that of the
  constraint.

In both, `last["constraint_fields"]` gives μ<sub>I</sub> in eV per Bohr magneton, minus
the derivative of the energy by the value m<sub>I</sub>: the force on the moment, as
the forces are on the atoms. The forces and the virial hold the terms of the spheres as
they move with the atoms and strain with the cell. Along a relaxation or molecular
dynamics give `moment_radius`: the default radius follows the shortest distance, and
the forces do not count its change.

Of [noncollinear spins](#noncollinear-magnetism) and
[spin-orbit coupling](#spin-orbit-coupling) the moments are vectors, each held at its
vector in `magmoms` (a number stands along z): **M**<sub>I</sub> the sphere's integral of
the magnetization **m**, the field **μ**<sub>I</sub> a vector added to the magnetic
potential **B**, and `last["magnetic_moments"]` and `last["constraint_fields"]` (N, 3).
A moment held in size and direction gives the energy of a canted or tilted state, or with
spin-orbit coupling that of a moment turned away from the easy axis:

<!-- skip-test -->
```python
dft = DFT(800.0, kpoints=(12, 12, 12), spin_orbit=True, pseudopotentials="pd-fr",
          magmoms={"Fe": (2.2, 0.0, 0.0)}, constrain_moments=True)  # fmt: skip
dft.compute(iron)  # its moment held along x
```

## Relaxing the moments of a field that does not converge

!!! warning "Experimental"
    `relax_moments` is new: its rules and results may change.

In alloys whose magnetic moments compete, such as CrCoNi expanded a few percent, the
energy hardly changes as the moments of some atoms turn or shrink, and the
self-consistent field can wander among such arrangements without converging. With
`relax_moments=True` a field of collinear spin that does not converge in `max_iterations`
relaxes its moments instead of failing:

1. the moment of each atom in its sphere, from the last density, becomes its target;
2. a field with each moment held near its target by a penalty λ (M − t)², first
   λ = 1 eV per Bohr magneton², converges readily, the soft arrangements held. It
   minimizes the energy plus the penalty: a step downhill of length 1/(2λ), stable however
   long, and its field μ<sub>I</sub> = 2λ (M<sub>I</sub> − t<sub>I</sub>) is minus the
   derivative of the energy by the moment;
3. its moments become the next targets and the held field runs again from its density.
   λ halves after a held field that converges in half of `max_iterations`, so that the
   steps along the soft arrangements grow, and doubles after one that does not, which runs
   again, between 0.01 and 8; below 0.05 eV per Bohr magneton the held fields converge a
   hundred times tighter. Until the largest field is below 0.002 eV per Bohr magneton, at
   most 40 held fields;
4. the free field runs from that density. Should it not converge although the held fields
   reached 0.002 eV per Bohr magneton, the last held field is the result, with a warning: its
   fields vanishing, it is a solution of the free equations, its energy that less the energy
   of the constraint, its moments off the free ones by the field over the stiffness of each
   (some 1e-3 Bohr magneton) and its energy by the square of that.

<!-- skip-test -->
```python
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6}, relax_moments=True)
energy = dft.compute(alloy).energy
# the largest field, strength and steps of each held field, the steps of the free one
relaxed = dft.last["moment_relaxation"]
```

The state reached is a minimum of the energy near the moments where the field wandered,
not necessarily the lowest: several first moments find the others.

How it does: equiatomic CrCoNi of 27 atoms with the ultrasoft files of SSSP, expanded by 8
and 12 %, where neither the defaults nor Quantum ESPRESSO (with its local-TF mixing too)
converge. At 8 % from a ferrimagnetic start 12 held fields bring the largest field from 0.43
to 0.0014 eV per Bohr magneton and the free field converges in 19 steps, at the energy of the
last held field less its constraint to 1e-6 eV/atom; at 12 % the free field converges in 5
steps. At 8 % from a ferromagnetic start the held fields reach 0.0013 eV per Bohr magneton
but the free field still wanders within 7e-6 eV/atom of that state; the held field is then
the result. Where both converge, at 8 % from the ferrimagnetic start, the held field less its
constraint and the free field agree to 1e-6 eV/atom. Among cells of Cr, Co and Ni made by `generate_structures`,
7 of the 8 cells whose field converged neither with the defaults nor with
`preconditioner="ldos"` converge with it, after 6 to 16 held fields.

## The r2SCAN meta-GGA

`functional="r2scan"` takes the meta-GGA r2SCAN of
[Furness et al. (2020)](../../reference/references.md#furness2020), which besides the
density and its gradient depends on the kinetic energy density of the bands,
τ = ½ Σ f |∇ψ|² of each spin. It describes the bonds of solids, their lattices and
energies of formation, and magnets better than PBE, at a few times its cost:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(800.0, kspacing=0.2, functional="r2scan")
result = dft.compute(system, ("energy", "forces", "virial"))
```

The functional is libxc's `MGGA_X_R2SCAN` and `MGGA_C_R2SCAN`, written again for the GPU:
the energy and its derivatives agree with libxc's to 1e-11 and 1e-9 at any point. τ comes
from the bands at each step and is mixed with the density, as Quantum ESPRESSO mixes it;
the Hamiltonian gains −½ ∇·(V<sub>τ</sub> ∇ψ), V<sub>τ</sub> the derivative of the energy by
τ, which costs three more pairs of Fourier transforms of each band, and the stress gains
the part of V<sub>τ</sub>. There are few pseudopotentials made with r2SCAN: those of PBE are
taken, as Quantum ESPRESSO and VASP commonly take them.

A meta-GGA feels the grid more than a GGA: moving all the atoms together changes its
energy a little, and the forces then sum to a small net force, which is taken out as for
any functional (`last["net_force"]`; 4e-7 hartree/bohr for silicon at 400 eV, 1e-7 at
700 eV). A larger `ecutrho` makes the grid finer.

For now r2SCAN takes norm-conserving pseudopotentials, collinear spins or none and double
precision (`precision` is then double), and none of DFT+U or adaptive damping. The
[electronic structure](../properties/electronic-structure.md) takes it too: its bands come
at the density and the kinetic energy density of the field.

## The HSE06 hybrid

`functional="hse"` takes the hybrid HSE06 of
[Heyd, Scuseria and Ernzerhof (2003)](../../reference/references.md#heyd2003): a quarter of
the exchange of short range is the exact exchange of the bands, screened as
erfc(ω r)/r with ω = 0.106 1/bohr, and the rest PBE, so that band gaps come much nearer
experiment than those of PBE. It takes Γ alone, real bands, or a mesh of k-points, with
spin or without:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(500.0, kpoints=(1, 1, 1), functional="hse")
result = dft.compute(cell, ("energy", "forces"))  # a large cell, at Γ

dft = DFT(500.0, kpoints=(4, 4, 4), functional="hse")
result = dft.compute(silicon, ("energy", "virial"))  # the whole mesh, 64 k-points
```

The exact exchange of the occupied bands is built from the products of every pair of
them on the grid of the density, compressed as
[Lin (2016)](../../reference/references.md#lin2016) does, and built again from the bands
of every step of the self-consistent field, which a first field of PBE starts. Quantum
ESPRESSO keeps it fixed through each field and builds it again between fields; the two
reach the same ground state, this one in about a fifth of the steps for silicon. Should
one field not reach it, more follow, each with the exact exchange of the last bands held
fixed (`last["hybrid_steps"]` counts the fields). The energy is that of the last bands
with their own exact exchange, `last["exchange_energy"]` its share (eV), and the forces
and the stress are its derivatives. On a mesh of k-points each band of k exchanges with
the occupied bands of every k' of the mesh, through the screened interaction at
k − k' + **G** (the q of Quantum ESPRESSO the same mesh), whose cost grows as the square of
its k-points. With the symmetry of the crystal the fields of PBE and HSE06 solve the
irreducible k-points alone, and the exchange takes the bands of each other k' of the mesh
as the images of those of its irreducible one: rotated and moved on the grid by the
operation that relates them, conjugated by time reversal. Silicon on 3 × 3 × 3 solves 4 of
the 27 k-points and agrees with the whole mesh to 1e-13 hartree; without symmetry, or
with `symmetry=False`, every k-point of the mesh is solved. There are no ultrasoft or PAW
pseudopotentials, noncollinear spins or spin-orbit coupling yet. With `comm` the pairs of
spin and k-point are shared among pools as for PBE ([below](#many-gpus)), each pool
holding the occupied bands of every k-point on the grid for the exchange of its own, and
the processes of a band group, as for a large cell at Γ, share the exchange of the bands,
each process that of its part of them, each holding every occupied band whole.

## Noncollinear magnetism

With `magmoms` of vectors the spins are noncollinear: each band is a spinor of a spin-up
and a spin-down part and holds one electron, and the magnetization is a vector field
that turns from point to point, as in the spirals, the triangular and the canted orders of
frustrated magnets:

<!-- skip-test -->
```python
import numpy as np

from mdapy.calculators import DFT

# three atoms of a triangular lattice, their moments at 120 degrees in the plane
moments = 2.0 * np.array(
    [[np.cos(t), np.sin(t), 0.0] for t in np.radians([0, 120, 240])]
)
dft = DFT(800.0, kpoints=(6, 6, 8), magmoms=moments)
result = dft.compute(triangle, ("energy", "forces", "virial"))
dft.last["magnetization"]  # the vector of the cell, near zero
dft.last["magnetic_moments"]  # (3, 3): the vector of each atom
```

A number among vectors in a mapping by element stands along z. Without spin-orbit coupling
the energy does not depend on the direction of the magnetization as a whole, only on the
angles between its parts: moments that all start parallel to one direction give the energy,
the forces, the stress and the levels of the collinear computation, the magnetization along
that direction. Exchange and correlation take the densities of spin up and down along the
local magnetization, (n ± |**m**|)/2, as Quantum ESPRESSO does; with PBE, |**m**| takes the
sign of **m** along the first moments when they all start parallel (Quantum ESPRESSO's
`lsign`), so that a magnetization that changes sign keeps the collinear energy. The first
bands start up and down along that direction (along z otherwise), the first moments are held
as for collinear spins. A state the field reaches only by turning moments, as two moments
started at an angle that is not a stationary one, converges slowly: the angle relaxes over
the steps.

The symmetry is that of the magnetic group, as in Quantum ESPRESSO: the operations of the
crystal that take the moment of each atom, an axial vector, to that of the atom it moves to,
and those that reverse it, joined with time reversal. The k-points are the irreducible ones
of those operations, without time reversal by itself, which turns the moments over; the
magnetization is made symmetric as an axial vector. Iron in its cubic cell of two atoms,
magnetized along z, keeps 16 of the 48 rotations of the crystal and 16 more joined with time
reversal, each with and without the translation to the body centre: 75 of the 512 k-points
of an 8 × 8 × 8 mesh, against 35 without spin. The first moments decide the group: a state the
field would reach only by breaking it stays out of reach, as with collinear spins;
`symmetry=False` lets the moments turn freely.

Noncollinear spins take norm-conserving, ultrasoft and PAW pseudopotentials, as Quantum
ESPRESSO does: the occupations of the projectors come in four parts, of the charge and of
the three components of the magnetization, each with its augmentation charges, and the
strengths of the projectors on each spinor block hold the integrals of V and of **B** over
those charges. The one-center terms of PAW take LDA of (n ± |**m**|)/2 on the directions
of the quadrature and, with PBE, the gradient correction of the spin densities expanded
again in harmonics, as Quantum ESPRESSO's. Not DFT+U, for now;
`precision="mixed"` solves their first steps in single precision as it does collinear
bands. `hirshfeld` and `bader` give magnetized spinors vector moments, (N, 3), and `start`
takes their density of four functions. The
[electronic structure](../properties/electronic-structure.md) takes them, and spin-orbit
coupling, as it takes collinear spins.

## Spin-orbit coupling

`spin_orbit=True` couples the spin of the electrons to their motion around the nuclei, which
splits the levels of heavy elements by tenths of an eV to eV, as the 6p of lead or the 5d
of gold and tungsten, and ties the direction of a magnetization to the crystal. The bands are
spinors, as for noncollinear spins, and the pseudopotentials are fully relativistic: each
projector belongs to l and to a total angular momentum j = l ± 1/2, PseudoDojo's FR sets.

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(800.0, kpoints=(8, 8, 8), spin_orbit=True, pseudopotentials="pd-fr")
result = dft.compute(gold, ("energy", "forces", "virial"))  # no magnetization

dft = DFT(1200.0, kpoints=(12, 12, 12), spin_orbit=True,
          magmoms=[[0.0, 0.0, 2.5]], pseudopotentials="pd-fr")  # fmt: skip
dft.compute(iron)  # magnetized along z; along x gives another energy
```

The projectors of l and j act through the states of total angular momentum j, as in
Quantum ESPRESSO ([Theurich and Hill 2001](../../reference/references.md#theurich2001)):
D_ij of the file times the projector on those states, on both spins at once. Without
`magmoms` the magnetization is held at zero, the charge density alone, as Quantum ESPRESSO's
`domag = .false.`: a nonmagnetic crystal, its levels in Kramers pairs, whose k-points
reduce by every operation of the crystal and by time reversal. With them, numbers
along z or vectors, the magnetization follows the moments as for noncollinear spins, and its
direction now changes the energy: the difference between two directions is the energy of
magnetic anisotropy, micro- to millielectronvolts, which needs dense meshes of k-points;
the [force theorem](../properties/magnetic-anisotropy.md) gives it from one collinear field.
Scalar-relativistic pseudopotentials may stand beside fully relativistic ones and act alike
on both spins. Without `spin_orbit`, fully relativistic ones act through their
scalar-relativistic average, the projectors of j = l ± 1/2 of each l weighted by 2j + 1,
as Quantum ESPRESSO averages them. Spin-orbit takes
norm-conserving pseudopotentials only, for now, and otherwise what noncollinear spins take.

## How the results compare with Quantum ESPRESSO

Its [speed against Quantum ESPRESSO](../../performance/dft.md) on GPUs and processors is on
its own page. The [verification](dft-verification.md) adds the equations of state of 72 elements against
all-electron codes.

Quantum ESPRESSO 7.6 (`pw.x`) runs on the same cells, PseudoDojo files, cutoff,
k-points, FFT grid and smearing, with `pbe_pw`. The tests run it each time. The
differences:

| | Silicon, diamond, aluminium (four smearings) | bcc iron, fcc nickel, antiferromagnetic chromium, with spin |
|---|---|---|
| total energy and each of its terms | below 1e-7 hartree per atom | below 1e-7 hartree per atom once the rounded constant below is allowed for |
| eigenvalues of the occupied bands, Fermi level | below 1e-7 hartree | below 1e-6 hartree |
| forces | below 1e-7 hartree/bohr | |
| stress, in sheared cells | 0.003 kbar | 0.02 kbar |
| magnetization | | below 1e-4 Bohr magneton |

With the ultrasoft files of pslibrary 1.0.0, on one grid and on two (`ecutrho`
4 and 8 times `encut`), silicon and aluminium agree in every term of the
energy, the occupied eigenvalues and the Fermi level to 1e-7 hartree and in
the forces to 1e-7 hartree/bohr; bcc iron with spin in the energy to 1e-7
hartree per atom once the rounded constant is allowed for, and in the
magnetization to 1e-6 Bohr magneton. The stress of sheared silicon agrees to
0.01 kbar, that of sheared iron with spin to 0.03 kbar, and both with
differences of strained cells at a fixed basis to 1e-7 hartree.

With the PAW files of pslibrary 1.0.0 (`ecutrho` 8 times `encut`),
aluminium, silicon of two displaced atoms and bcc iron with spin agree in the
energy to 1e-8 hartree per atom (iron once the rounded constant is allowed
for), in the occupied eigenvalues to 1e-7 hartree, in the forces to 1e-7
hartree/bohr, in the stress to 0.01 kbar and, iron, in the magnetization to
1e-6 Bohr magneton.

With DFT+U against Quantum ESPRESSO's `HUBBARD (atomic)`, antiferromagnetic NiO
of four displaced atoms with U = 6 eV on the 3d of nickel, and two displaced
atoms of copper without spin with U = 4 eV, agree in the energy to 1e-8 hartree
per atom (NiO once the rounded constant is allowed for), in the Hubbard energy
to the 8 digits Quantum ESPRESSO prints, in the traces of the occupations to
1e-5, in the forces to 1e-6 hartree/bohr, in the stress to 0.003 kbar, in the
occupied eigenvalues to 1e-6 hartree and, NiO, in the magnetization to 1e-6
Bohr magneton. With ultrasoft and PAW pseudopotentials, two displaced atoms of copper
(PAW of pslibrary, U = 4 eV) and nickel with spin (the semicore ultrasoft dataset of
pslibrary) agree with `pw.x` in the forces to 4e-7 hartree/bohr, in the stress to 1e-7
hartree/bohr³ and in the occupied eigenvalues to 1e-7 hartree, and the change of the
forces and of the stress that U makes agrees with differences of the energy to 3e-6; the
energy agrees to 1e-8 hartree (nickel 2e-11), as without U, the Hubbard energy to 1e-8
hartree and the traces of the occupations to the five decimals `pw.x` prints.

With the dipole correction, against `pw.x` with `tefield` and `dipfield` on the same jump
of the sawtooth (`edir`, `emaxpos` and `eopreg`), and `pp.x` after it: a water molecule
upright in a box (norm-conserving) agrees in the energy to 3e-9 hartree, in the forces to
2e-7 hartree/bohr and in the dipole to the four digits `pw.x` prints, its electrostatic
potential with the sawtooth point by point to 2e-6 eV over 100 eV, and its work functions
to 1e-5 eV; a slab of three layers of aluminium (111) with silicon on one side
(ultrasoft) in the energy to 3e-9 hartree and in the forces to 2e-9 hartree/bohr.
`pw.x` gives no stress with the correction; MDAPY's agrees with differences of strained
cells at a fixed basis to 3e-8 hartree, the water and the slab, with LDA. The vacuum on
both sides of the water is flat, and the two vacuum levels differ by 4πp/A, the step of
a layer of dipoles p per area A.

With the constraint of the moments against `pw.x` with `constrained_magnetization =
"atomic"` and the same `lambda` (`"penalty"`, with the linear edge of the weights of
`pw.x` where MDAPY's are smooth): fcc nickel held at 5.4 Bohr magnetons, `pw.x`'s
`starting_magnetization` times the valence, agrees in the radius of the spheres to 1e-4
bohr, in the moment of the sphere to the 1e-4 Bohr magneton `pw.x` prints, in the energy
of the constraint to 1e-7 hartree, in the energy without it, which is `pw.x`'s total, to
1e-7 hartree, and in the magnetization to 1e-5 Bohr magneton. `pw.x` leaves the terms of
the spheres out of the forces. In two atoms of bcc iron held at 1.3 and 3.1 Bohr magnetons,
where those terms are 3e-5 hartree/bohr in the forces and 3e-3 hartree in the derivative
by the strain, MDAPY's agree with differences of the energy to 2e-7 hartree/bohr and
1e-7 hartree. With `"exact"`, the derivative of the energy by the value of a moment agrees
with −μ to 2e-5 eV per Bohr magneton. Of noncollinear spins, against `pw.x` with `noncolin`
and the same constraint: bcc iron held at 1.5 Bohr magnetons along a direction of no
symmetry agrees in the energy of the constraint to 1e-8 hartree, in the energy without it
to 2e-8 hartree and in the magnetization of the cell to 1e-6 Bohr magneton; two atoms of
iron off their sites held at moments in two directions have forces and a derivative by the
strain that agree with differences of the energy to 2e-7 hartree/bohr and 2e-7 hartree.

With noncollinear spin, against `pw.x` with `noncolin`: iron tilted 40 degrees from z
agrees in the energy to 2e-8 hartree and in the size of the magnetization to 1e-5 Bohr
magneton (without spin-orbit `pw.x` lets its direction drift by 1e-4; MDAPY keeps it),
and gives the collinear energy to 1e-13 hartree with LDA and with PBE. Three atoms of
chromium on a triangular lattice with their moments at 120 degrees, breathing so that the
forces are not zero, agree in the energy to 2e-8 hartree, in the forces to 4e-8
hartree/bohr, in the eigenvalues to 1e-6 hartree and in the absolute magnetization to
2e-5 Bohr magneton, with LDA; their strain derivative agrees with differences of strained
cells to 2e-7 hartree. With PBE and moments that do not start parallel, |**m**| has no sign
and its gradient a kink where the magnetization vanishes between the atoms: the field
converges more slowly, and at higher cutoffs, which resolve the kinks, its residual can
stall above tight tolerances, in `pw.x` as in MDAPY (the same triangle at 20 hartree:
`pw.x` stalls at 5e-8 Ry after 67 steps).

Noncollinear spins with ultrasoft and PAW pseudopotentials, against `pw.x` with `noncolin`
at 15 hartree on 2 × 2 × 1 k-points, with LDA: the breathing triangle of chromium (GBRV's
ultrasoft file) agrees in the energy to 1e-8 hartree, in the stress to 3e-8 hartree/bohr³
and in the absolute magnetization to 3e-8 Bohr magneton; PAW iron of pslibrary in the same
triangle, moments of 3.1 Bohr magnetons, in the energy to 7e-9 hartree, in the forces to
2e-7 hartree/bohr, in the stress to 6e-9 hartree/bohr³, in the one-center energy to 6e-8
hartree and in the occupied levels to 7e-7 hartree (`pw.x` lets the angles drift, its net
magnetization 6e-4 to 2e-3 Bohr magneton; MDAPY keeps them). Iron tilted 40 degrees from z,
ultrasoft and PAW, gives the collinear energy to 3e-13 hartree, the forces to 2e-9
hartree/bohr and the strain derivative to 4e-7 hartree, with PBE; the one-center terms of
a magnetization along one axis are the collinear ones to 1e-14, and those of a
magnetization that turns their strengths agree with differences of the energy. The strain
derivative of the ultrasoft triangle agrees with differences of strained cells to 2e-7
hartree, the symmetry of the magnetic group (6 of 18 k-points) gives the whole mesh's
energy to 2e-13 hartree and forces to 4e-9 hartree/bohr. With PBE and moments that do not
start parallel, iron in the same triangle converges neither in `pw.x` nor in MDAPY, with
PAW or ultrasoft files, as the kinks of |**m**| above.

With spin-orbit, against `pw.x` with `lspinorb` and PseudoDojo's FR pseudopotentials: two
atoms of gold in a sheared cell, one off its site, without magnetism, agree in the energy to
2e-8 hartree, in the forces to 3e-7 hartree/bohr, in the stress to 1e-8 hartree/bohr³ and in
the eigenvalues to 1e-7 hartree, every level twice. Tetragonal iron (c/a 1.1, LDA) magnetized along z and
along x agrees in the energy to 3e-8 hartree and in the magnetization to 1e-6 Bohr
magneton, its size changing with the direction (2.7421 and 2.7459), and in the energy of
magnetic anisotropy, 5.4e-5 hartree, to 3e-11; with PBE the magnetized energies part by
9e-7 hartree, from the rounded constant of Quantum ESPRESSO's spin-polarized PBE (below).
The forces of gold
and strain derivative agree with central differences of the energy to 2e-7. Scalar-relativistic
pseudopotentials with spin-orbit give the field without spin to 1e-9 hartree.

What differs is Quantum ESPRESSO's own:

- Its Ewald sum is converged to about 1e-7 Ry.
- Its spin-polarized PBE correlation takes γ = 0.031091, rounded, where its
  paramagnetic one takes (1 − ln 2)/π². This moves the energy of iron by 1e-6
  hartree, and with PAW by 4e-6 more through the one-center densities. A NumPy
  evaluation of the difference on MDAPY's densities accounts for it to 1e-8.
- Without spin, where the density is negative, as the Fourier tails of the partial core
  charges leave it in a vacuum, its gradient corrections take the energy of |n| with the
  sign of n but the potential of |n| without it: the potential is not the derivative of
  the energy there. MDAPY's is. The energies agree all the same, to 1e-9 hartree for a
  water molecule in a box of 2900 bohr³, whose stress differs from Quantum ESPRESSO's by
  2e-9 hartree/bohr³ (0.06 MPa) and agrees with differences of the energy at a fixed
  basis to 3e-6 hartree, Quantum ESPRESSO's to 9e-6. What remains is the thresholds of
  the gradient corrections, below which they are left out (1e-6 e/bohr³): the energy is
  not smooth where the density crosses them, and differences see the crossings.

The forces also agree with differences of the energy of displaced atoms, to 1e-7
hartree/bohr. The stress agrees with differences of strained cells whose plane
waves keep their Miller indices, to 5e-8 hartree.

With HSE06, `pw.x` runs silicon of eight atoms moved off their sites at Γ, one q-point and
q = 0 without extrapolation or regularization (`x_gamma_extrapolation = .false.`,
`exxdiv_treatment = 'none'`), both taking π/ω² there: what HSE06 adds to the energy of PBE
agrees to 1e-8 hartree, the occupied levels to 1e-7 hartree and the forces to 1e-6
hartree/bohr. The stress agrees with differences of the energy to 2e-7 hartree; that of
`pw.x` differs from it by a pressure, half the derivative by the volume of the term of
q + G = 0 (the exchange of each band with itself, π/ω² over the volume), which both energies
hold, and by up to 1e-6 hartree/bohr³ (0.3 kbar) besides: `pw.x`'s stress of exact
exchange is δE_x/(2Ω) + T/4 where the derivative of the energy is δE_x/Ω + T (T the
derivative of the kernel, `exx_stress` of `exx_bp.f90`), which its own bands reproduce to
2e-9 hartree/bohr³ and differences of its own energies under strain confirm. For triplet O2
in a box with spin at 40 hartree, what HSE06 adds to the energy of PBE agrees to 1e-9
hartree and the forces to 6e-7 hartree/bohr; its occupied levels move away from those of
`pw.x` by 3e-6 to 4.4e-6 hartree more than with PBE: beyond s = 8.3, in the tails of the
density, both hold the reduced gradient of the short-range exchange near 8.57, but the
potential of `pw.x` (`pbexsr`) leaves out the derivative of that cap; `pw.x` with it put in
agrees with MDAPY's levels to 4e-7. On a mesh of 2 × 2 × 2 k-points (q the same), two atoms
of silicon in a sheared cell, one off its site: what HSE06 adds to the energy of PBE agrees
to 1e-9 hartree, the forces to 5e-8 hartree/bohr and the occupied levels to 5e-8 hartree,
and the strain derivative agrees with differences of the energy to 1e-7.

With r2SCAN, `pw.x` 7.6 built with libxc 7.1.2 runs silicon and iron with spin in sheared
cells: the energies agree to 2e-8 hartree, the forces to 2e-8 hartree/bohr, the stress
to 0.002 kbar, the occupied levels to 1e-8 hartree and the magnetization to 1e-9 Bohr
magneton; the stress agrees with differences of the energy to 1e-8 hartree, and the
forces with them before their mean is taken out to 1e-9 hartree/bohr.

!!! quote "Please cite"
    The pseudopotentials ([van Setten et al. 2018](../../reference/references.md#vansetten2018)
    for PseudoDojo) and the functional ([Perdew and Wang 1992](../../reference/references.md#perdew1992),
    [Perdew et al. 1996](../../reference/references.md#perdew1996), for PBEsol
    [Perdew et al. 2008](../../reference/references.md#perdew2008), for r2SCAN
    [Furness et al. 2020](../../reference/references.md#furness2020), and for HSE06
    [Heyd et al. 2003](../../reference/references.md#heyd2003) and
    [Lin 2016](../../reference/references.md#lin2016)); the methods:
    [Theurich and Hill (2001)](../../reference/references.md#theurich2001) for spin-orbit,
    [Davidson (1975)](../../reference/references.md#davidson1975),
    [Kresse and Furthmüller (1996)](../../reference/references.md#kresse1996),
    [Kerker (1981)](../../reference/references.md#kerker1981),
    [White and Bird (1994)](../../reference/references.md#white1994),
    [Nielsen and Martin (1985)](../../reference/references.md#nielsen1985),
    [Methfessel and Paxton (1989)](../../reference/references.md#methfessel1989),
    [Marzari et al. (1999)](../../reference/references.md#marzari1999).
    The comparisons are with Quantum ESPRESSO
    ([Giannozzi et al. 2017](../../reference/references.md#giannozzi2017)).
