# Plane-wave DFT

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · under development: see [How it was checked](verification.md)</p>

`DFT` computes the energy, the forces and the virial of a periodic cell by Kohn–Sham
density functional theory in plane waves, on a GPU. It is a
[calculator](../simulation/potentials/calculators.md), as the potentials of MDAPY are:
labels of training sets, relaxations, molecular dynamics and properties take it as they
take EAM or NEP. Use it for cells of up to a few hundred atoms where no potential is
known or trusted. [A first calculation](first.md) starts from installing it; this page
lists what it takes and gives.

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
self-consistent field, as the [electronic structure](electronic-structure.md). The DFT
needs the GPU part of MDAPY, `pip install "mdapy[cuda12]"` on an NVIDIA GPU: see
[Installation](../getting-started/installation.md#on-a-gpu) for AMD GPUs and for
NVIDIA's libraries. Without it, `DFT` raises an error that says what to install.

## Parameters

<!-- skip-test -->
```python
DFT(encut, *, ecutrho=None, pseudopotentials=None, kpoints=None, kspacing=0.25,
    smearing="gaussian", sigma=0.1, magmoms=None, hubbard=None, spin_orbit=False,
    functional=None, tolerance=1e-6, max_iterations=100, mixing=None,
    magnetic_mixing=1.0, kerker=1.5, preconditioner="kerker", bands=None, seed=0,
    gpu=None, restart=False, symmetry=None, moment_radius=None, hirshfeld=False,
    bader=False, basis_correction=False, constrain_moments=False, relax_moments=False,
    constraint_strength=1.0, dipole_correction=None, precision="double",
    kernels="mdapy", comm=None, log=None, start=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `encut` | float64 | | eV | the kinetic energy cutoff of the plane waves, as VASP's ENCUT |
| `ecutrho` | float64 | 4 `encut`, 8 with ultrasoft or PAW pseudopotentials | eV | the cutoff of the density, as QE's ecutrho |
| `pseudopotentials` | mapping or path | `$MDAPY_PSEUDO_DIR` | | UPF files by element, or a folder with `{element}.upf` or one `{element}_*.upf` of each element |
| `kpoints` | (3,) int32 | `None` | | a Gamma-centered mesh of k-points |
| `kspacing` | float64 | 0.25 | 1/Å | without `kpoints`, the largest spacing of the mesh, 2π included, as VASP's KSPACING |
| `smearing` | str | `"gaussian"` | | `"gaussian"`, `"fermi-dirac"`, `"methfessel-paxton"` (first order), `"marzari-vanderbilt"`, or `"fixed"` for insulators |
| `sigma` | float64 | 0.1 | eV | the width of the smearing |
| `magmoms` | mapping or (N,) float64 or (N, 3) float64 | `None` | Bohr magneton | the first magnetic moments, by element or one per atom; with numbers the spins are collinear, with vectors noncollinear ([noncollinear magnetism](noncollinear.md#noncollinear-magnetism)); the magnetization stays theirs for the first steps, while the density settles ([the first moments and the magnetic state](magnetism.md#the-first-moments-and-the-magnetic-state)) |
| `hubbard` | mapping of str to (str, float64) | `None` | eV | DFT+U: for an element the label of one of its pseudo-orbitals, such as `"3d"`, and U |
| `spin_orbit` | bool | `False` | | spin-orbit coupling on spinors, with fully relativistic pseudopotentials ([spin-orbit coupling](noncollinear.md#spin-orbit-coupling)) |
| `functional` | str | that of the pseudopotentials, as Quantum ESPRESSO takes it | | `"pbe"`, `"pbe_pw"`, `"pbesol"`, `"pbesol_pw"`, `"lda_pw"`, `"lda_pw_mod"`, `"r2scan"` ([the r2SCAN meta-GGA](functionals.md#the-r2scan-meta-gga)) or `"hse"` ([the HSE06 hybrid](functionals.md#the-hse06-hybrid)) |
| `tolerance` | float64 | 1e-6 | eV | the self-consistent field stops when the energy changes by less and the Hartree energy of the change of the density is below it |
| `max_iterations` | int32 | 100 | | the steps of the self-consistent field before it fails |
| `mixing` | float64 | None | | the share of the residual of the density taken at each step; None for 0.7 without spin, as Quantum ESPRESSO, and 0.4 with it |
| `magnetic_mixing` | float64 | 1.0 | | with spin, the share of the residual of the magnetization taken at each step, as VASP's AMIX_MAG |
| `kerker` | float64 | 1.5 | 1/Å | the wave vector of Kerker's preconditioner of the mixing, 0 for none |
| `preconditioner` | str | `"kerker"` | `"kerker"`, `"ldos"` | of the mixing of the total density: `"ldos"` from the local density of states at the Fermi level of each step ([Herbst and Levitt 2021](../reference/references.md#herbst2021)), which screens the metal and not the vacuum or the insulator of a cell: slabs, surfaces, and magnetic alloys whose moments Kerker's lets wander or fall |
| `bands` | int32 | `None` | | bands per k-point and spin; by default four or 10 % more than the occupied ones for fixed occupations, else the larger of 1.2 N/2 and N/2 + 4 for N electrons |
| `symmetry` | bool | `None` | | the symmetry of the crystal, found by [spglib](https://spglib.readthedocs.io): the irreducible k-points alone, the density, the occupations of the projectors, the forces and the stress made symmetric; with vectors of the moments or spin-orbit coupling that of the magnetic group; by default when spglib is installed |
| `seed` | int32 | 0 | | seed of the random first bands |
| `gpu` | int32 | `None` | | the GPU of this process, by its index among those it sees; by default the first |
| `restart` | bool or str | `False` | `True`, `"atomic"`, `"second_order"` | start each computation from the bands and the density of the last, as the steps of a relaxation or of molecular dynamics may; `"second_order"` extrapolates the density from the last three computations ([Arias et al. 1992](../reference/references.md#arias1992)), fewer iterations along molecular dynamics; labels of a training set should start cold |
| `hirshfeld` | bool | `False` | | also Hirshfeld's charge of each atom, and with spin its moment (of magnetized spinors a vector), as the columns `hirshfeld_charge` and `hirshfeld_moment` of a result ([charges and moments of the atoms](charges.md#charges-and-moments-of-the-atoms)) |
| `bader` | bool | `False` | | also Bader's charge, volume and with spin moment of each atom (of magnetized spinors a vector), as the columns `bader_charge` and `bader_moment` of a result ([charges and moments of the atoms](charges.md#charges-and-moments-of-the-atoms)) |
| `dipole_correction` | int32 or str | `None` | `0`, `1`, `2`, `"x"`, `"y"`, `"z"` | for a slab, or a molecule, with vacuum along that cell vector: a sawtooth potential cancels the field of the dipoles of its periodic images ([slabs and the dipole correction](slabs.md#slabs-and-the-dipole-correction)) |
| `moment_radius` | float64 | `None` | Å | with spin, the radius of the spheres within which the magnetic moment of each atom is integrated; by default half the shortest distance between two atoms of the cell, their periodic images included, the same for all atoms, so that the spheres do not overlap; with `constrain_moments`, the outer radius of the spheres of the constraint |
| `constrain_moments` | bool or str | `False` | `True`, `"exact"`, `"penalty"` | with `magmoms`, hold the moment of each atom, that of a sphere around it, at its value in `magmoms`: `True` or `"exact"` to 1e-4 Bohr magneton, `"penalty"` by the energy `constraint_strength` (M − m)² alone, which leaves M short of m, as Quantum ESPRESSO's `constrained_magnetization = "atomic"`; of noncollinear spins and spin-orbit coupling the vectors ([moments held by a constraint](constraints.md#moments-held-by-a-constraint)) |
| `constraint_strength` | float64 | 1.0 | eV per Bohr magneton² | λ, the strength of the constraint |
| `relax_moments` | bool | `False` | | with `magmoms` of collinear spin, relax the moments of a field that does not converge (experimental, [relaxing the moments of a field that does not converge](constraints.md#relaxing-the-moments-of-a-field-that-does-not-converge)) |
| `basis_correction` | bool or float64 | `False` | eV per atom | add the Pulay stress to the virial: `True` estimates dE/dln(`encut`) at each computation from two more fields at lower cutoffs, a number gives it ([the Pulay stress](convergence.md#the-pulay-stress)) |
| `precision` | str | `"double"` | `"double"`, `"mixed"`, `"auto"` | `"mixed"`: the first steps of the self-consistent field in single precision, the last in double, for GPUs of little double precision (most cards for games and workstations); the label is that of double precision, `last["single_steps"]` the steps in single precision. `"auto"`: mixed on those GPUs, double on V100, A100, H100 and GH200. Mixed precision holds about a tenth more of the GPU's memory at its peak: a cell that only just fits in double runs with `"double"` |
| `kernels` | str | `"mdapy"` | `"mdapy"`, `"vendor"` | Whose kernels run on the GPU. `"mdapy"`: those of MDAPY, the fast Fourier transforms, the dense linear algebra (the products of matrices and the triangular solves), the Hermitian eigensolver and the Cholesky factorization, which is all the DFT takes from the libraries of the vendor, which it does not load; only sizes of a grid given that are not products of 2, 3, 5 and 7 go to the FFT of the vendor. `"vendor"`: the GPU libraries of the vendor throughout (cuFFT, cuBLAS and cuSOLVER on NVIDIA GPUs, of the extra `cuda12-vendor`; hipFFT, hipBLAS and hipSOLVER on AMD GPUs). The results agree to rounding; `last["provenance"]` keeps which one ran |
| `comm` | mpi4py communicator | `None` | | processes that compute each configuration together, one GPU each, sharing its k-points and spins, and where they are more than those, the plane waves of the bands of each ([many GPUs](gpus.md#many-gpus)); every process calls `compute` with the same system and gets the whole result; without `gpu` each takes the GPU of its rank on its machine |
| `log` | path or stream | `None` | | where every step of the self-consistent field of each computation is written, with the parameters it took ([the log and the parameters of each computation](logs.md#the-log-and-the-parameters-of-each-computation)) |
| `start` | path | `None` | | a ground state that `save` wrote, which the first computation starts from ([the ground state in a file](logs.md#the-ground-state-in-a-file)) |

## Results

| Attribute or method | Meaning |
|---|---|
| `cutoff` | 0: the calculator needs no neighbor list |
| `compute(system, properties, *, neighbors=None)` | the free energy in eV, the forces in eV/Å and, when asked, the virial in eV; `neighbors` is not used |
| `last` | of the last computation: `iterations`, `restarted`, `fermi` (eV), `top_occupation` (the largest occupation of the highest band, a fraction of a full band: above about 1e-3 the bands are too few, more with `bands`), `magnetization` and `absolute_magnetization` (Bohr magnetons, with spin; noncollinear, `magnetization` a (3,) float64 vector), `magnetic_moments` ((N,) float64 Bohr magnetons, with spin: the magnetization density, spin up minus spin down, integrated within a sphere of `moment_radius` around each atom, in the order of the atoms; noncollinear, (N, 3) float64 vectors) and `moment_radius` (Å, the radius used), `held_steps` (with spin, the first steps whose magnetization stayed that of `magmoms`) and `moments_lost` (with spin, whether the moments it started with are gone, [the first moments and the magnetic state](magnetism.md#the-first-moments-and-the-magnetic-state)), with `constrain_moments` `magnetic_moments` those of the spheres of the constraint, `constraint_radii` ((N,) float64 Å, their outer radii), `constraint_energy` (eV), `constraint_fields` ((N,) float64 eV per Bohr magneton) and `constraint_steps` ([moments held by a constraint](constraints.md#moments-held-by-a-constraint)), with `relax_moments` and a relaxation `moment_relaxation` (a dict of the largest field of each held field, eV per Bohr magneton, their strengths, eV per Bohr magneton², their steps and those of the free field), with `hirshfeld` `hirshfeld_charges` ((N,) float64 elementary charges) and with spin `hirshfeld_moments` ((N,) float64 Bohr magnetons), with `bader` `bader_charges`, `bader_volumes` (Å³) and with spin `bader_moments`, with `dipole_correction` `dipole` (e·Å, the dipole of the cell across the vacuum, the ions positive), `net_force` (eV/Å), `kpoints`, `grid`, `gpu_memory` (the [memory of the GPU](gpus.md#memory-of-the-gpu) in MiB), `provenance`, `calculation` (its number among the computations of the calculator) and `parameters` (every parameter it took, [the log and the parameters of each computation](logs.md#the-log-and-the-parameters-of-each-computation)) |
| `log`, `start` | the log and the ground state given |
| `save(path)` | writes the ground state of the last computation ([the ground state in a file](logs.md#the-ground-state-in-a-file)) |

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

## Errors

The constructor raises `InvalidParameter` for a cutoff, width, tolerance or
mesh that is not positive, an unknown smearing, or a folder that does not
exist. `compute` raises `InvalidParameter` for a box that is not periodic
along a, b and c, an element without a pseudopotential, or a moment for each
atom of the wrong number; `ValueError` for a Hubbard orbital that is not in
the file; `MissingProperty` without an `element` column; `MemoryError` when
the GPU runs out of memory, its message the memory the bands of every k-point
and spin take at most and what brings it down (a larger `kspacing`, a lower
`encut`, or several GPUs sharing the k-points through `comm`);
and [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed)
when the self-consistent field does not converge, with its last energies, or when with
spin it converges to more absolute magnetization than there are electrons: a state no
density can have, where its steps ran away (seen with the semicore datasets of nickel of
pslibrary in cells of several atoms at the default mixing; 0.2 and 0.3 keep them).
