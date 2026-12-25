# GPUs, memory and precision

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

This page says how several GPUs share one configuration or many, and how much memory of the GPU a cell takes; the parameters `precision` and `kernels` of the [DFT](dft.md) choose the arithmetic and whose kernels run.

## Many GPUs

GPUs serve the DFT in two ways. Many configurations, as the labels of a training set,
run side by side, each on one GPU, or several on one GPU. One configuration too large
or too slow for one GPU runs on several through `comm`:
[one configuration on several GPUs](#one-configuration-on-several-gpus).

### Many configurations

Many configurations share the GPUs of a machine as processes of their own, one GPU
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

For magnetic cells give the calculator [`rescue=True`](scf.md#rescuing-a-field), so that a
field that does not converge is tried with other settings before it raises.

Four to eight threads fill a GPU with cells of a few dozen atoms; a cell of hundreds of
atoms fills it alone. Configurations side by side hold the sum of their
[memory](#memory-of-the-gpu).

### One configuration on several GPUs

One configuration of many k-points or of two spins can run on several GPUs:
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
[electronic structure](electronic-structure.md#results) of a `DFT` with
`comm` shares its wave vectors among the processes too: its band structures, densities
of states and dielectric response.

Where one process fails while the others wait for it, as one whose GPU has too little
memory left, it prints its error after 30 s and ends the job.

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

## Precision and kernels

`precision` chooses the arithmetic of the self-consistent field:

| `precision` | What runs |
|---|---|
| `"double"` (default) | every step in double precision |
| `"mixed"` | the first steps in single precision, the last in double, for GPUs of little double precision (most cards for games and workstations); the label is that of double precision, and `last["single_steps"]` counts the steps in single |
| `"auto"` | mixed on GPUs of little double precision, double on V100, A100, H100 and GH200 |

Mixed precision holds 5 to 10 % more of the GPU's memory at its peak: a cell that only just
fits in double runs with `"double"`.

`kernels` chooses whose kernels run on the GPU:

| `kernels` | What runs |
|---|---|
| `"mdapy"` (default) | MDAPY's own: the fast Fourier transforms, the dense linear algebra (the products of matrices and the triangular solves), the Hermitian eigensolver and the Cholesky factorization, so everything a DFT would otherwise take from the libraries of the vendor; these are not loaded. Only sizes of a grid given that are not products of 2, 3, 5 and 7 go to the FFT of the vendor. The same computation on the same GPU gives the same numbers to the last bit at each run |
| `"vendor"` | the GPU libraries of the vendor throughout: cuFFT, cuBLAS and cuSOLVER on NVIDIA GPUs, of the extra `cuda12-vendor`; hipFFT, hipBLAS and hipSOLVER on AMD GPUs. They do not promise the same bits at each run when the k-points are solved side by side |

The results of the two agree to rounding, and `last["provenance"]` keeps which one ran.
Their speeds are in [Performance](../performance/dft.md).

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
[the measurements](../performance/dft.md#memory).

### Bands on the host

Small cells of many k-points hold most of their memory in the bands, all the more with
spinors, whose bands are twice as long and twice as many. With `bands_on_host=True` the
bands of every k-point and spin stay in the memory of the host, in pages pinned for the
copies, and those of each are copied to the GPU while they are solved, added to the
density or used for the forces and the stress, and back once solved: the GPU holds the
bands of one k-point at a time (of each host thread that solves k-points), the host all of
them.

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(816, kpoints=(10, 10, 10), magmoms=[[0.0, 0.0, 2.5]], spin_orbit=True,
          symmetry=False, functional="lda_pw", pseudopotentials="pd-fr", bands_on_host=True)  # fmt: skip
```

The results are those of the bands on the GPU to the last bit. Iron with spin-orbit
coupling at 30 Ha on a mesh of 10 x 10 x 10 k-points without symmetry holds 459 MiB of
bands: the GPU held 490 MiB at most with the bands on it, 32 MiB with the bands on the
host, and the steps took 2 % longer (1 % on 6 x 6 x 6 k-points) on a V100 joined to its
host by PCIe 3. The bands of a run stay on the host for the next run that starts from them
(`restart`). A hybrid (`"hse"`) and band groups (more processes than k-points and spins)
need every band on the GPU and do not take it; the responses (`dielectric`, phonons by
perturbation theory) solve their own field with the bands on the GPU.

## The electronic structure on several GPUs

With a `DFT` of a communicator of several processes, started by
`mpirun`, the self-consistent field runs on all of them as the
[DFT](#many-gpus) does, and so does what follows: the bands at other
wave vectors (`energies`, `band_structure`, `dos`, `projected_dos`, `populations`,
`unfold`, `thermal`) are shared among the processes, one GPU each, each solving a block of
the wave vectors, and `dielectric` shares the wave vectors of its mesh (and the spins) as
the pools of the field do; `phonons` and `electron_phonon` share the wave vectors of the phonons that the
symmetry does not relate, each process finding the dynamical matrices of its turn on its
GPU, so that more processes than those wave vectors gain nothing; every process gets the
whole result. The fields of the density
(`density`, `magnetization`, `kinetic_energy_density`, `elf`, `electrostatic_potential`,
`bader`, `work_function`) are computed on every process.

<!-- skip-test -->
```python
# mpirun -np 4 python sic.py, on a machine of four GPUs
from mpi4py import MPI

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

silicon_carbide = primitive_cell(
    build_crystal("zincblende", 4.36, elements=["Si", "C"])
)
dft = DFT(800.0, kspacing=0.2, smearing="fixed", comm=MPI.COMM_WORLD)
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)
bands = structure.band_structure("auto")  # the same on every process
```
