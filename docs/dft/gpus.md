# GPUs, memory and precision

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

A single GPU is enough for most calculations. This page explains how to use several, how
much GPU memory a cell needs and what to do if it does not fit. It also explains two
parameters of the [DFT calculator](dft.md): `precision` chooses the arithmetic, and
`kernels` chooses whose code runs on the GPU.

## Many GPUs

There are two ways to use several GPUs. If you have many configurations, such as the
labels of a training set, compute them side by side, one or several on each GPU. If you
have a single configuration that is too large or too slow for one GPU, let several GPUs
compute it together with `comm`, as in [One configuration on several
GPUs](#one-configuration-on-several-gpus).

### Many configurations

Start one process for each GPU with `mpirun`, and let each process take its share of the
configurations:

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

A small cell leaves most of a GPU idle. MDAPY already solves its k-points side by side, on
threads of the processor. To fill the GPU further, compute several configurations at the
same time from threads of one process. Each thread needs a calculator of its own:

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

For magnetic cells, set [`rescue=True`](scf.md#rescuing-a-field) in the calculator. If a
cell does not converge, it is then tried with other settings before an error is raised.

With cells of a few dozen atoms, four to eight threads fill a GPU. A cell of hundreds of
atoms fills it alone. Configurations that run side by side need the sum of their
[memory](#memory-of-the-gpu).

### One configuration on several GPUs

With `comm`, several processes compute one configuration together. They share its
k-points, and with spin also the two spins: each GPU solves the bands of its own pairs of
spin and k-point, and every process gets the whole result. This pays off if the
configuration has at least as many such pairs as there are GPUs.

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

**More processes than pairs.** A large cell at Γ has only one pair, or two with spin. The
processes that work on the same pair then form a band group. They share the plane waves of
its bands: each process stores its part of every band and of the projectors, and they
solve the bands together step by step. This spreads the memory of the cell over the GPUs
of the group, so a cell that is too large for one GPU can run on several. It pays off for
cells of hundreds of atoms, while a cell of a few dozen atoms runs slower on several GPUs
than on one.

- MDAPY first divides the processes among the pairs, and then into band groups. With 8
  processes and 2 pairs there are 2 groups of 4.
- The GPUs of a group on one machine pass their data to each other directly. A group across
  machines gains only with NCCL, see below. Without it, the data go through the processors
  and the calculation can become slower than on one GPU.
- The bands of noncollinear spins and of spin-orbit coupling form band groups in the same
  way.
- An [electronic structure](electronic-structure.md#results) made from a `DFT` with `comm`
  shares its wave vectors among the processes too, see
  [below](#the-electronic-structure-on-several-gpus).

If one process fails while the others wait for it, for example because its GPU has too
little memory, it prints its error after 30 s and ends the job.

This example computes one large cell on two GPUs:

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

On NVIDIA GPUs a band group can exchange its data through NCCL, NVIDIA's library for this
purpose. It is a separate package, just as mpi4py is:

```bash
pip install nvidia-nccl-cu12
```

MDAPY finds NCCL when it forms the group. With it, the transposes of the bands before and
after their Fourier transforms run at the same time as the transforms, which saves time.
Without it, or if processes of a group share a GPU, MDAPY exchanges the data itself, and
the results are the same. For 512 atoms of silicon at Γ on V100 GPUs that are connected
through the processors, one GPU takes 109.6 s, four take 43.8 s without NCCL and 38.2 s
with it, which is 2.9 times as fast as one GPU.

## Precision and kernels

`precision` chooses the arithmetic of the self-consistent field:

| `precision` | What runs |
|---|---|
| `"double"` (default) | every step in double precision |
| `"mixed"` | the first steps in single precision and the last ones in double. It is meant for GPUs that are slow in double precision, as most cards for games and workstations are. The result has the accuracy of double precision, and `last["single_steps"]` counts the steps in single precision |
| `"auto"` | `"mixed"` on GPUs that are slow in double precision, `"double"` on V100, A100, H100 and GH200 |

At its peak, mixed precision needs 5 to 10 % more GPU memory. If a cell only just fits in
double precision, keep `"double"`.

`kernels` chooses whose code does the numerical work on the GPU:

| `kernels` | What runs |
|---|---|
| `"mdapy"` (default) | MDAPY's own code for everything that a DFT usually takes from the libraries of the vendor: the fast Fourier transforms, the matrix products and triangular solves, the Hermitian eigensolver and the Cholesky factorization. The libraries of the vendor are not even loaded, unless a grid has a size that is not a product of 2, 3, 5 and 7, which goes to their FFT. The same calculation on the same GPU gives the same numbers to the last bit in every run |
| `"vendor"` | the libraries of the vendor: cuFFT, cuBLAS and cuSOLVER on NVIDIA GPUs, which the extra `cuda12-vendor` installs, or hipFFT, hipBLAS and hipSOLVER on AMD GPUs. When k-points are solved side by side, they do not promise the same bits in every run |

The results of both agree to rounding, and `last["provenance"]` records which one ran.
[Performance](../performance/dft.md) compares their speed.

## Memory of the GPU

With many k-points, the bands take most of the GPU memory. For each k-point and spin,
MDAPY stores the number of plane waves n times the number of bands, as complex numbers of
16 bytes. A cell of Ω bohr³ with a cutoff `encut` of E hartree has about
$\Omega\,(2E)^{3/2}/6\pi^2$ plane waves, or half as many if Γ is the only k-point, because
the bands are then real. A few other things need memory too:

- the projectors of the atoms, the basis of the eigensolver (twice as large as the bands
  it is solving), the boxes of the Fourier transforms (256 MiB at most), and the densities
  and potentials on the grid;
- the CUDA context, 0.3 to 0.6 GiB;
- with `kernels="vendor"`, the libraries of the vendor. On an H100 or GH200 they need
  about 0.4 GiB for each host thread that solves k-points, on a V100 0.05 GiB. Small cells
  with many k-points use eight such threads.

The table shows measured values from a GH200, with the libraries of the vendor in double
precision. The atoms were displaced as in a training set, so only time reversal reduces
the k-points:

| Cell | Cutoff, kspacing | k-points × spins | Bands | In use (GiB) | On the GPU (GiB) |
|---|---|---|---:|---:|---:|
| Al4, fcc | 600 eV, 0.15 1/Å | 666 × 1 | 10 | 0.4 | 4.4 |
| Al32 | 600 eV, 0.15 1/Å | 112 × 1 | 58 | 2.4 | 3.5 |
| Al108 | 600 eV, Γ | 1 × 1 | 195 | 2.6 | 3.6 |
| Al108 | 600 eV, 0.15 1/Å | 36 × 1 | 195 | 10.3 | 11.4 |
| Fe16, bcc, 3 μB | 900 eV, 0.2 1/Å | 112 × 2 | 154 | 6.4 | 7.8 |
| Fe54, bcc, 3 μB | 900 eV, 0.2 1/Å | 36 × 2 | 519 | 25.0 | 26.8 |

"In use" is the peak of what the arrays of the DFT take. "On the GPU" is the peak of the
whole device, including the context and the libraries. Mixed precision needs 5 to 10 %
more. Configurations side by side need the sum: eight cells of Al32 at once take 19.2 GiB
and fit on a V100 with 32 GB, sixteen do not.

A calculation keeps its memory in a pool. At its end it returns to the device what the
pool holds beyond the needs of its steps, so a process keeps the memory of its recent
calculations and not the most it ever used. On AMD GPUs the pool returns memory sooner, as
soon as more of it is free than in use.

`last["gpu_memory"]` contains the largest values seen at the end of the steps, in MiB.
`in_use` is what the arrays of the DFT take, and `reserved` is the size of the pool. Both
count the whole process, with the configurations of all its threads. `device` is
everything in use on the GPU, including the context, the libraries and other processes.
See [the measurements](../performance/dft.md#memory) for more numbers.

### Bands on the host

In small cells with many k-points, almost all the memory goes to the bands, and even more
so with spinors, which are twice as long and twice as many. If they do not fit on the GPU,
set `bands_on_host=True`. The bands of all k-points and spins then stay in the memory of
the host, in pinned pages that can be copied quickly. MDAPY copies the bands of a k-point
to the GPU when it solves them or needs them for the density, the forces or the stress,
and copies them back once they are solved. The GPU then stores the bands of only one
k-point at a time for each host thread that solves k-points.

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(816, kpoints=(10, 10, 10), magmoms=[[0.0, 0.0, 2.5]], spin_orbit=True,
          symmetry=False, functional="lda_pw", pseudopotentials="pd-fr", bands_on_host=True)  # fmt: skip
```

The results are the same to the last bit. We measured the cost for iron with spin-orbit
coupling at 30 Ha, on a mesh of 10 x 10 x 10 k-points without symmetry, whose bands take
459 MiB. The GPU memory in use falls from 490 MiB to 32 MiB. On a V100 connected to its
host by PCIe 3 the steps take 2 % longer, and 1 % longer on 6 x 6 x 6 k-points.

With `restart`, the bands stay on the host for the next calculation. A hybrid functional
(`"hse"`) and band groups (more processes than pairs of k-point and spin) need every band
on the GPU, so they cannot be combined with `bands_on_host`. The responses (`dielectric`,
and phonons from perturbation theory) solve a field of their own and keep its bands on the
GPU.

## The electronic structure on several GPUs

If the `DFT` has a communicator of several processes, started with `mpirun`, the
[electronic structure](electronic-structure.md) uses all of them too. The self-consistent
field is shared as described under [Many GPUs](#many-gpus). Its methods share the work
like this, and every process gets the whole result:

| Methods | What the processes share |
|---|---|
| `energies`, `band_structure`, `dos`, `projected_dos`, `populations`, `cohp`, `unfold`, `thermal`, `mesh_error` | the wave vectors: each process solves a block of them on its GPU |
| `dielectric` | the wave vectors of its mesh, and the spins, as in the self-consistent field |
| `phonons`, `electron_phonon` | the wave vectors of the phonons that the symmetry does not relate: each process computes the dynamical matrices of its share. More processes than such wave vectors bring no gain |
| `density`, `magnetization`, `kinetic_energy_density`, `elf`, `electrostatic_potential`, `bader`, `work_function` | nothing: every process computes them whole |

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
