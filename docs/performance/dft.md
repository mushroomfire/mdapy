# Plane-wave DFT

This page compares MDAPY's [plane-wave DFT](../dft/dft.md) with `pw.x` of Quantum ESPRESSO.
Both compute the ground state, the forces and the stress of the same four cells. MDAPY runs on
one GPU, and `pw.x` on the same GPUs and on a whole node of processors. Later sections give the
times of MDAPY [on several GPUs](#on-several-gpus) and the [GPU memory](#memory) that it needs.

Both codes use the same cells, pseudopotentials, cutoffs, k-point meshes, smearing, numbers of
bands, starting moments and functional, which is the PBE of Quantum ESPRESSO (`"pbe_pw"`).

| Case | Atoms | Pseudopotentials | Cutoff (Ha) | Density cutoff (Ha) | k-points | Bands | Smearing, spin |
|---|---:|---|---:|---:|---|---:|---|
| Si64 | 64 | PseudoDojo 0.4, norm-conserving | 18 | 72 | 2 × 2 × 2, 8 | 141 | none |
| Si216 | 216 | PseudoDojo 0.4, norm-conserving | 18 | 72 | Γ | 476 | none |
| W54 | 54 | PseudoDojo 0.4, norm-conserving, 5s and 5p in the valence | 37 | 148 | 2 × 2 × 2, 8 | 454 | Marzari–Vanderbilt, 0.01 Ha |
| Fe54 | 54 | pslibrary 1.0.0, PAW, 3s and 3p in the valence | 35.5 | 248 | 2 × 2 × 2, 8 | 519 | Gaussian, 0.01 Ha; 2.5 μB per atom |

The cutoffs are the "normal" hints of PseudoDojo and the suggested minimum of the pslibrary
file. The numbers of bands are the defaults of MDAPY, and `pw.x` is given the same numbers.

## Results

The runs used nodes of the Triton cluster of Aalto University: an NVIDIA A100-SXM4-80GB, an
NVIDIA H100 80GB HBM3, an NVIDIA GH200 144G HBM3e (with a Grace processor, aarch64), and a node
with two AMD EPYC 7713 of 64 cores each.

- MDAPY, from the branch `dft` of November 2026, was built with CUDA 12.6.2 and GCC 13.3.0, and on the GH200 with
  CUDA 12.9 and GCC 14 of conda-forge.
- Quantum ESPRESSO 7.6 ran on the GPUs, with one MPI process on one GPU. It was built for this
  comparison with the NVIDIA HPC SDK 23.9 (CUDA Fortran and OpenACC, cuFFT, cuBLAS and
  cuSOLVER).
- Quantum ESPRESSO 7.2 ran on the processors with 128 MPI processes and one pool for each
  k-point. It is the build of the cluster, with OpenBLAS, FFTW and ScaLAPACK.

![The time of MDAPY and Quantum ESPRESSO to the ground state, the forces and the stress of the four cases](images/dft.png)

*The time of a whole run, from the start to the forces and the stress: lower is faster. Si216
has the Γ point only, where both codes use real wavefunctions. For Fe54, Quantum ESPRESSO uses
its local Thomas–Fermi screening, the only one of the mixings tried that converged.*

### Times

The runs were made in November 2026. Since then the defaults of the mixing with spin have
changed, so Fe54 may now need another number of steps.

The table lists the time of a run in seconds, the number of self-consistent steps, the time of a
step, and the difference of the free energy from that of MDAPY on the H100.

| Case | Run | Steps | Time (s) | Per step (s) | ΔE (meV/atom) |
|---|---|---:|---:|---:|---:|
| Si64 | Quantum ESPRESSO 7.2, 128 cores | 13 | 44.6 | 3.43 | -0.001 |
| Si64 | Quantum ESPRESSO 7.6, A100 | 13 | 20.6 | 1.58 | 0.000 |
| Si64 | MDAPY, A100 | 9 | 11.8 | 1.31 | 0.000 |
| Si64 | Quantum ESPRESSO 7.6, H100 | 13 | 14.3 | 1.10 | 0.000 |
| Si64 | MDAPY, H100 | 9 | 7.9 | 0.87 | 0.000 |
| Si64 | MDAPY, GH200 | 9 | 6.5 | 0.73 | 0.000 |
| Si216 | Quantum ESPRESSO 7.2, 128 cores | 18 | 103.5 | 5.75 | -0.001 |
| Si216 | Quantum ESPRESSO 7.6, A100 | 18 | 17.7 | 0.98 | 0.000 |
| Si216 | MDAPY, A100 | 12 | 11.1 | 0.93 | 0.000 |
| Si216 | Quantum ESPRESSO 7.6, H100 | 18 | 10.7 | 0.59 | 0.000 |
| Si216 | MDAPY, H100 | 12 | 8.2 | 0.68 | 0.000 |
| Si216 | MDAPY, GH200 | 12 | 6.5 | 0.54 | 0.000 |
| W54 | Quantum ESPRESSO 7.2, 128 cores | 34 | 833.2 | 24.51 | -0.003 |
| W54 | Quantum ESPRESSO 7.6, A100 | 34 | 254.0 | 7.47 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, local-TF 0.3, A100 | 12 | 99.8 | 8.31 | 0.000 |
| W54 | MDAPY, A100 | 10 | 72.7 | 7.27 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, H100 | 34 | 170.5 | 5.02 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, local-TF 0.3, H100 | 12 | 66.4 | 5.53 | 0.000 |
| W54 | MDAPY, H100 | 10 | 38.6 | 3.86 | 0.000 |
| W54 | MDAPY, GH200 | 10 | 32.2 | 3.22 | 0.000 |
| Fe54 | Quantum ESPRESSO 7.2, 128 cores | 30 | 867.5 | 28.92 | +0.220 |
| Fe54 | Quantum ESPRESSO 7.6, A100 | 31 | 376.4 | 12.14 | +0.112 |
| Fe54 | MDAPY, A100 | 31 | 254.2 | 8.20 | 0.000 |
| Fe54 | Quantum ESPRESSO 7.6, H100 | 31 | 288.8 | 9.32 | +0.112 |
| Fe54 | MDAPY, H100 | 31 | 138.0 | 4.45 | 0.000 |
| Fe54 | MDAPY, GH200 | 31 | 120.9 | 3.90 | 0.000 |

### What they show

- **On the same GPU**, MDAPY reaches the ground state 1.3 to 2.1 times as fast as Quantum
  ESPRESSO 7.6. This compares with the faster of the mixings of `pw.x` tried here:

    | Case | A100 | H100 |
    |---|---:|---:|
    | Si64 | 1.8 | 1.8 |
    | Si216 | 1.6 | 1.3 |
    | W54 | 1.4 | 1.7 |
    | Fe54 | 1.5 | 2.1 |

    For W54 the figure shows `pw.x` with its default mixing, where MDAPY is 3.5 times as fast on
    the A100 and 4.4 times on the H100.
- **A single step** of `pw.x` with its default mixing takes 0.9 to 1.3 times as long as one of
  MDAPY for silicon and tungsten. For W54 with `local-TF` it takes 1.1 times as long on the A100
  and 1.4 times on the H100, and for the PAW iron with spin 1.5 and 2.1 times.
- **The number of steps** is smaller in MDAPY for three of the four cases. MDAPY needs 9 steps for
  Si64 and `pw.x` 13, and for Si216 12 and 18. For W54 MDAPY needs 10 steps, and `pw.x` 34 with its
  defaults or 12 with `mixing_mode = 'local-TF'` and `mixing_beta = 0.3`. For Fe54 both need 31
  steps on the GPU, but `pw.x` only with its local Thomas–Fermi screening: its default mixing
  (`'plain'`, without a screening) diverges with a factor of 0.7, and with 0.3 it has not converged
  after 100 steps. MDAPY mixes the densities by Pulay's method in the metric of Kresse and
  Furthmüller, with Kerker's preconditioner.
- **Against a node of processors**, where 128 cores run Quantum ESPRESSO 7.2, MDAPY is 3.4 to 11
  times as fast on one A100, and 6 to 22 times on one H100.
- **Between the GPUs**, MDAPY runs 1.4 to 1.9 times as fast on the H100 as on the A100, and 1.1
  to 1.3 times as fast on the GH200 as on the H100.
- **The energies** agree with Quantum ESPRESSO 7.6 to 1e-3 meV per atom for silicon and
  tungsten, also at Γ, where both use real wavefunctions. For iron they differ by 0.11 meV per
  atom. The reason is a constant in the correlation of PBE with spin: Quantum ESPRESSO uses
  0.031091 for γ, where PBE has (1 − ln 2)/π². This moves its energy by 4e-6 Ha per atom of
  iron. The [tests](../dft/verification.md#the-calculator-against-quantum-espresso) take this
  difference into account, and the two codes then agree to 1e-7 Ha.
- **Other versions and constants**: for this PAW iron, Quantum ESPRESSO 7.2 differs from 7.6 by
  another 0.1 meV per atom. With `"pbe"`, which uses the constants of libxc, the energies of
  MDAPY would move by 0.01 to 0.25 meV per atom.

## On several GPUs

With the parameter `comm`, several processes compute one configuration, each on a GPU of its own
([Many GPUs](../dft/gpus.md#many-gpus)). They share the pairs of spin and k-point. These times
are from a node of four NVIDIA Tesla V100-PCIE-32GB, where the processes were started by the
`mpiexec` of MPICH 5.0.2 from PyPI:

| Case | Pairs of spin and k-point | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) | Speedup on 4 |
|---|---:|---:|---:|---:|---:|
| W54 | 8 | 155.3 | 81.4 | 43.8 | 3.5 |
| Fe54 | 16 | 548.8 | 295.8 | 171.4 | 3.2 |

The energies are the same to the last digit printed, 1e-6 eV. The speed-up is below the number
of GPUs because every process does some of the work in full: the density on the grid, the mixing
and, for PAW, the one-center terms of every atom.

### Band groups

At Γ, a cell without spin has a single pair of spin and k-point, so its processes form a band group
and share the plane waves of its bands. The tables below are for silicon in the diamond structure,
with every atom moved at random along each axis, with a standard deviation of 0.02 Å, and the
norm-conserving pseudopotential of PseudoDojo 0.4 at 300 eV. Each run computes the energy and the
forces, starting from the density of the free atoms. The memory is the most that the arrays of the
run used on the GPU of the first process.

On the node of four NVIDIA Tesla V100-PCIE-32GB, with Open MPI 5.0.3:

| Atoms | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) | Memory on each GPU (GiB), 1 / 2 / 4 |
|---:|---:|---:|---:|---|
| 216 | 12.8 | 8.8 | 7.5 | 5.6 / 4.1 / 2.9 |
| 512 | 80.3 | 48.9 | 34.9 | 26.7 / 17.0 / 11.4 |

On the two NVIDIA GH200 144G HBM3e of a Grace node, with Open MPI of conda-forge:

| Atoms | 1 GPU (s) | 2 GPUs (s) | Memory on each GPU (GiB), 1 / 2 |
|---:|---:|---:|---|
| 216 | 3.0 | 2.6 | 5.6 / 4.1 |
| 512 | 15.2 | 10.3 | 26.4 / 16.7 |
| 1000 | 131.8 | 78.2 | 96.2 / 57.9 |

The energies are the same to the last digit printed.

In these runs the GPUs pass the data of the group to each other directly. When the data goes
through the processors instead, two V100 take 68.9 s and four take 56.0 s for 512 atoms, and two
GH200 take 139.3 s for 1000 atoms.

A second GPU helps little for 216 atoms, because some of the work is not shared: the density on
the grid, the mixing, and the small eigenproblems of the eigensolver, which the first process
solves for all.

## Memory

This section shows how much GPU memory the DFT needs for cells like those of a training set:

- fcc aluminum at 600 eV and a kspacing of 0.15 1/Å;
- bcc iron with spin (3 μB per atom) at 900 eV and a kspacing of 0.2 1/Å.

Both use Marzari–Vanderbilt smearing of 0.25 eV and the norm-conserving pseudopotentials of
PseudoDojo 0.4. In every cell each atom is displaced by 0.05 Å and the box is strained by up to
1 %, so that only time reversal reduces the k-points.

The table has two measures of memory. "In use" is the peak of the arrays of the DFT, which is
the high-water mark of its memory pool. "On the GPU" is the peak of all memory in use on the
device, including the CUDA context and the libraries, polled every 0.2 s.

The first table was measured on the GH200 with the libraries of the vendor
(`kernels="vendor"`). Each row is the second of three cells computed one after another with one
calculator, except Fe54, which is the only cell of its process:

| Cell | k-points × spins | Bands | Grid | In use (GiB) | On the GPU (GiB) | Time (s) |
|---|---|---:|---|---:|---:|---:|
| Al4 | 666 × 1 | 10 | 36 × 36 × 36 | 0.4 | 4.4 | 4.6 |
| Al32 | 112 × 1 | 58 | 72 × 72 × 64 | 2.4 | 3.5 | 31.7 |
| Al32, mixed precision | 112 × 1 | 58 | 72 × 72 × 64 | 2.6 | 3.8 | 30.6 |
| Al108, Γ | 1 × 1 | 195 | 96 × 100 × 100 | 2.6 | 3.6 | 2.4 |
| Al108 | 36 × 1 | 195 | 96 × 100 × 100 | 10.3 | 11.4 | 92.4 |
| Fe16 | 112 × 2 | 154 | 60 × 60 × 60 | 6.4 | 7.8 | 87.6 |
| Fe16, mixed precision | 112 × 2 | 154 | 60 × 60 × 60 | 6.8 | 8.5 | 80.8 |
| Fe54 | 36 × 2 | 519 | 90 × 90 × 90 | 25.0 | 26.8 | 254.2 |

The next table is for several cells at the same time, from threads of one process. Each thread
has a calculator of its own:

| Cells at once | GPU | In use (GiB) | On the GPU (GiB) |
|---|---|---:|---:|
| 2 Al32 | GH200 | 4.8 | 6.4 |
| 4 Al32 | GH200 | 9.7 | 13.7 |
| 8 Al32 | GH200 | 19.2 | 23.7 |
| 2 Al108 | GH200 | 20.4 | 22.0 |
| 4 Al108 | GH200 | 40.6 | 44.2 |
| 8 Al32 | V100 of 32 GB | 19.2 | 20.3 |
| 16 Al32, 8 of them out of memory | V100 of 32 GB | 31.2 | 31.7 |

- **The bands** of every k-point and spin take most of the memory of a cell with many k-points:
  about 6.2 GiB of the 10.3 of Al108, and 21 of the 25 of Fe54. At Γ, Al108 has one k-point and
  real bands on half the plane waves, and needs a quarter of the memory of Al108 on its mesh.
- **The CUDA context and the libraries of the vendor** take the rest of the memory on the GPU.
  The context takes about 0.55 GiB on the GH200 and 0.3 GiB on the V100. Each host thread that
  solves k-points also needs one handle of cuSOLVER (0.28 GiB on the GH200, 0.04 on the V100) and
  two of cuBLAS (0.06 GiB each on the GH200, 0.008 on the V100). Al4 uses eight such threads, so
  it needs 3.4 GiB for libraries and only 0.4 GiB for arrays.
- **Mixed precision** needs 5 to 10 % more memory than double precision.
- **Several cells at once** need the sum of their memory. Eight Al32 fit on a V100 of 32 GB.
  Sixteen need 38 GiB of arrays, and eight of them ran out of memory. Sixteen Al4 need 6.2 GiB
  of arrays and 13.8 GiB on a V100.
- **After a run**, the pool keeps the memory that its steps used and returns the rest to the
  device. After eight Al32 at once it keeps 2.4 GiB, and when an Al108 at Γ follows in the same
  process, 3.5 GiB are in use on the GPU.
- **Fe54** at a kspacing of 0.2 1/Å needs 25 GiB, of which 21 GiB are its bands: 72 pairs of
  k-point and spin with 519 bands each. This is more than a GPU of 12 GB has, however the memory
  is managed. Two smaller calculations of Fe54 fit on such a GPU, an RTX A2000, with MDAPY's own
  kernels. On a mesh of 2 × 2 × 2 (8 k-points) it needs 8.6 GiB of arrays, 9.4 GiB in its pool.
  The perfect crystal, whose symmetry reduces the k-points of 0.2 1/Å to 10, needs 9.8 GiB of
  arrays, 10.5 GiB in its pool.

## How it was measured

This section is about the comparison with Quantum ESPRESSO.

- **Cells**: perfect crystals of 2 × 2 × 2 and 3 × 3 × 3 cubic cells of silicon (a = 5.431 Å), and
  3 × 3 × 3 cells of bcc tungsten (3.17 Å) and bcc iron (2.83 Å). Every fractional coordinate is
  moved at random, with a standard deviation of 0.003 (seed 0), so that neither code finds a
  symmetry beyond time reversal.
- **Convergence**: MDAPY stops when the energy changes by less than 1e-6 eV and the Hartree
  energy of the change of the density is below 1e-7 Ha. `pw.x` stops when its estimated error of
  the energy is below 1e-8 Ry.
- **Mixing**: MDAPY uses the defaults that it had at the time: 0.7 of the residual, Kerker's
  preconditioner of 1.5 1/Å, and 1.6 of the residual of the magnetization. Without spin the
  [defaults](../dft/dft.md#parameters) are the same today. With spin they are now 0.4 of the
  residual of the density and 1.0 of that of the magnetization. `pw.x` uses its default, 0.7 of
  the residual, and for Fe54 0.3 with `mixing_mode = 'local-TF'`.
- **Si216**: `pw.x` runs with `K_POINTS gamma`, which selects its real wavefunctions. With complex
  ones it took 39.7 s on the A100, 23.0 s on the H100 and 240 s on the processors. The bands of
  MDAPY are real at Γ by default.
- **Time**: for MDAPY it is the time of the whole self-consistent calculation, from reading the
  pseudopotentials to the forces and the stress. For `pw.x` it is the wall time.
- **Versions of Quantum ESPRESSO**: 7.6 runs on the GPUs and 7.2 on the processors. The GPU build
  needs the NVIDIA HPC SDK and was made for this comparison, while 7.2 is the build of the
  cluster, tuned for its processors.

## Running it

The script of the comparison is `benchmarks/dft_performance.py` in the source repository. It
downloads the pseudopotentials, writes the inputs of `pw.x`, runs MDAPY, reads the outputs of
`pw.x` and draws the figure:

```bash
python benchmarks/dft_performance.py prepare perf
python benchmarks/dft_performance.py mdapy perf Fe54 a100      # one case on the GPU
cd perf/qe && mpirun -np 1 pw.x -in Fe54-tf.in > Fe54-tf-a100.out && cd ../..
python benchmarks/dft_performance.py qe perf Fe54 perf/qe/Fe54-tf-a100.out qe-a100
python benchmarks/dft_performance.py report perf
python benchmarks/dft_performance.py figure perf dft.png "qe-a100=QE, A100" "a100=MDAPY, A100"
```

To run MDAPY on several GPUs, start one process for each:

```bash
mpiexec -n 4 python benchmarks/dft_performance.py mdapy perf Fe54 v100-x4 --mpi
```

The band groups are measured by `benchmarks/dft_band_groups.py`. Its first argument is the number
of cubic cells of 8 atoms along each side, and each run prints one line of JSON:

```bash
mpirun -np 2 python benchmarks/dft_band_groups.py 4 pseudo  # Si512 on two GPUs
```

The memory is measured by `benchmarks/dft_memory.py`. It needs a folder with the PseudoDojo files
`Al.upf` and `Fe.upf`:

```bash
python benchmarks/dft_memory.py pseudo memory.jsonl alone Al4,Al32,Al108_gamma,Al108,Fe16 3
python benchmarks/dft_memory.py pseudo memory.jsonl together Al32 8
python benchmarks/dft_memory.py pseudo memory.jsonl after Al32 8 Al108_gamma
python benchmarks/dft_memory.py report memory.jsonl
```
