# Units and conventions

MDAPY uses one system of units everywhere: for arguments, results, the columns of a system
and the files that MDAPY writes in its own format. When it reads a file of another program,
it converts the values from the units of that file, and it converts them back when it writes
one.

## Units

| Quantity | Unit |
|---|---|
| length | Å |
| energy | eV |
| time | ps |
| mass | amu |
| temperature | K |
| charge | e |
| velocity | Å/ps |
| force | eV/Å |
| stress, pressure | GPa |
| virial | eV |
| heat capacity, entropy | eV/K |
| force constants | eV/Å² |
| surface, interface and stacking-fault energies | J/m²; stacking-fault energies in plots mJ/m² |
| elastic moduli of 2D materials | N/m |
| thermal conductivity | W/(m K) |
| diffusion coefficient | Å²/ps |
| wave vector | 1/Å (phonons and band paths: in units of the reciprocal lattice vectors) |
| frequency of vibrations | THz |
| magnetic moment | Bohr magneton, μB |
| force on a magnetic moment | eV/μB |

The `metal` units of LAMMPS are the same for length, energy, time, mass, temperature, charge,
velocity and force. Stress and pressure differ, because LAMMPS uses bar. GPUMD uses fs and
Å/fs, and MDAPY converts its files when it reads and writes them.

[Cluster dynamics](../simulation/cluster-dynamics.md) and [object kinetic Monte
Carlo](../simulation/object-monte-carlo.md) are the exception for the time. They follow
radiation damage for up to years, so their times are in seconds and their doses in displacements
per atom (dpa).

## Types

The tables of parameters and results name exact types, and a name means the same on every
page:

| Written | Means |
|---|---|
| `float64`, `float32` | a real number of 64 or 32 bits |
| `int8`, `int32`, `int64`, `uint8`, `uint64` | an integer of that many bits |
| `(N, 3) float64` | an array of that shape and type |
| `mdapy.index_dtype` | atom indices: `int32`, or `int64` in MDAPY built with [64-bit atom indices](../getting-started/installation.md#64-bit-atom-indices) |
| indices | an array of atom indices, of any integer type |

You need not convert your arguments to these types. A Python `float` is a `float64`, a Python
`int` stands for the `int32` or `int64` that the parameter needs, and MDAPY converts lists and
arrays of other numeric types. MDAPY computes pictures in `float32`, so their options have
this type.

## Sign conventions

- **Stress** is positive under tension:
  \(\sigma_{\alpha\beta} = \frac{1}{V}\frac{\partial E}{\partial \varepsilon_{\alpha\beta}}\).
- **Pressure** is \(p = -\frac{1}{3}\operatorname{tr}\sigma\), so it is positive under
  compression.
- **The virial** is \(W = -V\sigma\) in eV, positive under compression, as in GPUMD.
- **Voigt order.** The six components of a symmetric tensor are in the order xx, yy, zz, yz,
  xz, xy.
- **Burgers vectors** follow the dislocation analysis of OVITO. Draw a counterclockwise
  circuit around the line, seen with the line pointing towards you, and add up its steps in
  the perfect crystal: the sum is the Burgers vector. It is the opposite of the one that
  Hirth and Lothe define (FS/RH). The structure builder uses the same convention when it
  inserts a dislocation.

## Conversion factors

All conversions in MDAPY use the constants of
[`mdapy.units`](api/utilities.md#mdapy.units), and you can use them too. To convert a value
from unit A to unit B, multiply it by the factor named `A_TO_B`:

```python
from mdapy import units

stress_ev_per_a3 = 0.01
stress_gpa = stress_ev_per_a3 * units.EV_PER_A3_TO_GPA  # 1.602 GPa
```

The elementary charge and the constants of Boltzmann, Planck and Avogadro have their exact
values of the SI of 2019. The atomic mass constant and the Bohr magneton have the values of
CODATA 2022.

## Environment variables

A few settings belong to the machine rather than to a script, such as the folder of the
pseudopotentials. You can set them once as environment variables. MDAPY reads these:

| Variable | Default | Meaning |
|---|---|---|
| `MDAPY_NUM_THREADS` | the logical CPUs that the process may use | the number of threads, a positive integer, read when MDAPY is imported ([Parallelism](../structures/parallelism.md#choosing-the-number-of-threads)) |
| `MDAPY_PSEUDO_DIR` | | the folder of the pseudopotentials for `DFT` ([A first calculation](../dft/first.md#get-pseudopotentials)) |
| `VASP_PP_PATH` | | the folder of the POTCARs, or the one that contains `potpaw_PBE` ([VASP calculator](../simulation/potentials/vasp.md#parameters)) |
| `MDAPY_VASP_COMMAND`, `ASE_VASP_COMMAND` | `vasp_std` | the command that runs VASP. MDAPY uses the first of the two that is set ([VASP calculator](../simulation/potentials/vasp.md#parameters)) |
| `MDAPY_MIRAP_KEEP` | `1` | the share of the intermediate values that MIRAP-X keeps in the memory of the GPU, from 0 to 1 ([MIRAP-X](../simulation/potentials/mirap.md#mirap-x)) |
| `MDAPY_MIRAP_BLAS` | `1` | `0` makes MIRAP-X use MDAPY's own matrix products instead of cuBLAS ([MIRAP-X](../simulation/potentials/mirap.md#mirap-x)) |
| `MDAPY_MIRAP_TF32` | `0` | `1` lets cuBLAS compute these products in the TF32 format, faster but less exact ([MIRAP-X](../simulation/potentials/mirap.md#mirap-x)) |
| `MDAPY_GPU_AWARE_MPI` | MDAPY asks Open MPI | `1` if the MPI library can send the memory of a GPU directly, `0` if not ([On many processes](../simulation/processes.md#sending-from-gpu-to-gpu)) |
| `MDAPY_GPU_RAY_TRACING` | | `0` draws pictures without the ray tracing units of the GPU, on Linux and Windows ([Rendering](../analysis/visualization/rendering.md#on-the-gpu)) |

For `DFT(..., kernels="vendor")` on an AMD GPU, MDAPY looks for the libraries of ROCm in
`LD_LIBRARY_PATH`, then in `$ROCM_PATH/lib` and in `/opt/rocm/lib`. On an NVIDIA GPU under
Windows, it looks in the packages of `mdapy[cuda12-vendor]` and then in `%CUDA_PATH%\bin`. The
installer of the CUDA toolkit sets `CUDA_PATH`.
