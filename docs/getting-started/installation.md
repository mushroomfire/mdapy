# Installation

MDAPY needs Python 3.11 or newer. On a Mac it also needs macOS 14 or newer. One command
installs everything that runs on the CPU. For the calculations on a GPU you install one
more package, described [below](#on-a-gpu).

## Install MDAPY { #the-core }

```bash
pip install mdapy
```

To check the installation, print what MDAPY finds on your machine:

```bash
python -c "import mdapy; mdapy.show_versions()"
```

Nothing has to be compiled on the systems that MDAPY supports officially: Linux on x86-64
and ARM, macOS on Apple silicon, and Windows on x86-64. On other systems, `pip` builds
MDAPY from its source archive, which needs [a compiler and CMake](#what-a-build-needs).
MDAPY should also work there, for example on a Mac with an Intel processor, but it is not
tested on them.

`pip` also installs the five packages that MDAPY requires. Each is loaded when it is first
used, so `import mdapy` stays quick:

| Package | Version | Used for |
|---|---|---|
| NumPy | 2.3.5 or newer | the arrays of every result |
| polars | 2 or newer | the table of the atoms of a `System` |
| matplotlib | 3.10.7 or newer | the [plots](../analysis/visualization/plots.md) and the legends of [pictures](../analysis/visualization/rendering.md) |
| spglib | 2.5 or newer | the [space group](../analysis/space-group.md); fewer computations for phonons and elastic constants; the k-points of the [DFT](../dft/dft.md) reduced by symmetry |
| seekpath | 2.2 or newer | `band_structure("auto")`, the standard path of any crystal |

## What else you may need

Most users need nothing more. The rest depends on what you want to do:

| You want to | Install |
|---|---|
| run potentials, molecular dynamics or the DFT on an NVIDIA GPU | [`pip install "mdapy[cuda12]"`](#on-a-gpu) |
| run them on an AMD GPU | [`pip install "mdapy[rocm6]"`](#potentials-dynamics-and-dft-on-an-amd-gpu) |
| exchange structures with ASE, freud, pymatgen or OVITO, or use the potentials of LAMMPS | [the other program](#exchange-with-other-programs) |
| use a model written in PyTorch as a potential | [`pip install "mdapy[torch]"`](../simulation/potentials/torch.md) |
| make movies, or run on many processes | [FFmpeg or mpi4py](#special-tools) |
| build MDAPY from source | [a C++ compiler and CMake](#what-a-build-needs), and for the GPU part the CUDA toolkit or ROCm |

## On a GPU

Potentials, molecular dynamics and the DFT run on NVIDIA and AMD GPUs. On a Mac,
potentials and dynamics run on the CPU, and the DFT cannot be used. Pictures can be traced
on the GPU of all three systems, macOS, Windows and Linux.

### Potentials, dynamics and DFT on an NVIDIA GPU

[Potentials and molecular dynamics on the GPU](../simulation/gpu.md) and the [plane-wave
DFT](../dft/dft.md) need the GPU part of MDAPY. For NVIDIA GPUs it is a package of its
own, `mdapy-cuda12`, which `pip` installs together with MDAPY, both of the same version:

```bash
pip install "mdapy[cuda12]"
python -c "import mdapy; mdapy.show_versions()"  # the row "GPU part" names it and the GPU
```

You need:

- a GPU from the V100 on (compute capability 7.0), such as a V100, T4, A100, L40, H100,
  GH200 or B200, or a card of the RTX 20, 30, 40 and 50 series;
- a driver that supports CUDA 12;
- Windows on x86-64, or Linux on x86-64 or ARM (aarch64, as on the GH200).

You do not need the CUDA toolkit, because the package contains the CUDA runtime. On other
machines, such as Jetson boards, build the GPU part [from
source](#the-gpu-part-from-source).

### Potentials, dynamics and DFT on an AMD GPU

On an AMD GPU the same calculations run through HIP, a part of
[ROCm](https://rocm.docs.amd.com) 6. The GPU part is then the package `mdapy-rocm6`:

```bash
pip install "mdapy[rocm6]"
python -c "import mdapy; mdapy.show_versions()"  # the row "GPU part" names it and the GPU
```

You need:

- a GPU of the Instinct MI200 or MI300 series (gfx90a and gfx942);
- Linux on x86-64;
- ROCm 6 on the machine, whose HIP runtime the package uses. On a cluster,
  `module load rocm` usually provides it.

For other GPUs, build the GPU part [from source](#the-gpu-part-from-source). In your
scripts the device is still called `"cuda"`: `device="cuda"` means the GPU, whoever made
it. MDAPY is tested on the Instinct MI250X with ROCm 6.3.4.

### Pictures on the GPU

[Pictures](../analysis/visualization/rendering.md#on-the-gpu) can also be traced on the
GPU, and this does not need the packages above:

- **macOS and Windows:** it works in every installation, through Metal on macOS and
  Direct3D 12 on Windows.
- **Linux:** the built packages use Vulkan. When you build MDAPY yourself, install
  Vulkan's headers first: the package is `libvulkan-dev` on Debian and Ubuntu, and
  `vulkan-headers` on Fedora and RHEL. The Vulkan loader, `libvulkan.so.1`, and the driver
  come with the graphics drivers, and MDAPY opens the loader only when you ask for a
  picture on the GPU.

Without a GPU, or in a build without the headers on Linux, pictures are traced on the CPU.

### NVIDIA's libraries for the DFT

You can skip this section unless you want `DFT(kernels="vendor")`. By default the DFT
computes with MDAPY's own kernels and needs no other library. With `kernels="vendor"` it
uses the libraries cuBLAS, cuFFT and cuSOLVER of CUDA 12 instead. There are two reasons to
do so: to compare the two, or to compute on an FFT grid that you give yourself and whose
sizes are not products of 2, 3, 5 and 7. `mdapy-cuda12` does not contain these libraries.
The extra `cuda12-vendor` installs them together with it.

```bash
pip install "mdapy[cuda12-vendor]"
```

- **What it installs:** `mdapy-cuda12`, then `nvidia-cublas-cu12`, `nvidia-cufft-cu12` and
  `nvidia-cusolver-cu12`, and the packages that they depend on, such as
  `nvidia-cusparse-cu12` and `nvidia-nvjitlink-cu12` for cuSOLVER. It works on Windows
  x86-64 and on Linux x86-64 and ARM.
- **Size:** the libraries are large, about 1.6 GB to download and 2.3 GB installed. They
  are NVIDIA's own packages on PyPI. A PyTorch built for CUDA 12 installs the same ones,
  and beside it the DFT needs nothing more.
- **Where MDAPY looks for them:** first in the folder `nvidia` of the Python environment,
  where `pip` puts them, then where the system finds libraries (`LD_LIBRARY_PATH` and the
  system folders). They are loaded when they are first asked for. If they are missing,
  `DFT(kernels="vendor")` raises an error that names the command above.

On an AMD GPU, `kernels="vendor"` needs no extra. It loads hipBLAS, hipFFT and hipSOLVER
from the ROCm of the machine, which it looks for in `LD_LIBRARY_PATH`, `$ROCM_PATH/lib`
and `/opt/rocm/lib`.

[Training](../mlip/training.md) and [MIRAP-X](../simulation/potentials/mirap.md#mirap-x)
need none of these libraries either. They use cuBLAS where they find it, but on a V100 this
saves only 1 to 3 % of the time, so it is not worth installing for speed. On AMD GPUs all
tiers of MIRAP use hipBLAS and rocBLAS of the ROCm of the machine, which are faster than
MDAPY's own matrix products.

## Exchange with other programs

To exchange data with another program, you need that program too:

| Package | Install | Used for |
|---|---|---|
| ASE | `pip install "mdapy[ase]"` | [`to_ase`, `from_ase`](../structures/interop/ase.md), and [calculators](../simulation/potentials/ase-calculators.md) shared between ASE and MDAPY |
| freud | `pip install "mdapy[freud]"` | [`to_freud`, `from_freud`](../structures/interop/freud.md) |
| pymatgen | `pip install "mdapy[pymatgen]"` | [`to_pymatgen`, `from_pymatgen`](../structures/interop/pymatgen.md) |
| OVITO | `pip install ovito` | [`to_ovito`, `from_ovito`](../structures/interop/ovito.md) |
| LAMMPS | its Python module, built with LAMMPS | the [LAMMPS calculator](../simulation/potentials/lammps.md), [molecular dynamics](../simulation/running.md) and [elastic constants from molecular dynamics](../properties/md-elastic.md) |

You can combine several extras in one command, such as
`pip install "mdapy[ase,pymatgen]"`. Two of the programs are not extras. OVITO warns when
its PyPI package is used in a conda environment, where conda's own package is preferred.
LAMMPS has to be built with the packages of styles that you need, and its Python module
comes with that build.

## Special tools

| Tool | Used for | Without it |
|---|---|---|
| [FFmpeg](https://ffmpeg.org), the program | [movies](../analysis/visualization/movies.md) made from pictures | you get the pictures, but no movie |
| [mpi4py](https://mpi4py.readthedocs.io), with the MPI of the machine | molecular dynamics on many processes, and the DFT on several GPUs | everything runs in one process |

mpi4py is not an extra either, because on a cluster it has to be built with the cluster's
own MPI, which knows the network.

## Building from source

You need this section only for a system without built packages, for special options, or
for the newest code. This command builds the source archive from PyPI instead of taking
the built package:

```bash
pip install --no-binary mdapy mdapy
```

If you have downloaded a source archive, run `pip install mdapy-*.tar.gz`. The newest code
comes directly from git:

```bash
pip install "git+https://github.com/mushroomfire/mdapy.git"
```

You can also clone the repository, which contains the tests and the documentation too:

```bash
git clone https://github.com/mushroomfire/mdapy.git
cd mdapy
pip install .
```

### What a build needs

| Needed | Version | How to get it |
|---|---|---|
| A C++ compiler | C++20: GCC 11 or newer, Clang, or MSVC of Visual Studio 2022 | Debian, Ubuntu: `sudo apt install g++`; Fedora, RHEL: `sudo dnf install gcc-c++`; macOS: `xcode-select --install`; Windows: Visual Studio with "Desktop development with C++" |
| CMake | 3.18 or newer | `pip install cmake`, or the package of your system |
| scikit-build-core, nanobind | 0.10 or newer, 2.4 or newer | `pip` fetches them for the build |
| NumPy, polars | 2.3.5 or newer, 2 or newer | `pip` installs them with MDAPY |

No OpenMP library and no other third-party code is needed.

### The GPU part from source

**For an NVIDIA GPU**, the build needs the CUDA toolkit (tested with CUDA 12.6, 12.9 and
13.5). The GPU part then becomes a module of MDAPY itself, `mdapy._cuda`, and is used even
if `mdapy-cuda12` is installed too:

```bash
pip install mdapy --no-binary mdapy -Ccmake.define.MDAPY_CUDA=ON
```

- The GPU part is compiled for the GPU of the machine. For other GPUs, such as those of a
  cluster, add for example `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;86;90"`.
- The DFT is built only if you also add `-Ccmake.define.MDAPY_DFT=ON`. It becomes the
  module `mdapy._dft`, and its build needs the headers of cuBLAS, cuFFT and cuSOLVER from
  the toolkit.
- `DFT(kernels="vendor")` loads these three libraries when it is first used, in the CUDA
  version of the build. It takes them from NVIDIA's packages if they are installed, then
  from the system, and then from the toolkit of the build. For CUDA 12 the packages are
  `pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12`.

**For an AMD GPU**, the package `mdapy-rocm6` is built from a clone of the repository.
`CMAKE_HIP_ARCHITECTURES` names the GPUs, here the Instinct MI200 series:

```bash
git clone https://github.com/mushroomfire/mdapy.git
pip install ./mdapy/rocm6 -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

The build needs CMake 3.21 or newer, the clang of ROCm (`HIPCXX`), hipCUB, rocPRIM and
rocThrust, and the headers of hipBLAS, hipFFT and hipSOLVER. Alternatively, the GPU part
can be built into MDAPY itself with `MDAPY_HIP`, and the DFT with `MDAPY_DFT`:

```bash
pip install mdapy --no-binary mdapy -Ccmake.define.MDAPY_HIP=ON -Ccmake.define.MDAPY_DFT=ON -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

### An old Linux

The built packages need glibc 2.27 or newer, like those of NumPy, so they run on Ubuntu
18.04, RHEL 8 and anything newer. `mdapy.show_versions()` or `ldd --version` prints the
glibc of your machine. The message `GLIBC_2.27 not found` means that a package was built
for a newer system than yours.

On an older system, `pip` finds no built package that fits. It then builds MDAPY and NumPy
from their source archives, which needs [the tools above](#what-a-build-needs). On a
cluster, a newer compiler usually comes from a module, such as `module load gcc`. In a
[conda](https://conda-forge.org) environment it is easier to install a compiler and the
required packages first, so that `pip` builds only MDAPY:

```bash
conda install -c conda-forge compilers numpy polars matplotlib spglib seekpath
pip install mdapy
```

### 64-bit atom indices

Atom indices, for example in neighbor lists, are 32-bit integers. They are enough for
2,147,483,647 atoms and need half the memory of 64-bit ones. For a larger system, build
MDAPY with 64-bit indices, in a clone of the repository:

```bash
pip install . -Ccmake.define.MDAPY_INDEX64=ON
```

`mdapy.index_dtype` tells which kind is installed:

```bash
python -c "import mdapy; print(mdapy.index_dtype)"   # int64
```

The table of a `System` has one row for each atom, and polars allows at most 4,294,967,295
rows by default. For more atoms, install the 64-bit runtime of polars too, which polars
then uses by itself:

```bash
pip install "polars[rt64]"
python -c "import polars; print(polars.get_index_type())"   # UInt64
```

## For development

To work on MDAPY itself, install a clone with `pip install -e ".[dev,docs]"`.
[Contributing](../about/contributing.md#development-setup) explains the extras, the
commands, and the programs that the tests compare with.
