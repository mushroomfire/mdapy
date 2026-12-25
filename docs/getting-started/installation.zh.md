# 安装

MDAPY 需要 Python 3.11 或更新版本，在 macOS 上还需要 macOS 14 或更新版本。除此之外还需要什么取决于用途，从只用核心到在 GPU 上使用全部功能：

| 层级 | 内容 | 安装方式 |
|---|---|---|
| 核心 | NumPy、polars、matplotlib、spglib 和 seekpath：CPU 上的全部功能 | `pip install mdapy` |
| 在 GPU 上 | MDAPY 的 GPU 部分（含 DFT）；NVIDIA 的库仅在将 DFT 与它们做对比时需要 | `pip install "mdapy[cuda12]"`、`pip install "mdapy[cuda12-vendor]"`，AMD GPU 上为 `pip install "mdapy[rocm6]"` |
| 与其他程序交换数据 | ASE、OVITO、freud、pymatgen、LAMMPS（使用这些程序的用户本身就已安装） | 按需安装 |
| 专用工具 | 制作视频用的 FFmpeg，多进程用的 mpi4py | 按需安装 |
| 构建 | C++ 编译器和 CMake；GPU 部分还需要 CUDA 工具包或 ROCm | 仅从源码构建时需要 |

## 核心 { #the-core }

```bash
pip install mdapy
```

PyPI 上提供了适用于 Linux（x86-64 和 ARM）、macOS（Apple 芯片）和 Windows（x86-64）的预编译包，因此无需编译任何东西。在其他系统上，`pip` 从源码包构建 MDAPY，这需要[下文列出的工具](#what-a-build-needs)。上述系统是官方支持的系统。在其他系统上（例如 Intel CPU 上的 macOS），从源码构建的 MDAPY 应该也能工作，但没有为它们构建软件包，也没有在这些系统上运行测试。

pip 会随 MDAPY 一起安装它依赖的五个包：

| 包 | 版本 | 用途 |
|---|---|---|
| NumPy | 2.3.1 或更新 | 所有结果的数组 |
| polars | 2 或更新 | `System` 的原子表 |
| matplotlib | 3.10.7 或更新 | [绘图](../analysis/visualization/plots.md)和[渲染图片](../analysis/visualization/rendering.md)的图例 |
| spglib | 2.5 或更新 | [空间群](../analysis/space-group.md)；用更少的计算得到声子和弹性常数；按对称性约化 [DFT](../dft/dft.md) 的 k 点 |
| seekpath | 2.2 或更新 | `band_structure("auto")`，任意晶体的标准路径 |

每个包都在首次使用时才加载，所以 `import mdapy` 仍然很快。

## 在 GPU 上 { #on-a-gpu }

### 在 GPU 上绘制图片 { #pictures-on-the-gpu }

[图片](../analysis/visualization/rendering.md#on-the-gpu)的光线追踪可以在 GPU 上进行：macOS 上用 Metal，Windows 上用 Direct3D 12，任何构建版本都支持；Linux 上用 Vulkan，前提是构建时能找到 Vulkan 的头文件：请在安装 MDAPY 之前安装它们，在 Debian 和 Ubuntu 上是 `libvulkan-dev`，在 Fedora 和 RHEL 上是 `vulkan-headers`。只有在 GPU 上绘制图片时，MDAPY 才打开 Vulkan 加载器 `libvulkan.so.1`；加载器和驱动随显卡驱动一起提供。如果没有头文件，或没有 GPU，图片就在 CPU 上绘制。

### NVIDIA GPU 上的势函数、动力学和 DFT { #potentials-dynamics-and-dft-on-an-nvidia-gpu }

[GPU 上的势函数和分子动力学](../simulation/gpu.md)以及[平面波 DFT](../dft/dft.md) 需要 MDAPY 的 GPU 部分。在 NVIDIA GPU 上它是 `mdapy-cuda12` 包，pip 会随相应版本的 MDAPY 一起安装：

```bash
pip install "mdapy[cuda12]"
python -c "import mdapy; mdapy.show_versions()"  # “GPU part” 一行给出它的名称和 GPU
```

它用 CUDA 12 构建，适用于 x86-64 的 Windows，以及 x86-64 和 ARM（aarch64，如 GH200）的 Linux。它可在 V100 及之后的 NVIDIA GPU 上运行（计算能力 7.0：V100、T4、A100、RTX 20、30、40 和 50 系列、L40、H100、GH200、B200），需要支持 CUDA 12 的驱动。CUDA 运行时已链接在其中，因此机器上不需要安装 CUDA 工具包。DFT 使用 MDAPY 自己的计算内核进行计算；NVIDIA 的库仅在与之对比时才需要，见[下文](#nvidias-libraries-for-the-dft)。

在没有这种软件包的地方（例如 Jetson 开发板），MDAPY 需要借助 CUDA 工具包从源码构建（已用 CUDA 12.6、12.9 和 13.5 测试），这样 GPU 部分会作为模块 `mdapy._cuda` 放在 MDAPY 内部：

```bash
pip install mdapy --no-binary mdapy -Ccmake.define.MDAPY_CUDA=ON
```

它针对本机的 GPU 编译；`-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;86;90"` 则针对其他 GPU 编译，例如集群上的 GPU。内置于 MDAPY 的 GPU 部分优先于已安装的 `mdapy-cuda12`。`-Ccmake.define.MDAPY_DFT=ON` 把 DFT 也构建进 MDAPY，即模块 `mdapy._dft`，使用工具包中 cuBLAS、cuFFT 和 cuSOLVER 的头文件；这种情况下 `kernels="vendor"` 会在首次使用时从 NVIDIA 的软件包（`pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12`）或系统中加载这些库。

### DFT 使用的 NVIDIA 库 { #nvidias-libraries-for-the-dft }

GPU 部分（即 `mdapy-cuda12` 包）中的[平面波 DFT](../dft/dft.md) 使用 MDAPY 自己的计算内核进行计算。设置 `DFT(kernels="vendor")` 后则改用 NVIDIA 的 cuBLAS、cuFFT 和 cuSOLVER，这些 CUDA 12 的库不包含在该软件包中；可用于两者对比，或用于尺寸不是 2、3、5、7 乘积的给定网格的 FFT。可选依赖 `cuda12-vendor` 会将它们与 GPU 部分一起安装：

| 可选依赖 | 安装内容 | 适用于 |
|---|---|---|
| `cuda12-vendor` | 与可选依赖 `cuda12` 一样安装 `mdapy-cuda12`，并安装 `nvidia-cublas-cu12`、`nvidia-cufft-cu12` 和 `nvidia-cusolver-cu12`，以及它们依赖的包，例如 cuSOLVER 依赖的 `nvidia-cusparse-cu12` 和 `nvidia-nvjitlink-cu12` | NVIDIA GPU 上的 `DFT(kernels="vendor")`，支持 Windows x86-64 以及 Linux x86-64 和 ARM |

```bash
pip install "mdapy[cuda12-vendor]"
```

这些是 NVIDIA 在 PyPI 上发布的官方包，即 NVIDIA 发布的 CUDA 库，为 CUDA 12 构建的 PyTorch 也会安装它们：在已装有这类 PyTorch 的环境中，DFT 不需要再安装任何东西。它们体积很大，下载约 1.6 GB，安装后约 2.3 GB。只有 `DFT(kernels="vendor")` 需要它们；默认使用 MDAPY 计算内核的 DFT，以及 GPU 上的势函数和分子动力学，没有它们也能运行。GPU 部分在首次需要时加载它们，优先从 pip 安装它们的环境目录 `nvidia` 中查找，否则按系统的查找方式（`LD_LIBRARY_PATH`、系统目录）查找。如果找不到，`DFT(kernels="vendor")` 会抛出错误，错误信息中给出上面的命令。

### AMD GPU 上的势函数、动力学和 DFT { #potentials-dynamics-and-dft-on-an-amd-gpu }

在 AMD GPU 上，同样的计算内核通过 [ROCm](https://rocm.docs.amd.com) 6 的 HIP 运行，位于 `mdapy-rocm6` 包中，pip 会随相应版本的 MDAPY 一起安装：

```bash
pip install "mdapy[rocm6]"
python -c "import mdapy; mdapy.show_versions()"  # “GPU part” 一行给出它的名称和 GPU
```

它为 x86-64 的 Linux 以及 Instinct MI200 和 MI300 系列（gfx90a 和 gfx942）构建，包含势函数、分子动力学和平面波 DFT。它使用机器上 ROCm 6 的 HIP 运行时，在集群上可以通过 `module load rocm` 获得。与 NVIDIA GPU 不同，`DFT(kernels="vendor")` 不需要额外的可选依赖：它会在首次需要时从 `LD_LIBRARY_PATH`、`$ROCM_PATH/lib` 或 `/opt/rocm/lib` 加载同一个 ROCm 的 hipBLAS、hipFFT 和 hipSOLVER。

对于其他 GPU，或使用修改过的源码时，需要在机器上从 MDAPY 仓库的克隆中构建该软件包，目标 GPU 由 `CMAKE_HIP_ARCHITECTURES` 指定（这里是 Instinct MI200 系列）：

```bash
git clone https://github.com/mushroomfire/mdapy.git
pip install ./mdapy/rocm6 -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

构建需要 CMake 3.21 或更新版本、ROCm 的 clang（`HIPCXX`）、hipCUB、rocPRIM 和 rocThrust，以及 hipBLAS、hipFFT 和 hipSOLVER 的头文件。设备名称不变：无论 GPU 由哪家厂商制造，`device="cuda"` 都表示 GPU。它已在 Instinct MI250X 上用 ROCm 6.3.4 测试过。

GPU 部分也可以不单独成包，而是通过 `-Ccmake.define.MDAPY_HIP=ON` 构建进 MDAPY 本身，DFT 再加上 `-Ccmake.define.MDAPY_DFT=ON`：

```bash
pip install mdapy --no-binary mdapy -Ccmake.define.MDAPY_HIP=ON -Ccmake.define.MDAPY_DFT=ON -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

## 与其他程序交换数据 { #exchange-with-other-programs }

与其他程序交换数据需要安装这些程序，而需要交换数据的人本来就装有它们：

| 包 | 安装方式 | 用途 |
|---|---|---|
| ASE | `pip install "mdapy[ase]"` | [`to_ase`、`from_ase`](../structures/interop/ase.md)，以及 ASE 与 MDAPY 之间的[计算器](../simulation/potentials/ase-calculators.md) |
| freud | `pip install "mdapy[freud]"` | [`to_freud`、`from_freud`](../structures/interop/freud.md) |
| pymatgen | `pip install "mdapy[pymatgen]"` | [`to_pymatgen`、`from_pymatgen`](../structures/interop/pymatgen.md) |
| OVITO | `pip install ovito` | [`to_ovito`、`from_ovito`](../structures/interop/ovito.md) |
| LAMMPS | 它的 Python 模块，随 LAMMPS 一起构建 | [LAMMPS 计算器](../simulation/potentials/lammps.md)、[分子动力学](../simulation/running.md)和[由分子动力学计算弹性常数](../properties/md-elastic.md) |

可选依赖可以组合，例如 `pip install "mdapy[ase,pymatgen]"`。OVITO 在 PyPI 上的包在 conda 环境中会发出警告（在那里优先使用 conda 版本），所以它不作为可选依赖；LAMMPS 也不是，它的 Python 模块随 LAMMPS 的构建版本提供，而每个用户构建时包含的样式包各不相同。

## 专用工具 { #special-tools }

| 工具 | 用途 | 没有它时 |
|---|---|---|
| [FFmpeg](https://ffmpeg.org) 程序 | 由图片制作[视频](../analysis/visualization/movies.md) | 只能得到图片 |
| [mpi4py](https://mpi4py.readthedocs.io)，搭配机器上的 MPI | 多进程分子动力学，多 GPU 上的 DFT | 全部在一个进程中运行 |

mpi4py 不作为可选依赖：在集群上它必须用集群自己的 MPI 构建，因为后者了解集群的网络。

## 从源码构建 { #building-from-source }

不使用预编译包，而是构建 PyPI 上的源码包：

```bash
pip install --no-binary mdapy mdapy
```

或者构建下载好的源码包 `pip install mdapy-*.tar.gz`。要获取最新代码，可直接从 git 安装：

```bash
pip install "git+https://github.com/mushroomfire/mdapy.git"
```

也可以从仓库克隆安装，克隆中还包含测试和文档：

```bash
git clone https://github.com/mushroomfire/mdapy.git
cd mdapy
pip install .
```

### 构建所需条件 { #what-a-build-needs }

从源码包或 git 安装会编译 MDAPY，这需要：

| 所需工具 | 版本 | 获取方式 |
|---|---|---|
| C++ 编译器 | C++17：GCC、Clang 或 MSVC | Debian、Ubuntu：`sudo apt install g++`；Fedora、RHEL：`sudo dnf install gcc-c++`；macOS：`xcode-select --install`；Windows：安装了“使用 C++ 的桌面开发”组件的 Visual Studio |
| CMake | 3.18 或更新 | `pip install cmake`，或系统自带的软件包 |
| scikit-build-core、nanobind | 0.10 或更新、2.4 或更新 | `pip` 在构建时自动获取 |
| NumPy、polars | 2.3.1 或更新、2 或更新 | `pip` 随 MDAPY 一起安装 |

不需要 OpenMP 库，也不需要其他第三方代码。

### 旧版 Linux { #an-old-linux }

PyPI 上的预编译包需要 glibc 2.27 或更新版本，和 NumPy 的包大致相同：Ubuntu 18.04、RHEL 8 或更新版本。`mdapy.show_versions()` 或 `ldd --version` 可以查看机器上的 glibc 版本。

在更老的系统上，`pip` 找不到合适的预编译包，会从源码包构建 MDAPY 和 NumPy，这需要[上文的工具](#what-a-build-needs)。出现类似 `GLIBC_2.27 not found` 的信息，说明软件包是为更新的系统构建的。在集群上，较新的编译器通常由模块提供，例如 `module load gcc`。在 [conda](https://conda-forge.org) 环境中，可以先获取能在旧系统上运行的编译器和 NumPy，然后 `pip` 只需构建 MDAPY：

```bash
conda install -c conda-forge compilers numpy polars matplotlib spglib seekpath
pip install mdapy
```

### 64 位原子索引 { #64-bit-atom-indices }

近邻列表等结果中的原子索引是 32 位整数，足以支持 2,147,483,647 个原子，内存占用只有 64 位索引的一半。对于更大的体系，请用 64 位索引构建 MDAPY：

```bash
pip install . -Ccmake.define.MDAPY_INDEX64=ON
```

`mdapy.index_dtype` 表明当前安装的是哪种构建：

```bash
python -c "import mdapy; print(mdapy.index_dtype)"   # int64
```

`System` 的表每个原子占一行，而 polars 默认运行时最多支持 4,294,967,295 行。超过这个数时，还需安装 polars 的 64 位运行时，polars 会自动使用它：

```bash
pip install "polars[rt64]"
python -c "import polars; print(polars.get_index_type())"   # UInt64
```

## 开发环境 { #for-development }

贡献者用 `pip install -e ".[dev,docs]"` 安装源码：相关的可选依赖、命令以及测试所对照的程序见[参与贡献](../about/contributing.md#development-setup)。

<!-- translated from 5af8ae00655e -->
