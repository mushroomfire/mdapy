# 安装

MDAPY 需要 Python 3.11 或更新版本。在 Mac 上还需要 macOS 14 或更新版本。一条命令就能装好在 CPU 上运行的全部功能。要在 GPU 上计算，还需要再装一个包，见[下文](#on-a-gpu)。

## 安装 MDAPY { #the-core }

```bash
pip install mdapy
```

要检查安装，可以打印 MDAPY 在你的机器上找到了什么：

```bash
python -c "import mdapy; mdapy.show_versions()"
```

在 MDAPY 正式支持的系统上，不需要编译任何东西：x86-64 和 ARM 的 Linux、Apple 芯片的 macOS，以及 x86-64 的 Windows。在其他系统上，`pip` 用源码包构建 MDAPY，这需要[编译器和 CMake](#what-a-build-needs)。MDAPY 在那些系统上应该也能工作，例如 Intel 处理器的 Mac，但没有在上面测试过。

`pip` 还会安装 MDAPY 必需的五个包。每个包在第一次用到时才加载，所以 `import mdapy` 很快：

| 包 | 版本 | 用途 |
|---|---|---|
| NumPy | 2.3.5 或更新 | 所有结果的数组 |
| polars | 2 或更新 | `System` 的原子表 |
| matplotlib | 3.10.7 或更新 | [绘图](../analysis/visualization/plots.md)，以及[图片](../analysis/visualization/rendering.md)的图例 |
| spglib | 2.5 或更新 | [空间群](../analysis/space-group.md)；减少声子和弹性常数的计算次数；按对称性减少 [DFT](../dft/dft.md) 的 k 点 |
| seekpath | 2.2 或更新 | `band_structure("auto")`，即任意晶体的标准路径 |

## 还可能需要什么 { #what-else-you-may-need }

大多数用户不需要更多。其余的取决于你想做什么：

| 你想 | 安装 |
|---|---|
| 在 NVIDIA GPU 上运行势函数、分子动力学或 DFT | [`pip install "mdapy[cuda12]"`](#on-a-gpu) |
| 在 AMD GPU 上运行它们 | [`pip install "mdapy[rocm6]"`](#potentials-dynamics-and-dft-on-an-amd-gpu) |
| 与 ASE、freud、pymatgen 或 OVITO 交换结构，或使用 LAMMPS 的势函数 | [相应的程序](#exchange-with-other-programs) |
| 把用 PyTorch 写的模型用作势函数 | [`pip install "mdapy[torch]"`](../simulation/potentials/torch.md) |
| 制作视频，或在多个进程上运行 | [FFmpeg 或 mpi4py](#special-tools) |
| 从源码构建 MDAPY | [C++ 编译器和 CMake](#what-a-build-needs)，GPU 部分还需要 CUDA 工具包或 ROCm |

## 在 GPU 上 { #on-a-gpu }

势函数、分子动力学和 DFT 可以在 NVIDIA 和 AMD 的 GPU 上运行。在 Mac 上，势函数和动力学在 CPU 上运行，DFT 不能使用。图片则在 macOS、Windows 和 Linux 三种系统上都可以用 GPU 追踪光线。

### NVIDIA GPU 上的势函数、动力学和 DFT { #potentials-dynamics-and-dft-on-an-nvidia-gpu }

[GPU 上的势函数和分子动力学](../simulation/gpu.md)以及[平面波 DFT](../dft/dft.md) 需要 MDAPY 的 GPU 部分。对于 NVIDIA GPU，它是单独的包 `mdapy-cuda12`，由 `pip` 与 MDAPY 一起安装，两者版本相同：

```bash
pip install "mdapy[cuda12]"
python -c "import mdapy; mdapy.show_versions()"  # “GPU part” 一行给出它的名称和 GPU
```

你需要：

- V100 或更新的 GPU（计算能力 7.0），例如 V100、T4、A100、L40、H100、GH200 或 B200，或者 RTX 20、30、40 和 50 系列的显卡；
- 支持 CUDA 12 的驱动；
- x86-64 的 Windows，或者 x86-64 或 ARM（aarch64，如 GH200 上）的 Linux。

不需要 CUDA 工具包，因为这个包中已经有 CUDA 运行时。在其他机器上，例如 Jetson 开发板，请[从源码](#the-gpu-part-from-source)构建 GPU 部分。

### AMD GPU 上的势函数、动力学和 DFT { #potentials-dynamics-and-dft-on-an-amd-gpu }

在 AMD GPU 上，同样的计算通过 HIP 运行，它是 [ROCm](https://rocm.docs.amd.com) 6 的一部分。这时 GPU 部分是 `mdapy-rocm6` 包：

```bash
pip install "mdapy[rocm6]"
python -c "import mdapy; mdapy.show_versions()"  # “GPU part” 一行给出它的名称和 GPU
```

你需要：

- Instinct MI200 或 MI300 系列的 GPU（gfx90a 和 gfx942）；
- x86-64 的 Linux；
- 机器上装有 ROCm 6，这个包使用其中的 HIP 运行时。在集群上，通常用 `module load rocm` 就能得到它。

对于其他 GPU，请[从源码](#the-gpu-part-from-source)构建 GPU 部分。在脚本中，设备仍然叫 `"cuda"`：`device="cuda"` 就是指 GPU，无论是哪家制造的。MDAPY 在 Instinct MI250X 上用 ROCm 6.3.4 测试过。

### 在 GPU 上绘制图片 { #pictures-on-the-gpu }

[图片](../analysis/visualization/rendering.md#on-the-gpu)的光线也可以在 GPU 上追踪，这不需要上面的包：

- **macOS 和 Windows：** 任何安装都可以，在 macOS 上通过 Metal，在 Windows 上通过 Direct3D 12。
- **Linux：** 预编译的包使用 Vulkan。如果自己构建 MDAPY，请先安装 Vulkan 的头文件：在 Debian 和 Ubuntu 上是 `libvulkan-dev` 包，在 Fedora 和 RHEL 上是 `vulkan-headers`。Vulkan 的加载器 `libvulkan.so.1` 和驱动随显卡驱动一起安装，只有当你要求在 GPU 上绘图时，MDAPY 才打开加载器。

没有 GPU 时，或者在 Linux 上构建时没有头文件，图片在 CPU 上追踪。

### DFT 使用的 NVIDIA 库 { #nvidias-libraries-for-the-dft }

除非你想用 `DFT(kernels="vendor")`，否则可以跳过这一节。默认情况下，DFT 用 MDAPY 自己的计算内核，不需要其他库。使用 `kernels="vendor"` 时，它改用 CUDA 12 的 cuBLAS、cuFFT 和 cuSOLVER 库。这样做有两个理由：比较两者，或者在你自己给出的 FFT 网格上计算，而网格的尺寸不是 2、3、5 和 7 的乘积。`mdapy-cuda12` 不包含这些库。可选依赖 `cuda12-vendor` 会把这个包和这些库一起安装。

```bash
pip install "mdapy[cuda12-vendor]"
```

- **安装的内容：** `mdapy-cuda12`，然后是 `nvidia-cublas-cu12`、`nvidia-cufft-cu12` 和 `nvidia-cusolver-cu12`，以及它们依赖的包，例如 cuSOLVER 所需的 `nvidia-cusparse-cu12` 和 `nvidia-nvjitlink-cu12`。它适用于 x86-64 的 Windows，以及 x86-64 和 ARM 的 Linux。
- **大小：** 这些库很大，下载约 1.6 GB，安装后约 2.3 GB。它们是 NVIDIA 自己在 PyPI 上发布的包。为 CUDA 12 构建的 PyTorch 安装的也是这些包，在装有它的环境中，DFT 不需要再装别的。
- **MDAPY 在哪里找它们：** 先在 Python 环境的 `nvidia` 文件夹中找，`pip` 把它们放在那里；再到系统查找库的地方找（`LD_LIBRARY_PATH` 和系统文件夹）。它们在第一次用到时加载。如果找不到，`DFT(kernels="vendor")` 会抛出错误，其中写出上面的命令。

在 AMD GPU 上，`kernels="vendor"` 不需要可选依赖。它从机器上的 ROCm 加载 hipBLAS、hipFFT 和 hipSOLVER，在 `LD_LIBRARY_PATH`、`$ROCM_PATH/lib` 和 `/opt/rocm/lib` 中查找。

[训练](../mlip/training.md)和 [MIRAP-X](../simulation/potentials/mirap.md#mirap-x) 同样不需要这些库。如果能找到 cuBLAS，它们就会使用，但在 V100 上只节省 1 到 3 % 的时间，所以不值得为了速度而安装。在 AMD GPU 上，MIRAP 的所有档都使用本机 ROCm 中的 hipBLAS 和 rocBLAS，它们比 MDAPY 自己的矩阵乘法更快。

## 与其他程序交换数据 { #exchange-with-other-programs }

要与另一个程序交换数据，也需要安装那个程序：

| 包 | 安装 | 用途 |
|---|---|---|
| ASE | `pip install "mdapy[ase]"` | [`to_ase`、`from_ase`](../structures/interop/ase.md)，以及 ASE 与 MDAPY 共用的[计算器](../simulation/potentials/ase-calculators.md) |
| freud | `pip install "mdapy[freud]"` | [`to_freud`、`from_freud`](../structures/interop/freud.md) |
| pymatgen | `pip install "mdapy[pymatgen]"` | [`to_pymatgen`、`from_pymatgen`](../structures/interop/pymatgen.md) |
| OVITO | `pip install ovito` | [`to_ovito`、`from_ovito`](../structures/interop/ovito.md) |
| LAMMPS | 它的 Python 模块，随 LAMMPS 一起构建 | [LAMMPS 计算器](../simulation/potentials/lammps.md)、[分子动力学](../simulation/running.md)和[由分子动力学计算弹性常数](../properties/md-elastic.md) |

一条命令可以包含几个可选依赖，例如 `pip install "mdapy[ase,pymatgen]"`。其中两个程序不是可选依赖。OVITO 在 PyPI 上的包用在 conda 环境中时会发出警告，在那里最好用 conda 自己的包。LAMMPS 要连同你需要的样式所在的包一起构建，它的 Python 模块也由这次构建得到。

## 专用工具 { #special-tools }

| 工具 | 用途 | 没有它时 |
|---|---|---|
| 程序 [FFmpeg](https://ffmpeg.org) | 由图片制作[视频](../analysis/visualization/movies.md) | 得到图片，但没有视频 |
| [mpi4py](https://mpi4py.readthedocs.io)，配合机器上的 MPI | 在多个进程上运行分子动力学，在几个 GPU 上运行 DFT | 一切都在一个进程中运行 |

mpi4py 也不是可选依赖，因为在集群上它必须用集群自己的 MPI 构建，只有这个 MPI 了解集群的网络。

## 从源码构建 { #building-from-source }

只有在系统没有预编译的包、需要特殊选项或需要最新代码时，才需要这一节。下面的命令不用预编译的包，而是构建 PyPI 上的源码包：

```bash
pip install --no-binary mdapy mdapy
```

如果已经下载了源码包，请运行 `pip install mdapy-*.tar.gz`。最新的代码直接来自 git：

```bash
pip install "git+https://github.com/mushroomfire/mdapy.git"
```

也可以克隆仓库，其中还有测试和文档：

```bash
git clone https://github.com/mushroomfire/mdapy.git
cd mdapy
pip install .
```

### 构建需要什么 { #what-a-build-needs }

| 需要 | 版本 | 怎样得到 |
|---|---|---|
| C++ 编译器 | C++20：GCC 11 或更新版本、Clang，或 Visual Studio 2022 的 MSVC | Debian、Ubuntu：`sudo apt install g++`；Fedora、RHEL：`sudo dnf install gcc-c++`；macOS：`xcode-select --install`；Windows：带有“使用 C++ 的桌面开发”的 Visual Studio |
| CMake | 3.18 或更新 | `pip install cmake`，或系统的软件包 |
| scikit-build-core、nanobind | 0.10 或更新，2.4 或更新 | `pip` 为构建自动下载 |
| NumPy、polars | 2.3.5 或更新，2 或更新 | `pip` 与 MDAPY 一起安装 |

不需要 OpenMP 库，也不需要其他第三方代码。

### 从源码构建 GPU 部分 { #the-gpu-part-from-source }

**对于 NVIDIA GPU**，构建需要 CUDA 工具包（用 CUDA 12.6、12.9 和 13.5 测试过）。这时 GPU 部分成为 MDAPY 自身的模块 `mdapy._cuda`，即使也安装了 `mdapy-cuda12`，使用的仍是这个模块：

```bash
pip install mdapy --no-binary mdapy -Ccmake.define.MDAPY_CUDA=ON
```

- GPU 部分为本机的 GPU 编译。对于其他 GPU，例如集群的 GPU，请加上类似 `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;86;90"` 的选项。
- 只有再加上 `-Ccmake.define.MDAPY_DFT=ON`，才构建 DFT。它成为模块 `mdapy._dft`，构建需要工具包中 cuBLAS、cuFFT 和 cuSOLVER 的头文件。
- `DFT(kernels="vendor")` 在第一次使用时加载这三个库，CUDA 版本与构建时相同。如果装有 NVIDIA 的包，就从中加载，其次从系统加载，最后从构建所用的工具包加载。对于 CUDA 12，这些包用 `pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12` 安装。

**对于 AMD GPU**，`mdapy-rocm6` 包由仓库的克隆构建。`CMAKE_HIP_ARCHITECTURES` 指定 GPU，这里是 Instinct MI200 系列：

```bash
git clone https://github.com/mushroomfire/mdapy.git
pip install ./mdapy/rocm6 -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

构建需要 CMake 3.21 或更新版本，ROCm 的 clang（`HIPCXX`）、hipCUB、rocPRIM 和 rocThrust，以及 hipBLAS、hipFFT 和 hipSOLVER 的头文件。也可以用 `MDAPY_HIP` 把 GPU 部分构建到 MDAPY 自身中，用 `MDAPY_DFT` 把 DFT 也构建进去：

```bash
pip install mdapy --no-binary mdapy -Ccmake.define.MDAPY_HIP=ON -Ccmake.define.MDAPY_DFT=ON -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

### 旧版 Linux { #an-old-linux }

预编译的包需要 glibc 2.27 或更新版本，与 NumPy 的包相同，因此可以在 Ubuntu 18.04、RHEL 8 以及更新的系统上运行。`mdapy.show_versions()` 或 `ldd --version` 打印你的机器的 glibc 版本。`GLIBC_2.27 not found` 这条消息表示，某个包是为比你的系统更新的系统构建的。

在更旧的系统上，`pip` 找不到合适的预编译的包，于是用源码包构建 MDAPY 和 NumPy，这需要[上面的工具](#what-a-build-needs)。在集群上，较新的编译器通常由模块提供，例如 `module load gcc`。在 [conda](https://conda-forge.org) 环境中，更简单的办法是先安装编译器和必需的包，这样 `pip` 只需要构建 MDAPY：

```bash
conda install -c conda-forge compilers numpy polars matplotlib spglib seekpath
pip install mdapy
```

### 64 位原子索引 { #64-bit-atom-indices }

原子的索引是 32 位整数，例如近邻列表中的索引。它们足以表示 2,147,483,647 个原子，占用的内存是 64 位索引的一半。对于更大的体系，请在仓库的克隆中用 64 位索引构建 MDAPY：

```bash
pip install . -Ccmake.define.MDAPY_INDEX64=ON
```

`mdapy.index_dtype` 说明安装的是哪一种：

```bash
python -c "import mdapy; print(mdapy.index_dtype)"   # int64
```

`System` 的表中每个原子一行，而 polars 默认最多允许 4,294,967,295 行。原子更多时，还要安装 polars 的 64 位运行时，polars 会自动使用它：

```bash
pip install "polars[rt64]"
python -c "import polars; print(polars.get_index_type())"   # UInt64
```

## 参与开发 { #for-development }

要开发 MDAPY 本身，请用 `pip install -e ".[dev,docs]"` 安装克隆的仓库。[参与贡献](../about/contributing.md#development-setup)说明其中的可选依赖、各种命令，以及测试所对照的程序。

<!-- translated from ad5336a6f867 -->
