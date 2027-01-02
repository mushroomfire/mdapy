# 单位与约定

MDAPY 处处使用同一套单位：函数的参数和结果、体系的各列，以及用 MDAPY 自己的格式写出的文件都是如此。读取其他程序的文件时，MDAPY 把数值从该文件的单位换算过来，写出时再换算回去。

## 单位 { #units }

| 物理量 | 单位 |
|---|---|
| 长度 | Å |
| 能量 | eV |
| 时间 | ps |
| 质量 | amu |
| 温度 | K |
| 电荷 | e |
| 速度 | Å/ps |
| 力 | eV/Å |
| 应力、压强 | GPa |
| 维里 | eV |
| 热容、熵 | eV/K |
| 力常数 | eV/Å² |
| 表面能、界面能、层错能 | J/m²；图中的层错能用 mJ/m² |
| 二维材料的弹性模量 | N/m |
| 热导率 | W/(m K) |
| 扩散系数 | Å²/ps |
| 波矢 | 1/Å（声子和能带路径：以倒格矢为单位） |
| 振动频率 | THz |
| 磁矩 | Bohr 磁子，μB |
| 磁矩所受的力 | eV/μB |

在 LAMMPS 的 `metal` 单位制中，长度、能量、时间、质量、温度、电荷、速度和力的单位与上表相同，应力和压强则不同，LAMMPS 用的是 bar。GPUMD 使用 fs 和 Å/fs，MDAPY 读写它的文件时会自动换算。

[团簇动力学](../simulation/cluster-dynamics.md)和[对象动力学蒙特卡洛](../simulation/object-monte-carlo.md)的时间单位是例外。它们计算辐照损伤在长达数年里的发展，所以时间以秒为单位，剂量以每个原子的平均离位次数（dpa）为单位。

## 类型 { #types }

参数表和结果表都写明确切的类型，同一个名称在每一页的含义都相同：

| 写法 | 含义 |
|---|---|
| `float64`、`float32` | 64 位或 32 位的实数 |
| `int8`、`int32`、`int64`、`uint8`、`uint64` | 相应位数的整数 |
| `(N, 3) float64` | 该形状和类型的数组 |
| `mdapy.index_dtype` | 原子索引：`int32`；用 [64 位原子索引](../getting-started/installation.md#64-bit-atom-indices)构建的 MDAPY 中为 `int64` |
| indices | 原子索引数组，任意整数类型 |

你不需要自己把参数转换成这些类型。Python 的 `float` 就是 `float64`，Python 的 `int` 会按参数的需要当作 `int32` 或 `int64`，其他数值类型的列表和数组由 MDAPY 转换。图片用 `float32` 计算，绘图选项也是这个类型。

## 符号约定 { #sign-conventions }

- **应力**以拉伸为正：
  \(\sigma_{\alpha\beta} = \frac{1}{V}\frac{\partial E}{\partial \varepsilon_{\alpha\beta}}\)。
- **压强**为 \(p = -\frac{1}{3}\operatorname{tr}\sigma\)，因此以压缩为正。
- **维里**为 \(W = -V\sigma\)，单位 eV，以压缩为正，与 GPUMD 相同。
- **Voigt 顺序。** 对称张量的六个分量依次为 xx、yy、zz、yz、xz、xy。
- **Burgers 矢量**与 OVITO 的位错分析一致。让位错线指向自己，绕它逆时针走一个回路，再把回路的每一步在完美晶体中加起来，得到的就是 Burgers 矢量。它与 Hirth 和 Lothe 的定义（FS/RH）方向相反。用 MDAPY 构建位错时，也采用同样的约定。

## 换算因子 { #conversion-factors }

MDAPY 的所有换算都使用 [`mdapy.units`](api/utilities.md#mdapy.units) 中的常数，你也可以使用它们。要把数值从单位 A 换算到单位 B，就乘以名为 `A_TO_B` 的因子：

```python
from mdapy import units

stress_ev_per_a3 = 0.01
stress_gpa = stress_ev_per_a3 * units.EV_PER_A3_TO_GPA  # 1.602 GPa
```

元电荷、Boltzmann 常数、Planck 常数和 Avogadro 常数取 2019 年 SI 的精确值，原子质量常数和 Bohr 磁子取 CODATA 2022 的值。

## 环境变量 { #environment-variables }

有些设置取决于所用的机器，而不是某个脚本，例如赝势放在哪个文件夹。这类设置可以用环境变量一次设好。MDAPY 读取下面这些变量：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `MDAPY_NUM_THREADS` | 进程可用的逻辑 CPU 数 | 线程数，必须是正整数，在导入 MDAPY 时读取（[并行](../structures/parallelism.md#choosing-the-number-of-threads)） |
| `MDAPY_PSEUDO_DIR` | | `DFT` 所用赝势的文件夹（[第一个计算](../dft/first.md#get-pseudopotentials)） |
| `VASP_PP_PATH` | | POTCAR 所在的文件夹，或包含 `potpaw_PBE` 的文件夹（[VASP 计算器](../simulation/potentials/vasp.md#parameters)） |
| `MDAPY_VASP_COMMAND`、`ASE_VASP_COMMAND` | `vasp_std` | 运行 VASP 的命令。两个变量都设置时，使用前一个（[VASP 计算器](../simulation/potentials/vasp.md#parameters)） |
| `MDAPY_MIRAP_KEEP` | `1` | MIRAP-X 在显存中保留多大比例的中间结果，取 0 到 1（[MIRAP-X](../simulation/potentials/mirap.md#mirap-x)） |
| `MDAPY_MIRAP_BLAS` | `1` | 设为 `0` 时，MIRAP-X 不用 cuBLAS，改用 MDAPY 自己的矩阵乘法（[MIRAP-X](../simulation/potentials/mirap.md#mirap-x)） |
| `MDAPY_MIRAP_TF32` | `0` | 设为 `1` 时，cuBLAS 用 TF32 格式计算这些乘法，更快但精度较低（[MIRAP-X](../simulation/potentials/mirap.md#mirap-x)） |
| `MDAPY_GPU_AWARE_MPI` | 由 MDAPY 询问 Open MPI | MPI 库能直接发送显存中的数据时设为 `1`，不能时设为 `0`（[在多个进程上](../simulation/processes.md#sending-from-gpu-to-gpu)） |
| `MDAPY_GPU_RAY_TRACING` | | 设为 `0` 时，在 Linux 和 Windows 上绘图不使用 GPU 的光线追踪单元（[渲染](../analysis/visualization/rendering.md#on-the-gpu)） |

在 AMD GPU 上使用 `DFT(..., kernels="vendor")` 时，MDAPY 依次在 `LD_LIBRARY_PATH`、`$ROCM_PATH/lib` 和 `/opt/rocm/lib` 中查找 ROCm 的库。在 Windows 上使用 NVIDIA GPU 时，MDAPY 先在 `mdapy[cuda12-vendor]` 安装的包中查找，再在 `%CUDA_PATH%\bin` 中查找。`CUDA_PATH` 由 CUDA 工具包的安装程序设置。

<!-- translated from 9ce96792b4d9 -->
