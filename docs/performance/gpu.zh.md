# GPU 上的分子动力学

本页把 MDAPY 与 LAMMPS 的 KOKKOS 包比较。两者在一块 NVIDIA GPU 上做同样的能量守恒的分子动力学，分别用混合精度和双精度，体系有 4 000 到 200 万个原子。所用的七种势函数是两个程序都能在 [GPU](../simulation/gpu.md) 上运行的：EAM、Lennard-Jones、Morse、ADP、Stillinger–Weber、Tersoff 和 MEAM。本页最后是[多块 GPU](#on-several-gpus-of-a-node) 上的模拟，其中还有 NEP 和 MIRAP。

## 结果 { #results }

模拟使用 Aalto 大学 Triton 集群的一个节点，它有一块 NVIDIA Tesla V100-PCIE-32GB（Volta，驱动 580.173.02）和一颗 Intel Xeon Gold 6134。MEAM、Stillinger–Weber 和 Tersoff 在其他同类节点上运行，其中后两种换用新的计算内核后，在 2026 年 12 月 30 日重新测量。两个程序都用 CUDA 12.6.2 和 GCC 13.3.0 构建：

- 开发中的 MDAPY 2.4，构建选项为 `-Ccmake.define.MDAPY_CUDA=ON -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=70`。
- LAMMPS stable_30Sep2026，带有为这种 GPU 构建的 KOKKOS（`Kokkos_ARCH_VOLTA70`），一次用 `KOKKOS_PREC=mixed` 构建，一次用双精度构建。

![一块 V100 上 MDAPY 和 LAMMPS KOKKOS 每秒的原子步数随原子数的变化](images/gpu.png)

*每秒的原子步数（原子数乘以步数），越高越快。实线是混合精度，虚线是双精度。对于 KOKKOS，每种规模都取它的近邻列表中较快的一种。*

### 结果说明 { #what-they-show }

- **混合精度**：对于全部七种势函数，MDAPY 在所有规模下都更快。它的速度是 KOKKOS 的若干倍：EAM 为 1.25 到 1.48 倍，Lennard-Jones 为 1.09 到 1.39 倍，Morse 为 1.08 到 1.20 倍，ADP 为 2.26 到 3.02 倍，Stillinger–Weber 为 1.92 到 2.58 倍，Tersoff 为 1.31 到 1.70 倍，MEAM 为 3.33 到 3.44 倍。
- **双精度**：对于六种势函数，MDAPY 在所有规模下都更快：EAM 为 1.06 到 1.29 倍，Morse 为 1.01 到 1.14 倍，ADP 为 2.27 到 2.64 倍，Stillinger–Weber 为 1.70 到 2.64 倍，Tersoff 为 1.13 到 1.65 倍，MEAM 为 3.25 到 3.33 倍。对于 Lennard-Jones，最小的体系为 1.22 倍，其他体系为 0.97 到 1.04 倍。
- **可以重复的模拟**：对于多体势，MDAPY 按固定的顺序，由各原子对的导数求和得到每个原子受的力，所以重复同一次模拟，结果逐位相同。KOKKOS 用原子操作（atomic operation）累加力，顺序取决于各线程到达的先后。

### 时间 { #times }

各表列出每一步的时间（ms）。对于 KOKKOS，这是用较快的一种近邻列表的时间。

#### Cu，Zhou 等人的 EAM { #cu-eam-of-zhou-et-al }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 32,000 | 0.40 | 0.59 | 0.49 | 0.63 |
| 256,000 | 1.69 | 2.25 | 2.67 | 3.04 |
| 864,000 | 5.02 | 6.50 | 8.48 | 9.16 |
| 2,048,000 | 11.46 | 14.32 | 19.49 | 20.70 |

#### Ar，Lennard-Jones { #ar-lennard-jones }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 16,384 | 0.13 | 0.16 | 0.13 | 0.16 |
| 131,072 | 0.34 | 0.47 | 0.48 | 0.50 |
| 442,368 | 1.02 | 1.22 | 1.39 | 1.43 |
| 1,048,576 | 2.34 | 2.56 | 3.08 | 2.98 |

#### Cu，Morse { #cu-morse }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 32,000 | 0.21 | 0.25 | 0.26 | 0.29 |
| 256,000 | 0.99 | 1.07 | 1.21 | 1.22 |
| 864,000 | 2.95 | 3.54 | 3.90 | 4.44 |
| 2,048,000 | 6.73 | 7.73 | 9.03 | 9.72 |

#### Ni，ADP { #ni-adp }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 32,000 | 0.52 | 1.18 | 0.72 | 1.64 |
| 256,000 | 3.19 | 8.99 | 4.53 | 11.93 |
| 864,000 | 10.25 | 30.92 | 15.15 | 36.39 |
| 2,048,000 | 23.97 | 69.73 | 36.79 | 83.66 |

#### Si，Stillinger-Weber { #si-stillinger-weber }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 4,096 | 0.07 | 0.18 | 0.08 | 0.21 |
| 32,768 | 0.11 | 0.28 | 0.14 | 0.32 |
| 262,144 | 0.60 | 1.33 | 0.83 | 1.58 |
| 884,736 | 1.89 | 3.84 | 2.64 | 4.80 |
| 2,097,152 | 4.61 | 8.83 | 6.50 | 11.06 |

#### Si，Tersoff { #si-tersoff }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 4,096 | 0.09 | 0.15 | 0.10 | 0.17 |
| 32,768 | 0.13 | 0.21 | 0.18 | 0.25 |
| 262,144 | 0.62 | 0.88 | 0.95 | 1.16 |
| 884,736 | 1.91 | 2.57 | 3.01 | 3.52 |
| 2,097,152 | 4.53 | 5.91 | 7.21 | 8.16 |

#### Cu，MEAM { #cu-meam }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 32,000 | 2.03 | 6.79 | 2.71 | 8.98 |
| 256,000 | 12.37 | 42.59 | 18.02 | 59.98 |
| 864,000 | 41.14 | 137.07 | 58.70 | 190.70 |
| 2,048,000 | 97.42 | 325.15 | 139.00 | 458.73 |

### A100 上的 Stillinger–Weber 和 Tersoff { #stillingerweber-and-tersoff-on-an-a100 }

同样的硅体系也在一块 NVIDIA A100-SXM4-80GB（驱动 610.57.04）上运行，两个程序都为这种 GPU 构建。MDAPY 的速度是 KOKKOS 的若干倍：Stillinger–Weber 为 1.92 到 2.75 倍，Tersoff 为 1.36 到 1.83 倍。各表列出每一步的时间（ms）。

#### Si，Stillinger-Weber，A100 { #si-stillinger-weber-a100 }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 4,096 | 0.08 | 0.20 | 0.08 | 0.20 |
| 32,768 | 0.09 | 0.23 | 0.10 | 0.28 |
| 262,144 | 0.32 | 0.83 | 0.49 | 0.99 |
| 884,736 | 1.00 | 2.27 | 1.48 | 2.88 |
| 2,097,152 | 2.30 | 5.07 | 3.46 | 6.62 |

#### Si，Tersoff，A100 { #si-tersoff-a100 }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 4,096 | 0.10 | 0.16 | 0.11 | 0.16 |
| 32,768 | 0.11 | 0.20 | 0.12 | 0.23 |
| 262,144 | 0.31 | 0.57 | 0.46 | 0.69 |
| 884,736 | 0.86 | 1.48 | 1.33 | 1.84 |
| 2,097,152 | 1.94 | 3.20 | 3.04 | 4.13 |

## 测量方法 { #how-it-was-measured }

- **体系**：EAM、Morse 和 MEAM 用 600 K 的 fcc 铜，时间步长 2 fs；ADP 用 600 K 的 fcc 镍，2 fs；Stillinger–Weber 和 Tersoff 用 1000 K 的金刚石结构硅，1 fs；Lennard-Jones 用 60 K 的 fcc 氩，5 fs。
- **势函数**：铜的 EAM 来自 Zhou 等人，由 MDAPY 写出；Lennard-Jones 的 ε = 0.0104 eV，σ = 3.40 Å，在 8.5 Å 处截断；Morse 的 D0 = 0.3429 eV，α = 1.3588 Å⁻¹，r0 = 2.866 Å，在 6.5 Å 处截断；其余来自 LAMMPS 的势函数文件夹，即 `Ni.adp`、`Si.sw`、`Si.tersoff`，以及 `library.meam` 和 `Cu.meam`。
- **起始状态**：MDAPY 构建晶体，按温度给原子赋予速度，再在能量守恒的条件下模拟 50 步。两个程序都从这个状态出发，对随后的 300 步计时。这样，两者都为运动中的原子而不是完美晶体建立近邻列表，重建的次数也相同。两者的 skin 都是 1 Å，每一步都检查列表。
- **时间**：LAMMPS 的时间是它自己报告的循环时间（loop time，即主循环所用的时间）。MDAPY 的时间是 `run` 的时间，其中还包括开始时计算一次力，以及结束时记录一次状态。对于 Stillinger–Weber 和 Tersoff，两个程序在同一块 GPU 上交替运行三次，表中是中位数。
- **KOKKOS 的近邻列表**：它用两种设置运行，取较快的一种。一种用全近邻列表（full），不使用牛顿第三定律，这是它在 GPU 上的默认设置；另一种用半近邻列表（half），使用该定律。它的 Stillinger–Weber、Tersoff 和 MEAM 必须使用该定律，所以只用半近邻列表运行。

## 运行 { #running-it }

脚本是源码仓库中的 `benchmarks/gpu.py`。下面的环境变量指定 LAMMPS 的可执行文件，没有指定的就跳过。`LAMMPS_POTENTIALS` 是 LAMMPS 的势函数文件夹。加上 `--times 3`，各程序会交替运行三次，表和图取中位数。

```bash
LMP_KOKKOS_MIXED=/path/to/kokkos-mixed/lmp LMP_KOKKOS_DOUBLE=/path/to/kokkos/lmp \
    LAMMPS_POTENTIALS=/path/to/lammps/potentials python benchmarks/gpu.py run --output gpu.json
python benchmarks/gpu.py table gpu.json
python benchmarks/gpu.py plot gpu.json gpu.png
```

## 一个节点上的多块 GPU { #on-several-gpus-of-a-node }

这里 MDAPY 自带的分子动力学在[多个进程](../simulation/processes.md#with-a-gpu-each)上运行，每块 GPU 一个 MPI 进程，与使用 KOKKOS 和 MPI 的 LAMMPS 比较。模拟在一个节点的 1、2 和 4 块 GPU 上运行，体系取上面各案例中最大的，EAM 还有一个更大的。这次比较不包括 ADP 和 MEAM。

EAM、Lennard-Jones 和 Morse 用混合精度运行，所用的节点属于 Aalto 大学的 Triton 集群，有四块 NVIDIA Tesla V100-PCIE-32GB（驱动 580.173.02）。它的两颗处理器各通过 PCIe 连接两块，没有 NVLink。开发中的 MDAPY 2.4（使用 mpi4py）和 LAMMPS stable_30Sep2026 使用带 CUDA 构建的 OpenMPI 5.0.3。这样的 MPI 可以直接读取显存，MDAPY 利用了这一点，KOKKOS 默认也是如此。

进程由 `srun --mpi=pmix --gpus-per-task=1 --gpu-bind=none` 启动。在这里所用的节点上，每个进程由此得到自己的 GPU，但[并非每个节点都是这样](../simulation/processes.md#a-gpu-for-each-process)。请改用[本页末尾](#running-it_1)的命令。

| 每步毫秒数 | 原子数 | 1 GPU，MDAPY | KOKKOS | 2 GPU，MDAPY | KOKKOS | 4 GPU，MDAPY | KOKKOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cu，Zhou 等人的 EAM | 2,048,000 | 11.52 | 14.29 | 6.58 | 8.20 | 4.09 | 4.82 |
| Cu，Zhou 等人的 EAM | 8,388,608 | 47.65 | 63.57 | 24.98 | 32.64 | 13.46 | 17.08 |
| Ar，Lennard-Jones | 1,048,576 | 2.34 | 2.60 | 1.62 | 1.72 | 1.18 | 1.15 |
| Cu，Morse | 2,048,000 | 6.73 | 7.73 | 4.26 | 4.50 | 2.73 | 2.74 |

Stillinger–Weber 和 Tersoff 于 2026 年 12 月 31 日用混合精度和双精度运行，使用 Triton 另一个节点八块 Tesla V100-SXM2-32GB 中的四块，驱动和 MPI 相同。体系有 2 097 152 个原子，表中是每步的毫秒数，取三次运行的中位数：

| 势函数，精度 | 1 GPU，MDAPY | KOKKOS | 2 GPU，MDAPY | KOKKOS | 4 GPU，MDAPY | KOKKOS |
|---|---:|---:|---:|---:|---:|---:|
| Si，Stillinger–Weber，混合精度 | 4.55 | 8.16 | 2.77 | 4.54 | 1.91 | 2.78 |
| Si，Stillinger–Weber，双精度 | 6.33 | 10.14 | 3.73 | 5.55 | 2.35 | 3.22 |
| Si，Tersoff，混合精度 | 4.42 | 5.48 | 2.81 | 3.14 | 1.96 | 2.03 |
| Si，Tersoff，双精度 | 6.96 | 7.46 | 4.13 | 4.13 | 2.62 | 2.46 |

### 结果说明 { #what-they-show_1 }

- **4 块 GPU**：MDAPY 的速度与 KOKKOS 之比，EAM 为 1.18 到 1.27，Morse 为 1.00，Lennard-Jones 为 0.97。Stillinger–Weber 在混合精度下为 1.45，双精度下为 1.37；Tersoff 分别为 1.03 和 0.94。
- **2 块 GPU**：EAM 为 1.25 到 1.31，Morse 为 1.06，Lennard-Jones 为 1.06。Stillinger–Weber 在混合精度下为 1.64，双精度下为 1.49；Tersoff 分别为 1.12 和 1.00。
- **MPI 不支持 CUDA 时**，数据要经过主机内存，因此更慢。设置 `MDAPY_GPU_AWARE_MPI=0` 会强制这样做。这时，对于 2 048 000 个原子的 EAM，4 块 GPU 每步需要 5.32 ms，Lennard-Jones 需要 1.83 ms。
- **NEP** 只在 MDAPY 中测量，使用 [Song 等 (2024)](../reference/references.md#song2024) 的 UNEP-v1 模型，混合精度，体系是 600 K 的 fcc 铜。在 1、2 和 4 块 GPU 上，864 000 个原子每步需要 26.1、15.1 和 8.9 ms，256 000 个原子需要 8.1、5.0 和 3.0 ms。

### MIRAP { #mirap }

第一张表列出一块 GPU 上每步的毫秒数，用的是在 OMat24 上训练的 [MIRAP](../simulation/potentials/mirap.md) 模型。体系是 3000 K 的金刚石，时间步长 1 fs，用混合精度。每步 1 ms 相当于一天 86.4 ns。

| GPU | 原子数 | S | M | L | XL |
|---|---:|---:|---:|---:|---:|
| V100 | 512 | 0.47 | 0.65 | 0.88 | 1.40 |
| V100 | 8,000 | 1.09 | 1.93 | 3.65 | 8.08 |
| V100 | 125,000 | 10.4 | 21.8 | 43.4 | 105 |
| A100 | 512 | 0.39 | 0.48 | 0.65 | 1.09 |
| A100 | 8,000 | 0.86 | 1.25 | 2.02 | 4.44 |
| A100 | 125,000 | 5.2 | 10.3 | 19.6 | 53.5 |
| A100 | 729,000 | 26.6 | 55.0 | 108.6 | 303.9 |
| GH200 | 512 | 0.30 | 0.35 | 0.45 | 0.77 |
| GH200 | 8,000 | 0.53 | 0.74 | 1.18 | 2.43 |
| GH200 | 125,000 | 2.9 | 5.3 | 9.6 | 26.2 |

下面的模拟显示速度怎样随 GPU 数增加。模型是已发布的 `mirap-s-omat` 到 `mirap-xl-omat`。体系是 fcc Cr50Co30Ni20，体积不变，用混合精度，在一个有四块 GH200 的节点上用开发中的 MDAPY 2.4 运行。

表中列出每步的毫秒数，括号中是并行效率。体系大小固定时，效率等于一块 GPU 的时间除以 GPU 数与多块 GPU 时间的乘积。每块 GPU 的原子数固定时，效率等于一块 GPU 的时间除以多块 GPU 的时间。

| 原子数 | GPU 数 | S | M | L | XL |
|---|---:|---:|---:|---:|---:|
| 256,000 | 1 | 3.81 | 8.30 | 17.2 | 42.8 |
| 256,000 | 2 | 2.73 (70 %) | 4.99 (83 %) | 9.56 (90 %) | 22.8 (94 %) |
| 256,000 | 4 | 1.84 (52 %) | 3.05 (68 %) | 5.38 (80 %) | 12.7 (84 %) |
| 1,000,188 | 1 | 13.9 | 31.8 | 68.3 | 170.2 |
| 1,000,188 | 2 | 7.87 (89 %) | 16.8 (95 %) | 35.0 (98 %) | 86.9 (98 %) |
| 1,000,188 | 4 | 4.44 (78 %) | 8.95 (89 %) | 18.0 (95 %) | 44.6 (95 %) |
| 每块 GPU 1,000,188 个 | 2 | 14.6 (95 %) | 32.8 (97 %) | 69.3 (99 %) | 171.6 (99 %) |
| 每块 GPU 1,000,188 个 | 4 | 14.7 (95 %) | 33.1 (96 %) | 69.7 (98 %) | 175.1 (97 %) |

模型越大、每块 GPU 上的原子越多，效率就越高，因为 GPU 之间交换原子在每一步中占的时间更少。

XL 需要很多显存。用混合精度时，一块 32 GB 的 V100 可以容纳 1 000 188 个这种合金的原子，等容和等压都可以。四块在等容时可以容纳 3 456 000 个原子，每块 864 000 个。这些是试过的最大规模，已经用了 31 GiB，剩余的显存很少。这些模拟有 220 步，因为重建近邻列表时，占用的显存会增加。

最后一个表是 [MIRAP-X](../simulation/potentials/mirap.md#mirap-x) 的结果，用已发布的模型 `mirap-x-omat`。合金相同，体积不变。GPU 是一个节点的四块 V100-PCIE-32GB，使用带 CUDA 构建的 OpenMPI 4.1.6，矩阵乘法由 cuBLAS 计算。显存是占用最多的那块 GPU 的用量。每个案例运行两次，表中是平均值：

| 原子数 | GPU 数 | X | 显存 |
|---|---:|---:|---:|
| 16,384 | 1 | 1052 | 18.5 GiB |
| 16,384 | 2 | 543 (97 %) | 10.3 GiB |
| 16,384 | 4 | 288 (91 %) | 6.0 GiB |
| 32,000 | 1 | 2283 | 29.7 GiB |
| 32,000 | 2 | 1062 (108 %) | 18.4 GiB |
| 32,000 | 4 | 549 (104 %) | 10.1 GiB |

32 000 个原子时，效率超过 100 %。这是因为一块 GPU 放不下这么多原子的全部中间结果，有一部分要重新计算，而两块 GPU 能全部放下。如果完全不保留中间结果（`MDAPY_MIRAP_KEEP=0`），这 32 000 个原子在 1、2 和 4 块 GPU 上分别需要 4.7、3.4 和 2.6 GiB，每步用 2962、1502 和 776 ms。这几个案例只运行了一次。

### 测量方法 { #how-it-was-measured_1 }

- **与 KOKKOS 的比较**在能量守恒的条件下进行，skin 为 1 Å。MDAPY 先在一块 GPU 上模拟 50 步，两个程序都从这个状态出发，对 300 步计时。对于 EAM、Lennard-Jones 和 Morse，KOKKOS 用全近邻列表，不使用牛顿第三定律；Stillinger–Weber 和 Tersoff 需要该定律，所以使用它，并用半近邻列表。
- **NEP** 从 600 K 开始，以 2 fs 的时间步长模拟 30 步。然后从得到的状态出发，对随后的 100 步计时。
- **一块 GPU 上的 MIRAP** 用开发中的 MDAPY 2.4 在恒定温度下模拟。先模拟 200 步，再计时至少 100 步。
- **多块 GPU 上的 MIRAP** 在 600 K 的恒定温度下模拟，时间步长 1 fs。S 到 XL 先模拟 100 步，然后计时三次，每次 100 步，XL 每次 40 步，表中是中位数。X 先模拟 20 步，再计时 20 步，不保留中间结果时计时 10 步。

### 运行 { #running-it_1 }

脚本是源码仓库中的 `benchmarks/gpus.py`，它运行 `benchmarks/gpu.py` 的一个案例。命令 `start` 把两个程序共同的起始原子和 LAMMPS 的输入写入一个文件夹，势函数的文件也放在这个文件夹中。命令 `mdapy` 在你启动的那些进程上给 MDAPY 计时：

```bash
python benchmarks/gpus.py start eam 80 potentials
srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix \
    python benchmarks/gpus.py mdapy eam mixed potentials
cd potentials && srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix \
    lmp -k on g 4 -sf kk -pk kokkos neigh full newton off -in in.run
```

<!-- translated from 1fad304c9f8e -->
