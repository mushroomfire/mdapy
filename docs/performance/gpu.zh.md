# GPU 上的分子动力学

MDAPY 与 LAMMPS 在一块 NVIDIA GPU 上运行同样的等能分子动力学，对象是 MDAPY 在 [GPU](../simulation/gpu.md) 上具备、且 LAMMPS 的 KOKKOS 包也具备的每种势函数：EAM、Lennard-Jones、Morse、ADP、Stillinger–Weber、Tersoff 和 MEAM，从 16 000 到 200 万原子，混合精度和双精度。

## 结果 { #results }

Aalto 大学 Triton 集群的一个节点：一块 NVIDIA Tesla V100-PCIE-32GB（Volta，驱动 580.173.02）和一颗 Intel Xeon Gold 6134，MEAM 用另一个同类节点。CUDA 12.6.2 和 GCC 13.3.0；开发中的 MDAPY 2.4，用 `-Ccmake.define.MDAPY_CUDA=ON -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=70` 构建；带 KOKKOS、为该 GPU（`Kokkos_ARCH_VOLTA70`）构建的 LAMMPS stable_30Sep2026，构建两次：一次用 `KOKKOS_PREC=mixed`，一次用双精度。

![一块 V100 上 MDAPY 与 LAMMPS KOKKOS 每秒原子步数随原子数的变化](images/gpu.png)

*各自每秒运行的原子步数：越高越快。实线为混合精度，虚线为双精度；KOKKOS 取每个规模下两种近邻列表中较快者。*

### 结果说明 { #what-they-show }

- **混合精度**：MDAPY 在 EAM 上快 1.25 到 1.48 倍，Lennard-Jones 1.09 到 1.39 倍，Morse 1.08 到 1.20 倍，ADP 2.26 到 3.02 倍，MEAM 3.33 到 3.44 倍。对 Stillinger–Weber 和 Tersoff，262 144 原子以内快 1.09 到 1.14 倍，更大体系为 0.98 到 1.04 倍。
- **双精度**：MDAPY 在 ADP 上快 2.27 到 2.64 倍，MEAM 3.25 到 3.33 倍，EAM 1.06 到 1.29 倍，Morse 1.01 到 1.14 倍。Lennard-Jones 在最小体系上快 1.22 倍，其他体系为 0.97 到 1.04 倍。Stillinger–Weber 和 Tersoff 则是 KOKKOS 更快：32 768 原子时 MDAPY 为其速度的 0.97 到 0.99，从 262 144 原子起为 0.76 到 0.85。
- MDAPY 的多体势按固定顺序由各原子对的导数求和得到每个原子的力，因此一次运行可逐位复现；KOKKOS 则用原子操作按线程到达的先后累加。

### 时间 { #times }

每步时间（ms）；KOKKOS 取两种近邻列表中较快者。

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
| 32,768 | 0.25 | 0.28 | 0.33 | 0.32 |
| 262,144 | 1.20 | 1.38 | 1.86 | 1.57 |
| 884,736 | 3.79 | 3.84 | 5.95 | 4.79 |
| 2,097,152 | 9.10 | 8.88 | 14.14 | 11.06 |

#### Si，Tersoff { #si-tersoff }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 32,768 | 0.19 | 0.21 | 0.26 | 0.25 |
| 262,144 | 0.82 | 0.89 | 1.43 | 1.16 |
| 884,736 | 2.49 | 2.58 | 4.52 | 3.52 |
| 2,097,152 | 5.85 | 5.94 | 10.74 | 8.17 |

#### Cu，MEAM { #cu-meam }

| 原子数 | MDAPY，混合精度 | KOKKOS，混合精度 | MDAPY，双精度 | KOKKOS，双精度 |
|---:|---:|---:|---:|---:|
| 32,000 | 2.03 | 6.79 | 2.71 | 8.98 |
| 256,000 | 12.37 | 42.59 | 18.02 | 59.98 |
| 864,000 | 41.14 | 137.07 | 58.70 | 190.70 |
| 2,048,000 | 97.42 | 325.15 | 139.00 | 458.73 |

## 测量方法 { #how-it-was-measured }

- MDAPY 构建晶体，按某一温度赋予速度，等能运行 50 步。MDAPY 和 LAMMPS 都从这些原子和速度开始，对其后的 300 步计时，使两者都为运动中的原子（而不是完美晶体）建立近邻列表，并以相同的频率重建。两者 skin 都为 1 Å，每步检查列表。体系为：600 K、步长 2 fs 的 fcc 铜（EAM、Morse 和 MEAM），600 K、2 fs 的 fcc 镍（ADP），1000 K、1 fs 的金刚石硅（Stillinger–Weber 和 Tersoff），60 K、5 fs 的 fcc 氩（Lennard-Jones）。
- 势函数：铜的 Zhou 等人 EAM，由 MDAPY 写出；Lennard-Jones，ε = 0.0104 eV、σ = 3.40 Å，在 8.5 Å 处截断；Morse，D0 = 0.3429 eV、α = 1.3588 Å⁻¹、r0 = 2.866 Å，在 6.5 Å 处截断；以及 LAMMPS 势函数文件夹中的文件 `Ni.adp`、`Si.sw`、`Si.tersoff` 和 `library.meam` 配 `Cu.meam`。
- LAMMPS 报告其循环时间。MDAPY 的时间是 `run` 的时间，其中还包括计算力并记录开始和结束时的状态。
- KOKKOS 分别用完整近邻列表加关闭牛顿第三定律（其 GPU 默认值）和半列表加开启该定律运行，取较快者。其 Stillinger–Weber、Tersoff 和 MEAM 需要开启该定律，因此只用半列表。

## 运行 { #running-it }

比较脚本是源码仓库中的 `benchmarks/gpu.py`。它运行环境变量指定的 LAMMPS 可执行文件，略去未给出的；`LAMMPS_POTENTIALS` 是 LAMMPS 的势函数文件夹。

```bash
LMP_KOKKOS_MIXED=/path/to/kokkos-mixed/lmp LMP_KOKKOS_DOUBLE=/path/to/kokkos/lmp \
    LAMMPS_POTENTIALS=/path/to/lammps/potentials python benchmarks/gpu.py run --output gpu.json
python benchmarks/gpu.py table gpu.json
python benchmarks/gpu.py plot gpu.json gpu.png
```

## 一个节点上的多块 GPU { #on-several-gpus-of-a-node }

MDAPY 自身的[多进程](../simulation/processes.md#with-a-gpu-each)动力学，每块 GPU 一个 MPI 进程，对比带 KOKKOS 和 MPI 的 LAMMPS，在一个节点的 1、2 和 4 块 GPU 上，混合精度，针对上述案例中最大的体系。

Aalto 大学 Triton 集群的一个节点，有四块 NVIDIA Tesla V100-PCIE-32GB（驱动 580.173.02），两颗 CPU 各经 PCIe 挂两块，没有 NVLink。开发中的 MDAPY 2.4（配 mpi4py）和 LAMMPS stable_30Sep2026 在带 CUDA 构建的 OpenMPI 5.0.3 上运行，使 GPU 内存直接交给 MPI，与 KOKKOS 的默认行为相同。进程由 `srun --mpi=pmix --gpus-per-task=1 --gpu-bind=none` 启动，在本页的节点上它给每个进程分配各自的 GPU，但[并非在每个节点上都如此](../simulation/processes.md#a-gpu-for-each-process)：[下面](#running-it)的命令则可以做到。

| 每步毫秒数 | 原子数 | 1 GPU，MDAPY | KOKKOS | 2 GPU，MDAPY | KOKKOS | 4 GPU，MDAPY | KOKKOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cu，Zhou 等人的 EAM | 2,048,000 | 11.52 | 14.29 | 6.58 | 8.20 | 4.09 | 4.82 |
| Cu，Zhou 等人的 EAM | 8,388,608 | 47.65 | 63.57 | 24.98 | 32.64 | 13.46 | 17.08 |
| Ar，Lennard-Jones | 1,048,576 | 2.34 | 2.60 | 1.62 | 1.72 | 1.18 | 1.15 |
| Cu，Morse | 2,048,000 | 6.73 | 7.73 | 4.26 | 4.50 | 2.73 | 2.74 |
| Si，Stillinger–Weber | 2,097,152 | 9.14 | 8.86 | 5.21 | 4.97 | 3.26 | 3.09 |
| Si，Tersoff | 2,097,152 | 5.84 | 5.94 | 3.73 | 3.51 | 2.46 | 2.27 |

### 结果说明 { #what-they-show_1 }

- 在 4 块 GPU 上，MDAPY 的速度在 EAM 上是 KOKKOS 的 1.18 到 1.27 倍，Morse 1.00，Lennard-Jones 0.97，Stillinger–Weber 0.95，Tersoff 0.92；2 块 GPU 上依次为 1.25 到 1.31、1.06、1.06、0.95 和 0.94。
- 不能直接传输 GPU 内存的 MPI 经主机中转：设 `MDAPY_GPU_AWARE_MPI=0` 时，4 块 GPU 计算 2 048 000 原子的 EAM 每步需 5.32 ms，Lennard-Jones 1.83 ms，Tersoff 3.64 ms。
- NEP（仅 MDAPY）：Song et al. (2024) 的 UNEP-v1 模型计算 600 K 的 fcc 铜，混合精度下，864 000 原子在 1、2 和 4 块 GPU 上每步 26.1、15.1 和 8.9 ms，256 000 原子为 8.1、5.0 和 3.0 ms。

### MIRAP { #mirap }

mirap 的 S、M 和 L 档（不含消息传递层，在 OMat24 上训练），计算混合精度下的 fcc Cr50Co30Ni20，使用一个节点的四块 V100-PCIE-32GB，开发中的 MDAPY 2.4：每步毫秒数，括号中为效率，即单块 GPU 的时间除以多块的时间与块数之积；当每块 GPU 的原子数与单块情形相同时，则直接除以多块的时间。

| 原子数 | GPU 数 | S | M | L |
|---|---:|---:|---:|---:|
| 1,000,188 | 1 | 59.5 | 143.0 | 317.9 |
| 1,000,188 | 2 | 32.1 (93 %) | 74.2 (96 %) | 159.7 (100 %) |
| 1,000,188 | 4 | 17.3 (86 %) | 38.8 (92 %) | 82.2 (97 %) |
| 1,000,188 每块 GPU | 2 | 62.2 (96 %) | 145.7 (98 %) | 323.4 (98 %) |
| 1,000,188 每块 GPU | 4 | 64.8 (92 %) | 150.3 (95 %) | 327.9 (97 %) |
| 256,000 | 1 | 14.5 | 36.2 | 80.0 |
| 256,000 | 2 | 8.6 (84 %) | 20.0 (91 %) | 41.9 (95 %) |
| 256,000 | 4 | 5.4 (68 %) | 11.2 (81 %) | 22.3 (90 %) |

XL 档含一个消息传递层，在相同数据上训练，计算同一合金，同样使用一个节点的四块 V100-PCIE-32GB，运行在带 CUDA 构建的 OpenMPI 4.1.6 上。等压时每步计算维里：

| 原子数 | GPU 数 | XL，等容 | XL，等压 |
|---|---:|---:|---:|
| 256,000 | 1 | 188.3 | 191.3 |
| 256,000 | 2 | 98.7 (95 %) | 100.0 (96 %) |
| 256,000 | 4 | 52.4 (90 %) | 53.7 (89 %) |
| 1,000,188 | 1 | 762.6 | 765.8 |
| 1,000,188 | 2 | 392.6 (97 %) | 394.6 (97 %) |
| 1,000,188 | 4 | 200.7 (95 %) | 203.7 (94 %) |
| 500,000 每块 GPU | 1 | 379.2 | |
| 500,000 每块 GPU | 2 | 386.3 (98 %) | |
| 500,000 每块 GPU | 4 | 398.9 (95 %) | |

MIRAP 的每个案例只运行一次；256,000 原子的等压案例运行两次，表中为平均值。

XL 需要大量内存。混合精度下，一块 32 GB 的 V100 在等容和等压时都可容纳该合金 1,000,188 个原子，四块在等容时可容纳 3,456,000 个，即每块 864,000 个。这是尝试过的最大规模，已占用 31 GiB，余量很小。这些运行有 220 步，因为重建近邻列表时内存会增长。

### 测量方法 { #how-it-was-measured_1 }

上述各表的运行为等能、skin 1 Å：MDAPY 在一块 GPU 上运行 50 步，两个程序都从其原子开始并对 300 步计时。KOKKOS 对 EAM、Lennard-Jones 和 Morse 用完整近邻列表并关闭牛顿第三定律，对需要开启该定律的 Stillinger–Weber 和 Tersoff 用半列表并开启。NEP 从 600 K 起以 2 fs 步长运行 30 步，随后另一次运行从这些原子出发，对接下来的 100 步计时。MIRAP 在 600 K 恒温下、步长 1 fs 运行，先 20 步再计时 100 步（256 000 原子为 200 步）；XL 计时 50 步，但 256 000 原子以及单块 GPU 上的 1 000 188 原子为 100 步，等压时压强为 0 GPa。

### 运行 { #running-it_1 }

源码仓库中的 `benchmarks/gpus.py` 运行 `benchmarks/gpu.py` 的一个案例：`start` 把两个程序起始的原子和 LAMMPS 的输入写入一个放有势函数文件的文件夹，`mdapy` 则在启动它的进程上对 MDAPY 计时：

```bash
python benchmarks/gpus.py start eam 80 potentials
srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix \
    python benchmarks/gpus.py mdapy eam mixed potentials
cd potentials && srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix \
    lmp -k on g 4 -sf kk -pk kokkos neigh full newton off -in in.run
```

<!-- translated from 7b33de1dbf70 -->
