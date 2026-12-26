# 平面波 DFT

本页比较 MDAPY 的[平面波 DFT](../dft/dft.md) 和 Quantum ESPRESSO 的 `pw.x`。两者对同样的四个晶胞计算基态、力和应力。MDAPY 在一块 GPU 上运行，`pw.x` 在同样的 GPU 上和一整个 CPU 节点上运行。后面几节给出 MDAPY [在多块 GPU 上](#on-several-gpus)的时间，以及它需要的[显存](#memory)。

两个程序使用相同的晶胞、赝势、截断能、k 点网格、展宽、能带数、初始磁矩和泛函。泛函是 Quantum ESPRESSO 的 PBE（`"pbe_pw"`）。

| 案例 | 原子数 | 赝势 | 截断能 (Ha) | 密度截断能 (Ha) | k 点 | 能带数 | 展宽、自旋 |
|---|---:|---|---:|---:|---|---:|---|
| Si64 | 64 | PseudoDojo 0.4，模守恒 | 18 | 72 | 2 × 2 × 2，8 | 141 | 无 |
| Si216 | 216 | PseudoDojo 0.4，模守恒 | 18 | 72 | Γ | 476 | 无 |
| W54 | 54 | PseudoDojo 0.4，模守恒，价电子含 5s 和 5p | 37 | 148 | 2 × 2 × 2，8 | 454 | Marzari–Vanderbilt，0.01 Ha |
| Fe54 | 54 | pslibrary 1.0.0，PAW，价电子含 3s 和 3p | 35.5 | 248 | 2 × 2 × 2，8 | 519 | Gaussian，0.01 Ha；每原子 2.5 μB |

截断能是 PseudoDojo 的“normal”建议值，以及 pslibrary 文件建议的最小值。能带数是 MDAPY 的默认值，`pw.x` 用同样的数目。

## 结果 { #results }

计算使用 Aalto 大学 Triton 集群的节点，分别有：一块 NVIDIA A100-SXM4-80GB；一块 NVIDIA H100 80GB HBM3；一块 NVIDIA GH200 144G HBM3e（配 Grace 处理器，aarch64）；两颗各有 64 核的 AMD EPYC 7713。

- MDAPY 来自 2026 年 11 月的分支 `dft`，用 CUDA 12.6.2 和 GCC 13.3.0 构建，在 GH200 上用 conda-forge 的 CUDA 12.9 和 GCC 14 构建。
- 在 GPU 上运行的是 Quantum ESPRESSO 7.6，一块 GPU 上一个 MPI 进程。它是为这次比较用 NVIDIA HPC SDK 23.9 构建的（CUDA Fortran 和 OpenACC，cuFFT、cuBLAS 和 cuSOLVER）。
- 在 CPU 上运行的是 Quantum ESPRESSO 7.2，有 128 个 MPI 进程，按 k 点分组（pool），每个 k 点一组。它是集群提供的版本，使用 OpenBLAS、FFTW 和 ScaLAPACK。

![MDAPY 和 Quantum ESPRESSO 对四个案例计算基态、力和应力的时间](images/dft.png)

*整个计算的时间，从开始到得到力和应力，越低越快。Si216 只有 Γ 点，两个程序在这里都使用实波函数。对于 Fe54，Quantum ESPRESSO 使用它的局域 Thomas–Fermi 屏蔽，在试过的混合方式中只有这一种收敛。*

### 时间 { #times }

这些计算是在 2026 年 11 月做的。此后，有自旋时混合参数的默认值已经改变，所以现在 Fe54 需要的步数可能不同。

表中列出一次计算的时间（秒）、自洽的步数、每一步的时间，以及自由能与 H100 上 MDAPY 的结果之差。

| 案例 | 运行 | 步数 | 时间 (s) | 每步 (s) | ΔE (meV/atom) |
|---|---|---:|---:|---:|---:|
| Si64 | Quantum ESPRESSO 7.2，128 核 | 13 | 44.6 | 3.43 | -0.001 |
| Si64 | Quantum ESPRESSO 7.6, A100 | 13 | 20.6 | 1.58 | 0.000 |
| Si64 | MDAPY, A100 | 9 | 11.8 | 1.31 | 0.000 |
| Si64 | Quantum ESPRESSO 7.6, H100 | 13 | 14.3 | 1.10 | 0.000 |
| Si64 | MDAPY, H100 | 9 | 7.9 | 0.87 | 0.000 |
| Si64 | MDAPY, GH200 | 9 | 6.5 | 0.73 | 0.000 |
| Si216 | Quantum ESPRESSO 7.2，128 核 | 18 | 103.5 | 5.75 | -0.001 |
| Si216 | Quantum ESPRESSO 7.6, A100 | 18 | 17.7 | 0.98 | 0.000 |
| Si216 | MDAPY, A100 | 12 | 11.1 | 0.93 | 0.000 |
| Si216 | Quantum ESPRESSO 7.6, H100 | 18 | 10.7 | 0.59 | 0.000 |
| Si216 | MDAPY, H100 | 12 | 8.2 | 0.68 | 0.000 |
| Si216 | MDAPY, GH200 | 12 | 6.5 | 0.54 | 0.000 |
| W54 | Quantum ESPRESSO 7.2，128 核 | 34 | 833.2 | 24.51 | -0.003 |
| W54 | Quantum ESPRESSO 7.6, A100 | 34 | 254.0 | 7.47 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, local-TF 0.3, A100 | 12 | 99.8 | 8.31 | 0.000 |
| W54 | MDAPY, A100 | 10 | 72.7 | 7.27 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, H100 | 34 | 170.5 | 5.02 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, local-TF 0.3, H100 | 12 | 66.4 | 5.53 | 0.000 |
| W54 | MDAPY, H100 | 10 | 38.6 | 3.86 | 0.000 |
| W54 | MDAPY, GH200 | 10 | 32.2 | 3.22 | 0.000 |
| Fe54 | Quantum ESPRESSO 7.2，128 核 | 30 | 867.5 | 28.92 | +0.220 |
| Fe54 | Quantum ESPRESSO 7.6, A100 | 31 | 376.4 | 12.14 | +0.112 |
| Fe54 | MDAPY, A100 | 31 | 254.2 | 8.20 | 0.000 |
| Fe54 | Quantum ESPRESSO 7.6, H100 | 31 | 288.8 | 9.32 | +0.112 |
| Fe54 | MDAPY, H100 | 31 | 138.0 | 4.45 | 0.000 |
| Fe54 | MDAPY, GH200 | 31 | 120.9 | 3.90 | 0.000 |

### 结果说明 { #what-they-show }

- **在同一块 GPU 上**，MDAPY 达到基态的速度是 Quantum ESPRESSO 7.6 的 1.3 到 2.1 倍。这里取的是试过的 `pw.x` 混合方式中较快的一种：

    | 案例 | A100 | H100 |
    |---|---:|---:|
    | Si64 | 1.8 | 1.8 |
    | Si216 | 1.6 | 1.3 |
    | W54 | 1.4 | 1.7 |
    | Fe54 | 1.5 | 2.1 |

    对于 W54，图中是使用默认混合方式的 `pw.x`。与它相比，MDAPY 的速度在 A100 上是 3.5 倍，在 H100 上是 4.4 倍。
- **每一步的时间**：对于硅和钨，使用默认混合方式的 `pw.x` 每一步的时间是 MDAPY 的 0.9 到 1.3 倍。对于使用 `local-TF` 的 W54，在 A100 上是 1.1 倍，在 H100 上是 1.4 倍；对于有自旋的 PAW 铁，是 1.5 和 2.1 倍。
- **步数**：四个案例中有三个是 MDAPY 的步数较少。对于 Si64，MDAPY 需要 9 步，`pw.x` 需要 13 步；对于 Si216，分别是 12 步和 18 步。对于 W54，MDAPY 需要 10 步，`pw.x` 用默认设置需要 34 步，用 `mixing_mode = 'local-TF'` 和 `mixing_beta = 0.3` 需要 12 步。对于 Fe54，两者在 GPU 上都需要 31 步，但 `pw.x` 只有用局域 Thomas–Fermi 屏蔽时才收敛：它的默认混合（`'plain'`，不带屏蔽）在系数为 0.7 时发散，为 0.3 时 100 步以后仍未收敛。MDAPY 用 Pulay 方法混合密度，采用 Kresse 和 Furthmüller 的度规，以及 Kerker 预条件子。
- **与一个 CPU 节点相比**，即用 128 个核运行 Quantum ESPRESSO 7.2，MDAPY 的速度在一块 A100 上是 3.4 到 11 倍，在一块 H100 上是 6 到 22 倍。
- **不同的 GPU 之间**，MDAPY 在 H100 上的速度是 A100 上的 1.4 到 1.9 倍，在 GH200 上是 H100 上的 1.1 到 1.3 倍。
- **能量**：对于硅和钨，与 Quantum ESPRESSO 7.6 一致，相差在每原子 1e-3 meV 以内；在两者都使用实波函数的 Γ 点也是如此。对于铁，相差每原子 0.11 meV。原因是有自旋的 PBE 的关联部分中的一个常数：γ 在 Quantum ESPRESSO 中取 0.031091，而在 PBE 中是 (1 − ln 2)/π²。它的能量因此每个铁原子相差 4e-6 Ha。[测试](../dft/verification.md#the-calculator-against-quantum-espresso)考虑了这个差别，这时两个程序一致到 1e-7 Ha。
- **其他版本和常数**：对于这个 PAW 铁，Quantum ESPRESSO 7.2 与 7.6 还相差每原子 0.1 meV。如果用 `"pbe"`，即采用 libxc 的常数，MDAPY 的能量会移动每原子 0.01 到 0.25 meV。

## 多块 GPU { #on-several-gpus }

使用参数 `comm` 时，几个进程共同计算一个构型，每个进程用自己的一块 GPU（[多块 GPU](../dft/gpus.md#many-gpus)）。它们分担自旋与 k 点的各个组合。下面的时间在一个有四块 NVIDIA Tesla V100-PCIE-32GB 的节点上测得，进程由 PyPI 上的 MPICH 5.0.2 的 `mpiexec` 启动：

| 案例 | 自旋与 k 点的组合数 | 1 GPU (s) | 2 GPU (s) | 4 GPU (s) | 4 块的加速比 |
|---|---:|---:|---:|---:|---:|
| W54 | 8 | 155.3 | 81.4 | 43.8 | 3.5 |
| Fe54 | 16 | 548.8 | 295.8 | 171.4 | 3.2 |

能量到打印出的最后一位（1e-6 eV）都相同。加速比小于 GPU 数，因为有些工作每个进程都要完整地做一遍：网格上的密度、混合，以及使用 PAW 时每个原子的单中心项。

### 能带组 { #band-groups }

在 Γ 点，没有自旋的晶胞只有一个自旋与 k 点的组合。这时，各进程组成一个能带组，分担能带的平面波。下面两个表是金刚石结构的硅，每个原子随机移动，沿每个轴的位移服从标准差为 0.02 Å 的正态分布，使用 PseudoDojo 0.4 的模守恒赝势，截断能 300 eV。每次计算从自由原子的密度出发，得到能量和力。显存是计算的数组在第一个进程的 GPU 上占用的最大值。

在有四块 NVIDIA Tesla V100-PCIE-32GB 的节点上，使用 Open MPI 5.0.3：

| 原子数 | 1 GPU (s) | 2 GPU (s) | 4 GPU (s) | 每块 GPU 的显存 (GiB)，1 / 2 / 4 |
|---:|---:|---:|---:|---|
| 216 | 12.8 | 8.8 | 7.5 | 5.6 / 4.1 / 2.9 |
| 512 | 80.3 | 48.9 | 34.9 | 26.7 / 17.0 / 11.4 |

在一个 Grace 节点的两块 NVIDIA GH200 144G HBM3e 上，使用 conda-forge 的 Open MPI：

| 原子数 | 1 GPU (s) | 2 GPU (s) | 每块 GPU 的显存 (GiB)，1 / 2 |
|---:|---:|---:|---|
| 216 | 3.0 | 2.6 | 5.6 / 4.1 |
| 512 | 15.2 | 10.3 | 26.4 / 16.7 |
| 1000 | 131.8 | 78.2 | 96.2 / 57.9 |

能量到打印出的最后一位都相同。

在这些计算中，各 GPU 之间直接传递组内的数据。如果数据经过 CPU，512 个原子时，两块 V100 需要 68.9 s，四块需要 56.0 s；1000 个原子时，两块 GH200 需要 139.3 s。

对于 216 个原子，第二块 GPU 帮助很小，因为有些工作没有分担：网格上的密度、混合，以及本征求解器中的小本征值问题，它们由第一个进程替所有进程求解。

## 显存 { #memory }

本节说明，对于训练集中那样的晶胞，DFT 需要多少显存：

- fcc 铝，600 eV，kspacing 为 0.15 1/Å；
- 有自旋的 bcc 铁（每原子 3 μB），900 eV，kspacing 为 0.2 1/Å。

两者都使用 0.25 eV 的 Marzari–Vanderbilt 展宽，以及 PseudoDojo 0.4 的模守恒赝势。在每个晶胞中，每个原子都移动 0.05 Å，盒子的应变最大为 1 %，因此只有时间反演能减少 k 点的数目。

表中有两种显存。“使用中”是 DFT 的数组的峰值，即它的内存池用量的最高值。“GPU 上”是设备上所有已用显存的峰值，包括 CUDA 上下文和各个库，每 0.2 s 查询一次。

第一个表在 GH200 上用 GPU 厂商的库（`kernels="vendor"`）测得。每一行都是用一个计算器依次计算的三个晶胞中的第二个，只有 Fe54 例外，它是所在进程中唯一的晶胞：

| 晶胞 | k 点 × 自旋 | 能带数 | 网格 | 使用中 (GiB) | GPU 上 (GiB) | 时间 (s) |
|---|---|---:|---|---:|---:|---:|
| Al4 | 666 × 1 | 10 | 36 × 36 × 36 | 0.4 | 4.4 | 4.6 |
| Al32 | 112 × 1 | 58 | 72 × 72 × 64 | 2.4 | 3.5 | 31.7 |
| Al32，混合精度 | 112 × 1 | 58 | 72 × 72 × 64 | 2.6 | 3.8 | 30.6 |
| Al108，Γ | 1 × 1 | 195 | 96 × 100 × 100 | 2.6 | 3.6 | 2.4 |
| Al108 | 36 × 1 | 195 | 96 × 100 × 100 | 10.3 | 11.4 | 92.4 |
| Fe16 | 112 × 2 | 154 | 60 × 60 × 60 | 6.4 | 7.8 | 87.6 |
| Fe16，混合精度 | 112 × 2 | 154 | 60 × 60 × 60 | 6.8 | 8.5 | 80.8 |
| Fe54 | 36 × 2 | 519 | 90 × 90 × 90 | 25.0 | 26.8 | 254.2 |

下一个表是同时计算几个晶胞的情况，它们在同一个进程的几个线程中，每个线程有自己的计算器：

| 同时的晶胞 | GPU | 使用中 (GiB) | GPU 上 (GiB) |
|---|---|---:|---:|
| 2 个 Al32 | GH200 | 4.8 | 6.4 |
| 4 个 Al32 | GH200 | 9.7 | 13.7 |
| 8 个 Al32 | GH200 | 19.2 | 23.7 |
| 2 个 Al108 | GH200 | 20.4 | 22.0 |
| 4 个 Al108 | GH200 | 40.6 | 44.2 |
| 8 个 Al32 | 32 GB 的 V100 | 19.2 | 20.3 |
| 16 个 Al32，其中 8 个内存不足 | 32 GB 的 V100 | 31.2 | 31.7 |

- **能带**：如果晶胞有很多 k 点，那么每个 k 点和自旋的能带占用大部分显存。Al108 的 10.3 GiB 中约有 6.2 GiB，Fe54 的 25 GiB 中有 21 GiB。在 Γ 点，Al108 只有一个 k 点，能带是实的，平面波只有一半，所以需要的显存是使用 k 点网格时的四分之一。
- **CUDA 上下文和厂商库**占用 GPU 上其余的显存。上下文在 GH200 上约占 0.55 GiB，在 V100 上占 0.3 GiB。每个求解 k 点的主机线程还需要一个 cuSOLVER 句柄（在 GH200 上 0.28 GiB，在 V100 上 0.04）和两个 cuBLAS 句柄（在 GH200 上各 0.06 GiB，在 V100 上各 0.008）。Al4 使用八个这样的线程，所以库需要 3.4 GiB，而数组只需要 0.4 GiB。
- **混合精度**需要的显存比双精度多 5 到 10 %。
- **同时计算几个晶胞**时，需要的显存是各晶胞之和。八个 Al32 可以放进一块 32 GB 的 V100。十六个的数组需要 38 GiB，其中八个因显存不足而失败。十六个 Al4 的数组需要 6.2 GiB，在 V100 上共占 13.8 GiB。
- **计算结束后**，内存池保留各步用过的显存，把其余的还给设备。同时计算八个 Al32 以后，它保留 2.4 GiB；如果随后在同一个进程中计算 Γ 点的 Al108，GPU 上占用 3.5 GiB。
- **Fe54** 在 kspacing 为 0.2 1/Å 时需要 25 GiB，其中 21 GiB 是能带：k 点与自旋的 72 个组合，每个有 519 条能带。无论怎样管理显存，这都超过了 12 GB 显存的 GPU。用 MDAPY 自己的计算内核时，Fe54 的两种较小的计算可以放进这样的 GPU，即一块 RTX A2000。用 2 × 2 × 2 的网格（8 个 k 点）时，数组需要 8.6 GiB，内存池为 9.4 GiB。对于完美晶体，对称性把 0.2 1/Å 的 k 点减少到 10 个，这时数组需要 9.8 GiB，内存池为 10.5 GiB。

## 测量方法 { #how-it-was-measured }

本节说明与 Quantum ESPRESSO 的比较。

- **晶胞**：硅（a = 5.431 Å）的 2 × 2 × 2 和 3 × 3 × 3 个立方晶胞，以及 bcc 钨（3.17 Å）和 bcc 铁（2.83 Å）的 3 × 3 × 3 个晶胞，都是完美晶体。每个分数坐标随机移动，位移服从标准差为 0.003 的正态分布（种子为 0），这样两个程序都找不到时间反演以外的对称性。
- **收敛**：能量的变化小于 1e-6 eV，并且密度变化的 Hartree 能量低于 1e-7 Ha 时，MDAPY 停止。估计的能量误差低于 1e-8 Ry 时，`pw.x` 停止。
- **混合**：MDAPY 使用当时的默认值：混合系数为 0.7，Kerker 预条件子为 1.5 1/Å，磁化强度的混合系数为 1.6。没有自旋时，现在的[默认值](../dft/dft.md#parameters)与此相同。有自旋时，现在的系数是密度 0.4、磁化强度 1.0。`pw.x` 使用它的默认系数 0.7，对 Fe54 用 0.3 和 `mixing_mode = 'local-TF'`。
- **Si216**：`pw.x` 用 `K_POINTS gamma` 运行，它选用实波函数。用复波函数时，它在 A100 上需要 39.7 s，在 H100 上需要 23.0 s，在 CPU 上需要 240 s。MDAPY 在 Γ 点的能带默认就是实的。
- **时间**：对于 MDAPY，是整个自洽计算的时间，从读取赝势到得到力和应力。对于 `pw.x`，是它的实际运行时间（wall time）。
- **Quantum ESPRESSO 的版本**：在 GPU 上是 7.6，在 CPU 上是 7.2。GPU 的版本需要 NVIDIA HPC SDK，是为这次比较构建的；7.2 则是集群提供的版本，针对它的 CPU 做过优化。

## 运行 { #running-it }

比较所用的脚本是源码仓库中的 `benchmarks/dft_performance.py`。它下载赝势，写出 `pw.x` 的输入文件，运行 MDAPY，读取 `pw.x` 的输出，并画出上面的图：

```bash
python benchmarks/dft_performance.py prepare perf
python benchmarks/dft_performance.py mdapy perf Fe54 a100      # 在 GPU 上计算一个案例
cd perf/qe && mpirun -np 1 pw.x -in Fe54-tf.in > Fe54-tf-a100.out && cd ../..
python benchmarks/dft_performance.py qe perf Fe54 perf/qe/Fe54-tf-a100.out qe-a100
python benchmarks/dft_performance.py report perf
python benchmarks/dft_performance.py figure perf dft.png "qe-a100=QE, A100" "a100=MDAPY, A100"
```

要在多块 GPU 上运行 MDAPY，请为每块 GPU 启动一个进程：

```bash
mpiexec -n 4 python benchmarks/dft_performance.py mdapy perf Fe54 v100-x4 --mpi
```

能带组用 `benchmarks/dft_band_groups.py` 测量。它的第一个参数是每条边上立方晶胞的数目，每个立方晶胞有 8 个原子。每次运行打印一行 JSON：

```bash
mpirun -np 2 python benchmarks/dft_band_groups.py 4 pseudo  # 两块 GPU 上的 Si512
```

显存用 `benchmarks/dft_memory.py` 测量。它需要一个文件夹，其中有 PseudoDojo 的文件 `Al.upf` 和 `Fe.upf`：

```bash
python benchmarks/dft_memory.py pseudo memory.jsonl alone Al4,Al32,Al108_gamma,Al108,Fe16 3
python benchmarks/dft_memory.py pseudo memory.jsonl together Al32 8
python benchmarks/dft_memory.py pseudo memory.jsonl after Al32 8 Al108_gamma
python benchmarks/dft_memory.py report memory.jsonl
```

<!-- translated from 8cad87e8aff2 -->
