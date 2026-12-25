# 平面波 DFT

MDAPY 的[平面波 DFT](../dft/dft.md) 与 Quantum ESPRESSO 的 `pw.x` 把同样四个构型计算到基态，并给出力和应力：MDAPY 在一块 GPU 上运行，`pw.x` 在同样的 GPU 和一整个 CPU 节点上运行。两者采用相同的晶胞、赝势、截断能、k 点网格、展宽、能带数、初始磁矩和泛函，即 Quantum ESPRESSO 的 PBE（`"pbe_pw"`）。

| 案例 | 原子数 | 赝势 | 截断能 (Ha) | 密度截断能 (Ha) | k 点 | 能带数 | 展宽、自旋 |
|---|---:|---|---:|---:|---|---:|---|
| Si64 | 64 | PseudoDojo 0.4，模守恒 | 18 | 72 | 2 × 2 × 2, 8 | 141 | 无 |
| Si216 | 216 | PseudoDojo 0.4，模守恒 | 18 | 72 | Γ | 476 | 无 |
| W54 | 54 | PseudoDojo 0.4，模守恒，价电子含 5s 和 5p | 37 | 148 | 2 × 2 × 2, 8 | 454 | Marzari–Vanderbilt，0.01 Ha |
| Fe54 | 54 | pslibrary 1.0.0，PAW，价电子含 3s 和 3p | 35.5 | 248 | 2 × 2 × 2, 8 | 519 | Gaussian，0.01 Ha；每原子 2.5 μB |

截断能为 PseudoDojo 的 "normal" 建议值和 pslibrary 文件的建议最小值；能带数为 MDAPY 的默认值，同样给 `pw.x`。

## 结果 { #results }

Aalto 大学 Triton 集群的节点：一块 NVIDIA A100-SXM4-80GB、一块 NVIDIA H100 80GB HBM3 和一块 NVIDIA GH200 144G HBM3e（Grace 处理器，aarch64），以及两颗各 64 核的 AMD EPYC 7713。

- MDAPY：`dft` 分支，用 CUDA 12.6.2 和 GCC 13.3.0 构建（GH200 上用 conda-forge 的 CUDA 12.9 和 GCC 14）。
- GPU 上的 Quantum ESPRESSO 7.6，为本次比较用 NVIDIA HPC SDK 23.9 构建：CUDA Fortran 和 OpenACC，cuFFT、cuBLAS 和 cuSOLVER，一个 MPI 进程用一块 GPU。
- CPU 上的 Quantum ESPRESSO 7.2 为集群提供的版本（OpenBLAS、FFTW 和 ScaLAPACK），128 个 MPI 进程，k 点的 pool 数与 k 点数相同。

![MDAPY 与 Quantum ESPRESSO 对四个案例求基态、力和应力所用时间](images/dft.png)

*整次运行从开始到得出力和应力的时间：越低越快。Si216 只用 Γ 点，两个程序都用实波函数。Quantum ESPRESSO 的 Fe54 用局域 Thomas–Fermi 屏蔽混合，这是其混合方式中唯一收敛的一种。*

### 时间 { #times }

一次运行的时间（秒）、自洽场步数、每步时间，以及自由能相对 H100 上 MDAPY 结果的差。

| 案例 | 运行 | 步数 | 时间 (s) | 每步 (s) | ΔE (meV/atom) |
|---|---|---:|---:|---:|---:|
| Si64 | Quantum ESPRESSO 7.2, 128 核 | 13 | 44.6 | 3.43 | -0.001 |
| Si64 | Quantum ESPRESSO 7.6, A100 | 13 | 20.6 | 1.58 | 0.000 |
| Si64 | MDAPY, A100 | 9 | 11.8 | 1.31 | 0.000 |
| Si64 | Quantum ESPRESSO 7.6, H100 | 13 | 14.3 | 1.10 | 0.000 |
| Si64 | MDAPY, H100 | 9 | 7.9 | 0.87 | 0.000 |
| Si64 | MDAPY, GH200 | 9 | 6.5 | 0.73 | 0.000 |
| Si216 | Quantum ESPRESSO 7.2, 128 核 | 18 | 103.5 | 5.75 | -0.001 |
| Si216 | Quantum ESPRESSO 7.6, A100 | 18 | 17.7 | 0.98 | 0.000 |
| Si216 | MDAPY, A100 | 12 | 11.1 | 0.93 | 0.000 |
| Si216 | Quantum ESPRESSO 7.6, H100 | 18 | 10.7 | 0.59 | 0.000 |
| Si216 | MDAPY, H100 | 12 | 8.2 | 0.68 | 0.000 |
| Si216 | MDAPY, GH200 | 12 | 6.5 | 0.54 | 0.000 |
| W54 | Quantum ESPRESSO 7.2, 128 核 | 34 | 833.2 | 24.51 | -0.003 |
| W54 | Quantum ESPRESSO 7.6, A100 | 34 | 254.0 | 7.47 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, local-TF 0.3, A100 | 12 | 99.8 | 8.31 | 0.000 |
| W54 | MDAPY, A100 | 10 | 72.7 | 7.27 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, H100 | 34 | 170.5 | 5.02 | 0.000 |
| W54 | Quantum ESPRESSO 7.6, local-TF 0.3, H100 | 12 | 66.4 | 5.53 | 0.000 |
| W54 | MDAPY, H100 | 10 | 38.6 | 3.86 | 0.000 |
| W54 | MDAPY, GH200 | 10 | 32.2 | 3.22 | 0.000 |
| Fe54 | Quantum ESPRESSO 7.2, 128 核 | 30 | 867.5 | 28.92 | +0.220 |
| Fe54 | Quantum ESPRESSO 7.6, A100 | 31 | 376.4 | 12.14 | +0.112 |
| Fe54 | MDAPY, A100 | 31 | 254.2 | 8.20 | 0.000 |
| Fe54 | Quantum ESPRESSO 7.6, H100 | 31 | 288.8 | 9.32 | +0.112 |
| Fe54 | MDAPY, H100 | 31 | 138.0 | 4.45 | 0.000 |
| Fe54 | MDAPY, GH200 | 31 | 120.9 | 3.90 | 0.000 |

### 结果说明 { #what-they-show }

- **在同一块 GPU 上**，与 Quantum ESPRESSO 7.6（取这里所试混合方式中较快的一种）相比，MDAPY 达到基态的速度是其 1.3 到 2.1 倍：Si64 在 A100 和 H100 上均为 1.8 倍，Si216 为 1.6 和 1.3 倍，W54 为 1.4 和 1.7 倍，Fe54 为 1.5 和 2.1 倍。对于 W54，若与 `pw.x` 的默认混合方式（即图中所示）相比，则为 3.5 和 4.4 倍。
- **单步**上，`pw.x` 用时对硅和钨为 MDAPY 的 0.9 到 1.3 倍，对带自旋的 PAW 铁为 1.5 到 2.1 倍。
- **步数更少**：MDAPY 用 Kresse 与 Furthmüller 度规下的 Pulay 方法混合密度，并配合 Kerker 预条件子，W54 在 10 步收敛，而 `pw.x` 默认需 34 步，使用 `mixing_mode = 'local-TF'` 和 `mixing_beta = 0.3` 需 12 步；Si64 为 9 步对 13 步，Si216 为 12 步对 18 步。Fe54 两者都用 31 步，`pw.x` 需给定其局域 Thomas–Fermi 屏蔽：其混合系数 0.7 的简单混合发散，0.3 时 100 步后仍未收敛。
- **相对一个 CPU 节点**（128 核运行 Quantum ESPRESSO 7.2），一块 A100 运行 MDAPY 快 3.4 到 11 倍，一块 H100 快 6 到 22 倍。
- GH200 运行 MDAPY 的速度是 H100 的 1.1 到 1.3 倍，H100 是 A100 的 1.4 到 1.9 倍。
- **能量**方面，硅（包括两者都在 Γ 点用实波函数时）和钨与 Quantum ESPRESSO 7.6 一致到每原子 1e-3 meV。铁相差每原子 0.11 meV：Quantum ESPRESSO 带自旋的 PBE 中关联部分的 γ 取 0.031091，而 PBE 的值为 (1 − ln 2)/π²，这使其能量每个铁原子移动 4e-6 Ha；[测试中的比较](../dft/verification.md#the-calculator-against-quantum-espresso)计入这一差别后一致到 1e-7 Ha。对这个 PAW 铁，Quantum ESPRESSO 7.2 与 7.6 还相差每原子 0.1 meV。若用 `"pbe"`（libxc 的常数），MDAPY 的能量会移动每原子 0.01 到 0.25 meV。

## 多块 GPU { #on-several-gpus }

给定 `comm` 时，一个构型的各进程分担自旋与 k 点的组合，每个进程一块 GPU（[多块 GPU](../dft/gpus.md#many-gpus)）。在有四块 NVIDIA Tesla V100-PCIE-32GB 的节点上，进程由 PyPI 上 MPICH 5.0.2 的 `mpiexec` 启动：

| 案例 | 自旋与 k 点的组合数 | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) | 4 块的加速比 |
|---|---:|---:|---:|---:|---:|
| W54 | 8 | 155.3 | 81.4 | 43.8 | 3.5 |
| Fe54 | 16 | 548.8 | 295.8 | 171.4 | 3.2 |

能量到打印的最后一位（1e-6 eV）都相同。进程不分担的部分（网格上的密度、混合，以及 PAW 中每个原子的单中心项）由每个进程完整计算，占用其余的时间。

### 能带组 { #band-groups }

Γ 点的晶胞只有一个组合：其各进程组成一个能带组，分担其能带的平面波。金刚石结构的硅，每个原子按 0.02 Å 的正态抽样移动，PseudoDojo 0.4 模守恒赝势、300 eV，从自由原子出发计算能量和力；内存为第一个进程的 GPU 上运行中数组占用的最大值。在四块 NVIDIA Tesla V100-PCIE-32GB 的节点上，使用 Open MPI 5.0.3：

| 原子数 | 1 GPU (s) | 2 GPUs (s) | 4 GPUs (s) | 每块 GPU 的内存 (GiB), 1 / 2 / 4 |
|---:|---:|---:|---:|---|
| 216 | 12.8 | 8.8 | 7.5 | 5.6 / 4.1 / 2.9 |
| 512 | 80.3 | 48.9 | 34.9 | 26.7 / 17.0 / 11.4 |

在一个 Grace 节点的两块 NVIDIA GH200 144G HBM3e 上，使用 conda-forge 的 Open MPI：

| 原子数 | 1 GPU (s) | 2 GPUs (s) | 每块 GPU 的内存 (GiB), 1 / 2 |
|---:|---:|---:|---|
| 216 | 3.0 | 2.6 | 5.6 / 4.1 |
| 512 | 15.2 | 10.3 | 26.4 / 16.7 |
| 1000 | 131.8 | 78.2 | 96.2 / 57.9 |

能量到打印的最后一位都相同。GPU 之间直接传递组内数据；若改为经过 CPU，512 原子时两块 V100 需 68.9 s、四块需 56.0 s，1000 原子时两块 GH200 需 139.3 s。由第一个进程替所有进程求解的本征求解器小本征值问题、网格上的密度和混合不做分担：216 原子从第二块 GPU 获益很小。

## 内存 { #memory }

训练集晶胞上 DFT 在 GPU 上占用的内存：600 eV、kspacing 0.15 1/Å 的 fcc 铝，900 eV、0.2 1/Å 的带自旋 bcc 铁（每原子 3 μB），0.25 eV 的 Marzari–Vanderbilt 展宽，PseudoDojo 0.4 模守恒赝势，每个晶胞都经扰动（每个原子位移 0.05 Å，盒子应变至多 1 %），使只有时间反演能约化其 k 点。“使用中”是 DFT 数组的峰值，即其内存池的高水位；“GPU 上”是设备上使用内存的峰值（每 0.2 s 查询一次），包含 CUDA 上下文和库。在 GH200 上，使用厂商库（`kernels="vendor"`），为同一计算器上连续三个晶胞中的第二个：

| 晶胞 | k 点 × 自旋 | 能带数 | 网格 | 使用中 (GiB) | GPU 上 (GiB) | 时间 (s) |
|---|---|---:|---|---:|---:|---:|
| Al4 | 666 × 1 | 10 | 36 × 36 × 36 | 0.4 | 4.4 | 4.6 |
| Al32 | 112 × 1 | 58 | 72 × 72 × 64 | 2.4 | 3.5 | 31.7 |
| Al32，混合精度 | 112 × 1 | 58 | 72 × 72 × 64 | 2.6 | 3.8 | 30.6 |
| Al108, Γ | 1 × 1 | 195 | 96 × 100 × 100 | 2.6 | 3.6 | 2.4 |
| Al108 | 36 × 1 | 195 | 96 × 100 × 100 | 10.3 | 11.4 | 92.4 |
| Fe16 | 112 × 2 | 154 | 60 × 60 × 60 | 6.4 | 7.8 | 87.6 |
| Fe16，混合精度 | 112 × 2 | 154 | 60 × 60 × 60 | 6.8 | 8.5 | 80.8 |
| Fe54 | 36 × 2 | 519 | 90 × 90 × 90 | 25.0 | 26.8 | 254.2 |

Fe54 是其进程中第一个也是唯一的晶胞。以下为同一进程的多个线程并排运行，各有自己的计算器：

| 同时的晶胞 | GPU | 使用中 (GiB) | GPU 上 (GiB) |
|---|---|---:|---:|
| 2 Al32 | GH200 | 4.8 | 6.4 |
| 4 Al32 | GH200 | 9.7 | 13.7 |
| 8 Al32 | GH200 | 19.2 | 23.7 |
| 2 Al108 | GH200 | 20.4 | 22.0 |
| 4 Al108 | GH200 | 40.6 | 44.2 |
| 8 Al32 | 32 GB 的 V100 | 19.2 | 20.3 |
| 16 个 Al32，其中 8 个内存不足 | 32 GB 的 V100 | 31.2 | 31.7 |

- 对 k 点多的晶胞，每个 k 点和自旋的**能带**占大部分内存：Al108 的 10.3 GiB 中约占 6.2 GiB，Fe54 的 25 GiB 中占 21 GiB。Γ 点的 Al108 只有一个 k 点、实能带、一半平面波，占用仅为用 k 点网格的 Al108 的四分之一。
- **厂商库**和 CUDA 上下文占 GPU 上的其余部分：上下文在 GH200 上约 0.55 GiB（V100 上 0.3），每个求解 k 点的主机线程还有一个 cuSOLVER 句柄（GH200 上 0.28 GiB，V100 上 0.04）和两个 cuBLAS 句柄（各 0.06 GiB，V100 上 0.008）。Al4 运行八个线程，为 0.4 GiB 的数组占用 3.4 GiB 的库。
- **混合精度**比双精度多占 5 到 10 %。
- **并排运行**时，晶胞占用各自之和。八个 Al32 能放入 32 GB 的 V100；十六个需要 38 GiB 的数组，其中八个内存不足。十六个 Al4 占 6.2 GiB 的数组，在 V100 上占 13.8 GiB。
- **运行结束后**，内存池保留其步骤用过的部分，其余交还设备：同时运行八个 Al32 后保留 2.4 GiB，同一进程随后的 Γ 点 Al108 在 GPU 上占 3.5 GiB。
- kspacing 为 0.2 1/Å 的 **Fe54** 占 25 GiB，无论内存如何管理都超过 12 GB 的 GPU 所拥有的内存：其中 21 GiB 是能带，即 72 个 k 点与自旋的组合，每个有 519 条能带。用 MDAPY 的内核时，在 2 × 2 × 2（8 个 k 点）网格上占 8.6 GiB 的数组、内存池 9.4 GiB，可在 12 GB 的 RTX A2000 上运行；完美晶体的对称性在 0.2 1/Å 下只留下 10 个 k 点，占 9.8 GiB、内存池 10.5 GiB。

## 测量方法 { #how-it-was-measured }

- 晶胞为完美晶体：硅的 2 × 2 × 2 和 3 × 3 × 3 立方晶胞（a = 5.431 Å），bcc 钨（3.17 Å）和 bcc 铁（2.83 Å）的 3 × 3 × 3，每个分数坐标按 0.003 的正态抽样移动（种子 0），使两个程序都找不到时间反演之外的对称性。
- MDAPY 在能量变化小于 1e-6 eV 且密度变化的 Hartree 能量低于 1e-7 Ha 时停止；`pw.x` 在估计的能量误差低于 1e-8 Ry 时停止。
- MDAPY 用默认值混合：残差的 0.7、1.5 1/Å 的 Kerker 预条件子、磁化强度残差的 1.6。`pw.x` 用默认的残差 0.7 混合，Fe54 则用 `mixing_mode = 'local-TF'` 的 0.3。
- Si216：`pw.x` 用 `K_POINTS gamma`，即实波函数；用复波函数时它在 A100 上需 39.7 s，H100 上 23.0 s，CPU 上 240 s。MDAPY 在 Γ 点默认用实能带。
- MDAPY 的时间是自洽场调用整体的时间，从读取赝势到得出力和应力；`pw.x` 的是其实际用时。
- Quantum ESPRESSO 在 GPU 上运行 7.6，在 CPU 上运行 7.2：其 GPU 版本需要 NVIDIA HPC SDK，是为本次比较构建的，而 7.2 是集群针对其 CPU 调优的版本。

## 运行 { #running-it }

比较脚本是源码仓库中的 `benchmarks/dft_performance.py`。它下载赝势，写出 `pw.x` 的输入，运行 MDAPY，读取 `pw.x` 的输出并绘图：

```bash
python benchmarks/dft_performance.py prepare perf
python benchmarks/dft_performance.py mdapy perf Fe54 a100      # one case on the GPU
cd perf/qe && mpirun -np 1 pw.x -in Fe54-tf.in > Fe54-tf-a100.out && cd ../..
python benchmarks/dft_performance.py qe perf Fe54 perf/qe/Fe54-tf-a100.out qe-a100
python benchmarks/dft_performance.py report perf
python benchmarks/dft_performance.py figure perf dft.png "qe-a100=QE, A100" "a100=MDAPY, A100"
```

多块 GPU 时每块一个进程：

```bash
mpiexec -n 4 python benchmarks/dft_performance.py mdapy perf Fe54 v100-x4 --mpi
```

能带组的脚本是 `benchmarks/dft_band_groups.py`，晶胞为 8 个原子乘以其第一个参数的立方，每次运行输出一行 JSON：

```bash
mpirun -np 2 python benchmarks/dft_band_groups.py 4 pseudo  # Si512 on two GPUs
```

内存的脚本是 `benchmarks/dft_memory.py`，需把 PseudoDojo 文件 `Al.upf` 和 `Fe.upf` 放在一个文件夹中：

```bash
python benchmarks/dft_memory.py pseudo memory.jsonl alone Al4,Al32,Al108_gamma,Al108,Fe16 3
python benchmarks/dft_memory.py pseudo memory.jsonl together Al32 8
python benchmarks/dft_memory.py pseudo memory.jsonl after Al32 8 Al108_gamma
python benchmarks/dft_memory.py report memory.jsonl
```

<!-- translated from d14c19b956e3 -->
