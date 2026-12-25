# 多进程分子动力学

MDAPY 与 LAMMPS 运行同样的等能分子动力学，用 MPI 划分到 4 至 40 个单线程进程上，使用 [GPU 基准测试](gpu.md)中的六种势函数：Zhou 等人的 EAM 和 Morse 势下 600 K 的铜，600 K 下 ADP 的镍，60 K 下 Lennard-Jones 的氩，以及 1000 K 下 Stillinger–Weber 和 Tersoff 的硅，每种约 250 000 和 200 万个原子，Lennard-Jones 为其一半：MDAPY 自身的[多进程](../simulation/processes.md)动力学，以及通过 MDAPY 的 [LAMMPS 计算器](../simulation/potentials/lammps.md)运行的 LAMMPS。两者读取相同的文件：由 `EAM.zhou(["Cu"]).write(path)` 写出的 `eam/alloy` 文件，以及 LAMMPS 的 `Ni.adp`、`Si.sw` 和 `Si.tersoff`。MDAPY 先运行前 50 步（铜和镍步长 2 fs，氩 5 fs，硅 1 fs）；两个程序都从其原子位置和速度开始，使两者都为运动中的原子（而不是完美晶体）建立近邻列表，并对其后的 100 步计时；脚本 `benchmarks/processes.py` 运行它们。

## 结果 { #results }

Aalto 大学 Triton 集群的一个节点，两颗 Intel Xeon Gold 6230，40 核，OpenMPI 4.1.6 和 GCC 12.3.0，进程由 `srun --mpi=pmix` 启动，日期 2026 年 12 月 24 日。开发中的 MDAPY 2.4，用 `pip install .` 构建，skin 为 1 Å；带 MPI 和 MANYBODY 包的 LAMMPS stable_30Sep2026，`newton on`，分别用同样的 1 Å skin 和默认的 2 Å 运行一次。每个时间是三次运行中最好的一次，在同一节点上对所有行分三轮测得。

这些时间只包括时间步本身。两个程序在第一步之前都要做准备：MDAPY 计算力，LAMMPS 建立近邻列表并计算力；零步的运行单独计时并扣除，占 MDAPY 100 步的 1 到 2 %、LAMMPS 的 2 到 6 %。下面的比值取 LAMMPS 两个时间中较快者。

![六种势函数在 4 到 40 个进程上 MDAPY 与 LAMMPS 的速度之比](images/mpi.png)

*MDAPY 与 LAMMPS 的速度之比，即 LAMMPS 较短的每步时间除以 MDAPY 的每步时间：大于 1 时 MDAPY 更快。Lennard-Jones 的原子数为一半。*

### 结果说明 { #what-they-show }

- 六种势函数中有五种，MDAPY 在每一行都更快：EAM 为 LAMMPS 速度的 1.19 到 1.35 倍，Morse 1.20 到 1.33 倍，ADP 1.16 到 1.25 倍，Tersoff 1.05 到 1.17 倍，Stillinger–Weber 1.03 到 1.14 倍。
- Lennard-Jones 在每个进程原子数少时是 LAMMPS 更快：131 072 个原子时，MDAPY 在 16 个进程上为其速度的 0.97，40 个进程上为 0.91。1 048 576 个原子时两者在 40 个进程上相当，其他行 MDAPY 为 1.05 到 1.07 倍。
- LAMMPS 的 OPT 包（未列入表中）在 Lennard-Jones 的每一行都比 MDAPY 快：在两颗 Xeon Gold 6248 的节点上，MDAPY 为其速度的 0.73 到 0.85。
- LAMMPS 自己打印的 loop time（用两种势函数的较小体系、1 Å skin 比较）比这里的时间最多短 9 %。以它为准，EAM 下 MDAPY 为 1.17 到 1.29 倍，Lennard-Jones 在 4、16 和 40 个进程上为 1.02、0.88 和 0.90。
- 在两颗 Xeon Gold 6248 的节点上（两个程序在不同节点上，且 MDAPY 的准备时间保留在其时间中），比值为：EAM 1.13 到 1.30，Morse 1.15 到 1.31，ADP 1.13 到 1.23，Tersoff 1.02 到 1.11，Stillinger–Weber 0.99 到 1.12，Lennard-Jones 0.77 到 1.10，每种的最低值都出现在 40 个进程上。
- Lennard-Jones 在 LAMMPS 中从较小的 skin 获益最大；ADP 在 LAMMPS 中用 2 Å 更快。
- 本页的早期版本显示 MDAPY 为 LAMMPS 速度的 0.66 到 1.12 倍，那是在其对势、EAM 和 ADP 加速之前：见[版本说明](../about/release-notes.md)。
- 每个单线程进程对每对原子和每个三体项只计算一次，与 LAMMPS 的 `newton on` 相同，跨越其子区域边界面的原子对与相邻进程各分一半。

### 时间 { #times }

每步时间（ms），不含运行的准备时间，取三次运行中最好的一次；三次相差超过 5 % 的标 \*。

| 势函数 | 原子数 | 进程数 | MDAPY, 1 Å | LAMMPS, 1 Å | LAMMPS, 2 Å | 较快的 LAMMPS / MDAPY |
|---|---:|---:|---:|---:|---:|---:|
| EAM (Cu) | 256 000 | 4 | 80.3 | 104.1 | 111.5 | 1.30 |
| EAM (Cu) | 256 000 | 16 | 23.1 | 29.7 | 31.0 | 1.29 |
| EAM (Cu) | 256 000 | 40 | 13.0 | 15.5 | 17.0\* | 1.19 |
| EAM (Cu) | 2 048 000 | 4 | 634.6 | 844.4 | 876.5 | 1.33 |
| EAM (Cu) | 2 048 000 | 16 | 178.3 | 240.5 | 249.4 | 1.35 |
| EAM (Cu) | 2 048 000 | 40 | 96.3 | 125.3 | 134.4 | 1.30 |
| Lennard-Jones (Ar) | 131 072 | 4 | 15.2 | 15.9 | 26.0 | 1.05 |
| Lennard-Jones (Ar) | 131 072 | 16 | 4.91 | 4.74\* | 7.37\* | 0.97 |
| Lennard-Jones (Ar) | 131 072 | 40 | 3.29 | 3.01\* | 3.84 | 0.91 |
| Lennard-Jones (Ar) | 1 048 576 | 4 | 126.0 | 133.0\* | 203.4\* | 1.06 |
| Lennard-Jones (Ar) | 1 048 576 | 16 | 36.8 | 39.4 | 58.8 | 1.07 |
| Lennard-Jones (Ar) | 1 048 576 | 40 | 21.9 | 21.8\* | 31.0 | 1.00 |
| Morse (Cu) | 256 000 | 4 | 61.9 | 81.3 | 89.5 | 1.31 |
| Morse (Cu) | 256 000 | 16 | 17.8 | 22.8 | 24.9 | 1.28 |
| Morse (Cu) | 256 000 | 40 | 10.2 | 12.2\* | 12.8\* | 1.20 |
| Morse (Cu) | 2 048 000 | 4 | 489.0 | 629.7 | 688.6 | 1.29 |
| Morse (Cu) | 2 048 000 | 16 | 137.7 | 183.0 | 200.5\* | 1.33 |
| Morse (Cu) | 2 048 000 | 40 | 75.9 | 100.3\* | 107.5\* | 1.32 |
| Stillinger–Weber (Si) | 262 144 | 4 | 78.5 | 87.7 | 87.4 | 1.11 |
| Stillinger–Weber (Si) | 262 144 | 16 | 22.3 | 24.2 | 24.1 | 1.08 |
| Stillinger–Weber (Si) | 262 144 | 40 | 12.3 | 12.7\* | 12.7 | 1.03 |
| Stillinger–Weber (Si) | 2 097 152 | 4 | 627.1 | 716.6 | 716.3 | 1.14 |
| Stillinger–Weber (Si) | 2 097 152 | 16 | 173.9\* | 198.3 | 196.5\* | 1.13 |
| Stillinger–Weber (Si) | 2 097 152 | 40 | 92.6 | 103.0\* | 103.4\* | 1.11 |
| Tersoff (Si) | 262 144 | 4 | 96.7 | 104.7 | 106.2 | 1.08 |
| Tersoff (Si) | 262 144 | 16 | 27.0 | 29.1 | 29.4 | 1.08 |
| Tersoff (Si) | 262 144 | 40 | 14.6 | 15.3 | 15.5\* | 1.05 |
| Tersoff (Si) | 2 097 152 | 4 | 772.0 | 853.0 | 861.7 | 1.10 |
| Tersoff (Si) | 2 097 152 | 16 | 211.5 | 237.7 | 239.7 | 1.12 |
| Tersoff (Si) | 2 097 152 | 40 | 113.4 | 133.1 | 132.4 | 1.17 |
| ADP (Ni) | 256 000 | 4 | 161.3 | 207.0 | 201.3 | 1.25 |
| ADP (Ni) | 256 000 | 16 | 48.2 | 61.8 | 58.6 | 1.22 |
| ADP (Ni) | 256 000 | 40 | 26.7 | 32.6 | 32.1 | 1.20 |
| ADP (Ni) | 2 048 000 | 4 | 1298.7 | 1639.9 | 1502.5 | 1.16 |
| ADP (Ni) | 2 048 000 | 16 | 369.6 | 477.1 | 442.5 | 1.20 |
| ADP (Ni) | 2 048 000 | 40 | 212.1\* | 261.3 | 246.5 | 1.16 |

<!-- translated from acba51dbb0a2 -->
