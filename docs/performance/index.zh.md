# 性能

这些页面把 MDAPY 的速度与做同样工作的其他程序比较。所有测量都在 Aalto 大学 Triton 集群的节点上进行。每一页都写明所用的机器和软件版本，列出时间，并给出测量用的脚本，这样你可以在自己的机器上重复比较。

| 页面 | 比较的内容 | 规模 | 机器 |
|---|---|---|---|
| [分析](comparison.md) | MDAPY 与 OVITO 和 freud 共有的分析 | 4 000 到 200 万个原子 | 两颗 Intel Xeon Gold 6248，40 核 |
| [读写文件](files.md) | LAMMPS dump、LAMMPS data 文件和扩展 XYZ，与 OVITO 和 ASE 比较 | 4 000 到近 1000 万个原子 | 两颗 Intel Xeon Gold 6148，40 核 |
| [构建结构](builders.md) | 铜的单晶和多晶，与 Atomsk 比较 | 4 000 到近 1000 万个原子 | 两颗 Intel Xeon Gold 6148，40 核 |
| [GPU 上的分子动力学](gpu.md) | 七种势函数，与 LAMMPS 的 KOKKOS 包比较；多块 GPU 上的 MIRAP 和 NEP，只有 MDAPY | 4 000 到 840 万个原子 | 一个节点上的一到四块 NVIDIA V100，一块 A100 |
| [多进程分子动力学](mpi.md) | 六种势函数，与 LAMMPS 比较，使用 4 到 40 个进程 | 131 000 到 200 万个原子 | 两颗 Intel Xeon Gold 6230，40 核 |
| [平面波 DFT](dft.md) | 四个晶胞的基态、力和应力，与 Quantum ESPRESSO 比较；多块 GPU 上的时间和显存，只有 MDAPY | 54 到 216 个原子；多块 GPU 上最多 1000 个 | NVIDIA A100、H100、GH200 和 V100；两颗 AMD EPYC 7713 |
| [训练势函数](mirap-training.md) | 四种大小的 MIRAP 在两个训练集上的一个 epoch，与 mirap 比较 | 105 000 和 387 000 个构型 | 一块 NVIDIA V100 |

各页所用的机器不同，所以只能比较同一页中的时间。例如，“分析”一页所用的节点与“读写文件”和“构建结构”两页的不是同一种。

在分析、读写文件和构建结构这三页，先检查一个程序的结果与 MDAPY 的一致，然后才计时。DFT 一页在时间旁边列出了两个程序的能量。

<!-- translated from ec83af263c05 -->
