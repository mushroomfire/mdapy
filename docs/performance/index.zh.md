# 性能

MDAPY 与做同样工作的程序相比有多快。所有比较都在阿尔托大学 Triton 集群的节点上运行，每个页面给出机器、版本、测得的每一个时间以及测量它们的脚本。只有当某个程序给出与 MDAPY 相同的结果时才对它计时。

| 页面 | 比较内容 | 规模 | 机器 |
|---|---|---|---|
| [分析](comparison.md) | MDAPY 与 OVITO、freud 共有的分析 | 4 000 至 200 万原子 | 两颗 Intel Xeon Gold 6248，40 核 |
| [读写文件](files.md) | LAMMPS dump、LAMMPS data 文件和扩展 XYZ，与 OVITO 和 ASE | 4 000 至近 1000 万原子 | 两颗 Intel Xeon Gold 6148，40 核 |
| [构建结构](builders.md) | 铜的单晶和多晶，与 Atomsk | 4 000 至近 1000 万原子 | 两颗 Intel Xeon Gold 6148，40 核 |
| [GPU 上的分子动力学](gpu.md) | 七种势函数，与 LAMMPS 的 KOKKOS 包 | 16 000 至 200 万原子 | 一块 NVIDIA V100，以及一个节点的多块 GPU |
| [多进程分子动力学](mpi.md) | 六种势函数，与 LAMMPS，4 至 40 个进程 | 131 000 至 200 万原子 | 两颗 Intel Xeon Gold 6230，40 核 |
| [平面波 DFT](dft.md) | 四个晶胞算到基态，含力和应力，与 Quantum ESPRESSO | 54 至 216 原子 | NVIDIA A100、H100 和 GH200；两颗 AMD EPYC 7713 |
| [训练势函数](mirap-training.md) | 三种规模的 MIRAP 在两个训练集上的一个 epoch，与 mirap | 105 000 和 387 000 个构型 | 一块 NVIDIA V100 |

这些时间属于各自的机器：分析所用节点的类型与读写文件、构建结构的不同，因此分析的时间不能与后两者比较。

<!-- translated from d4029eceae02 -->
