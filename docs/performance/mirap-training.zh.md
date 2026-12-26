# 训练势函数

[`train_mirap`](../mlip/training.md) 与 [mirap](https://github.com/mushroomfire/mirap)（一个 PyTorch 程序）的 `mirap train`，在同一块 GPU 上从同一个输入文件训练相同的 [MIRAP](../simulation/potentials/mirap.md) 模型。mirap 以编译方式运行，这是它最快的方式。

| 案例 | 构型数 | 原子数 | 元素数 | 每步 | 模型 |
|---|---:|---:|---:|---|---|
| UNEP-v1 | 105 464 | 6 886 241 | 16 | 128 个构型 | 不含专家 |
| UNEP-v1 的四分之一 | 26 300 | 1 705 560 | 16 | 32 个构型 | X 档，不含专家 |
| MatPES | 386 544 | 3 049 029 | 89 | 约 30 000 个原子 | 含 8 个专家 |

UNEP-v1 是 [Song et al. (2024)](../reference/references.md#song2024) 的训练集，包含金属及其合金；MatPES 是 [Kaplan et al. (2025)](../reference/references.md#kaplan2025) 中保留用于训练的 PBE 结构，覆盖整个周期表。用于 X 档的四分之一是一次随机抽取的。十分之一的构型留出，其中四分之一的案例留出 2300 个；截断半径为 6 Å 和 5 Å，X 档的学习率为 1e-3，其他设置取两个程序共同的默认值。

## 结果 { #results }

一块 NVIDIA Tesla V100-PCIE-32GB（驱动 580.173.02）和 Intel Xeon Gold 6134 的 6 个核心；S、M 和 L 在一个作业中，XL 在另一个作业中，X 在第三个作业中，每个作业都运行两个程序：

- MDAPY 2.4.0a2，分支 `mirap-train`（XL 用 `mirap-train-xl`，X 用 `mirap-train-x`），用 CUDA 12.6.2 和 GCC 13.3.0 构建。
- mirap 1.1.0，配合面向 CUDA 12.6 的 PyTorch 2.14.0。

一个 epoch 的时间（秒）：每个训练构型过一遍，并计算全部构型的误差；以及程序数组在 GPU 上占用的最大内存；X 档为驱动显示的全部占用。

| 案例 | 档 | mirap (s) | MDAPY (s) | 比值 | mirap (GiB) | MDAPY (GiB) |
|---|---|---:|---:|---:|---:|---:|
| UNEP-v1 | S | 15.4 | 10.0 | 1.54 | 0.95 | 0.31 |
| UNEP-v1 | M | 32.1 | 17.3 | 1.86 | 1.80 | 0.68 |
| UNEP-v1 | L | 56.1 | 33.8 | 1.66 | 2.84 | 1.34 |
| UNEP-v1 | XL | 90.7 | 64.4 | 1.41 | 4.13 | 2.17 |
| UNEP-v1 的四分之一 | X | 574.8 | 307.9 | 1.87 | 27.8 | 13.7 |
| MatPES | S | 6.2 | 5.7 | 1.08 | 2.42 | 1.22 |
| MatPES | M | 15.6 | 9.9 | 1.57 | 5.48 | 2.13 |
| MatPES | L | 35.6 | 21.1 | 1.69 | 10.20 | 2.92 |
| MatPES | XL | 57.4 | 37.5 | 1.53 | 17.32 | 3.98 |

- **一个 epoch** mirap 用时是 MDAPY 的 1.4 到 1.9 倍，MatPES 上的 S 档为 1.1 倍。
- mirap 在 GPU 上占用的**内存**是 MDAPY 的 1.9 到 4.4 倍。
- mirap 的**第一个 epoch**（它在此期间编译）需 141 到 361 s，X 档在已有先前运行的编译结果时需 670 s；MDAPY 的第一个 epoch 与其他 epoch 用时相同。

## 测量方法 { #how-it-was-measured }

- 每个训练运行五个 epoch；X 档用 MDAPY 运行两个，用 mirap 运行三个。时间取各程序写在其 `loss.out` 中的值，即第一个 epoch（mirap 在其中编译）之后各 epoch 的中位数。
- 两个程序中每个 epoch 后写检查点的时间都不计入该时间，第一个 epoch 之前读取构型和最后一个 epoch 之后最终模型的误差计算也不计入。

## 运行 { #running-it }

比较脚本是源码仓库中的 `benchmarks/mirap_training.py`。它写出两个程序读取的输入文件，并运行其中之一：

```bash
python benchmarks/mirap_training.py input unep.xyz M unep-M.toml batch_size=128 mole_experts=false
python benchmarks/mirap_training.py input matpes.xyz M matpes-M.toml batch_atoms=30000
python benchmarks/mirap_training.py mdapy unep-M.toml unep-M-mdapy
python benchmarks/mirap_training.py mirap unep-M.toml unep-M-mirap
```

<!-- translated from 79ed73ffb0bb -->
