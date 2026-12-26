# 训练势函数

本页比较 MDAPY 的 [`train_mirap`](../mlip/training.md) 和 [mirap](https://github.com/mushroomfire/mirap) 的命令 `mirap train`，后者是一个 PyTorch 程序。两者在同一块 GPU 上，用同一个输入文件训练同样的 [MIRAP](../simulation/potentials/mirap.md) 模型。mirap 在运行时先编译模型，这是它最快的方式。

| 案例 | 构型数 | 原子数 | 元素数 | 每步 | 模型 |
|---|---:|---:|---:|---|---|
| UNEP-v1 | 105 464 | 6 886 241 | 16 | 128 个构型 | 不使用成分专家 |
| UNEP-v1 的四分之一 | 26 300 | 1 705 560 | 16 | 32 个构型 | X，不使用成分专家 |
| MatPES | 386 544 | 3 049 029 | 89 | 约 30 000 个原子 | 有 8 组成分专家 |

UNEP-v1 是 [Song 等 (2024)](../reference/references.md#song2024) 的金属及其合金的训练集。MatPES 是 [Kaplan 等 (2025)](../reference/references.md#kaplan2025) 的 r²SCAN 计算的数据集，版本 2025.2，有 89 种元素，遍布整个周期表。约十分之一的构型留出来用于验证，截断半径是 6 Å 和 5 Å。X 档用 UNEP-v1 的四分之一训练，这四分之一是一次随机抽取的，其中留出 2300 个构型，学习率为 1e-3。其他设置都是两个程序共同的默认值。

## 结果 { #results }

训练在一块 NVIDIA Tesla V100-PCIE-32GB（驱动 580.173.02）上运行，使用一颗 Intel Xeon Gold 6134 的 6 个核。S、M 和 L 三档在一个作业中运行，XL 在另一个作业中运行，X 在第三个作业中运行，每个作业都运行两个程序：

- MDAPY 2.4.0a2，用 CUDA 12.6.2 和 GCC 13.3.0 从分支 `mirap-train` 构建，XL 则从 `mirap-train-xl` 构建，X 从 `mirap-train-x` 构建。
- mirap 1.1.0，使用面向 CUDA 12.6 的 PyTorch 2.14.0。

表中列出一个 epoch 的时间，单位是秒。在一个 epoch 中，程序用每个训练构型训练一次，并计算所有构型的误差。显存是程序的数组在 GPU 上占用的最大值。X 档的数值则是驱动程序显示的 GPU 上占用的全部显存。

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

- **一个 epoch**：mirap 所用的时间是 MDAPY 的 1.4 到 1.9 倍，只有 MatPES 上的 S 是 1.1 倍。
- **显存**：mirap 占用的显存是 MDAPY 的 1.9 到 4.4 倍。
- **第一个 epoch**：mirap 需要 141 到 361 s，因为它在这时编译模型。X 档需要 670 s，尽管当时已有先前运行编译好的代码。MDAPY 的第一个 epoch 与其他 epoch 一样快。

## 测量方法 { #how-it-was-measured }

- 每次训练运行五个 epoch，只有 X 档用 MDAPY 运行两个，用 mirap 运行三个。时间取自各程序写出的 `loss.out`。表中是第一个 epoch 之后各 epoch 的中位数，所以 mirap 编译所用的时间不计入。
- 对两个程序，这个时间都不包括：第一个 epoch 之前读取构型，每个 epoch 之后写检查点，以及最后一个 epoch 之后计算最终模型的误差。

## 运行 { #running-it }

脚本是源码仓库中的 `benchmarks/mirap_training.py`。它写出两个程序都读取的输入文件，并运行其中一个程序：

```bash
python benchmarks/mirap_training.py input unep.xyz M unep-M.toml batch_size=128 mole_experts=false
python benchmarks/mirap_training.py input matpes.xyz M matpes-M.toml batch_atoms=30000
python benchmarks/mirap_training.py mdapy unep-M.toml unep-M-mdapy
python benchmarks/mirap_training.py mirap unep-M.toml unep-M-mirap
```

<!-- translated from 150e22ccffec -->
