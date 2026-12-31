# MIRAP

MIRAP 的全称是 Moment-Invariant Radial–Angular Potential（矩不变径向–角度势），是 MDAPY 主要使用的机器学习势。训练模型用的是另一个程序 [mirap](https://github.com/mushroomfire/mirap)。`MIRAP(path)` 读取它写出的模型文件，在 CPU 或 GPU 上计算能量、力、维里等所有的量。

不一定要自己训练模型。mirap 的通用模型覆盖 89 种元素，有五种大小，可以从 [MIRAP_models](https://github.com/mushroomfire/MIRAP_models) 下载。该选哪一个，见 mirap 文档的 [Pretrained models](https://mushroomfire.github.io/mirap/latest/models/) 一页。想为自己的材料训练模型，可以用 MDAPY 的 [`train_mirap`](../../mlip/training.md)，也可以用 `mirap train`（见 [mirap 的文档](https://mushroomfire.github.io/mirap/)）。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-omat.txt.xz
potential = MIRAP("mirap-m-omat.txt.xz", device="cuda")
aluminum = build_crystal("fcc", 4.04, elements="Al", repeat=10)
result = potential.compute(aluminum, ("energy", "forces", "virial"))
descriptors = potential.descriptors(aluminum)  # (N, D)
```

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | 模型文件，可以不压缩，也可以是 `.xz`、`.gz` 或 `.bz2` 压缩文件 |
| `device` | str | `"cpu"`（默认），或者用 `"cuda"` 在 [GPU](../gpu.md) 上计算 |
| `precision` | str 或 `None` | `"mixed"`（GPU 上的默认值）或 `"double"`。CPU 总是用双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 模型文件 |
| `elements` | str 元组 | 模型的元素，按文件中的顺序 |
| `cutoff` | float64 | 模型中最大的截断半径（Å） |
| `magnetic` | bool | 模型是否需要原子的磁矩 |
| `moment_range` | dict 或 `None` | 磁性模型的训练数据中，每种元素出现过的最大磁矩（μ<sub>B</sub>）。文件中没有这项信息时为 `None` |

| 方法 | 返回值 |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | 与[其他计算器](calculators.md#results)相同的结果。`progress` 和 `cancel` 的用法见[并行](../../structures/parallelism.md#progress-and-cancellation) |
| `descriptors(system, *, neighbors=None, progress=None, cancel=None)` | 原子的描述符，形状为 (N, D)，也就是拟合网络的输入（mirap 的 `"fit"` 层级）：先是每个原子缩放后的不变量，再是每个消息层的特征。即使设了 `device="cuda"`，描述符也总是在 CPU 上计算。[挑选构型](../../mlip/selection.md)等分析会用到它们 |

模型文件的第一行表明模型的种类：`mirap 4` 是普通模型，`mirap 5` 是[磁性模型](#magnetic-models)，`mirap 6` 是 [MIRAP-X 模型](#mirap-x)。

## 体系的模型 { #the-model-of-a-system }

**只用到体系中的元素。** 覆盖 89 种元素的模型有很大的表，而一个体系只需要其中自己那几种元素的部分。`MIRAP` 会略去其余的部分，mirap 用于 LAMMPS 的 `pair_style mirap/kk` 也是这样做的。这样可以节省时间和内存，结果不变。

**成分可能有影响。** 有些模型带有成分专家，它们按体系中各元素的比例混合，方式与 mirap 训练模型时相同。这类模型算出的原子能量与整个盒子的成分有关，所以同样的一组原子，放在成分不同的盒子里，能量也不同。

`MIRAP` 在计算第一个体系时准备好模型，以后只有体系的元素或成分变了，才会重新准备。所以在一段分子动力学模拟中，模型始终不变。在[多个进程](../processes.md#how-the-box-is-split)上也是这样，每个进程用的都是整个盒子的元素和成分。

**准确度。** 用双精度时，能量和力与 mirap 的结果一致，只差舍入误差。在 GPU 上用混合精度时，原子能量与双精度的结果相差不到 1e-5 eV，力相差不到 1e-4 eV/Å。用同样的原子重复计算，不管哪种精度，得到的结果每一位都相同。

**热流。** 用 [Green–Kubo](../../properties/green-kubo.md) 或 [HNEMD](../../properties/hnemd.md) 计算热导率时，模型最多只能有一个消息层。这时原子的维里与 mirap 的相同，可以由它们得到热流。消息层更多时，原子的维里加起来仍然等于总维里，但不能再用来计算热流，所以这两种方法会拒绝这样的模型。在 CPU 上，有消息层的模型只在你要求 `atomic_virials` 时才计算原子的维里，因为在有一个消息层时，这比只算总维里更费时间。

## 蒙特卡洛交换原子 { #monte-carlo-of-swaps }

[蒙特卡洛（MC）交换原子](../swap-monte-carlo.md#with-a-mirap-potential)不断交换不同元素的原子，直到合金中原子的排布达到平衡。它可以用于没有消息层的模型，也就是 mirap 的 S、M 和 L 档，但不能用于磁性模型。

## 磁性模型 { #magnetic-models }

磁性模型的能量不仅与原子的位置有关，还与原子的磁矩有关。所以体系要有 `magmoms` 列，形状为 (N, 3)，单位是 Bohr 磁子。这时还可以计算 `mforces`，也就是每个磁矩受到的场 −∂E/∂**m**，单位是 eV/μ<sub>B</sub>：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP

potential = MIRAP("iron.txt")  # 由磁性模型经 `mirap export` 得到
iron = build_crystal("bcc", 2.8665, elements="Fe", repeat=4)
iron = iron.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(iron), 1)))
result = potential.compute(iron, ("energy", "forces", "mforces"))
```

模型把每个磁矩当作一个矢量，方向和大小都起作用，大小也不必是基态的值。模型不包含自旋轨道耦合，所以晶格不动、所有磁矩一起转动时，能量不变。所有磁矩同时反号时，能量也不变。

**超出训练数据的磁矩。** `moment_range` 说明训练数据中每种元素的磁矩有多大。磁矩超过这个值时，MDAPY 不会拒绝计算，但模型没有学过这种情况。请自己比较两者，尤其是在磁矩大小可以变化的模拟中。如果某种元素的范围是 0，那么它的原子上的 `mforces` 没有任何训练数据作为依据。没有磁矩的原子，在动力学中保持没有磁矩。

**动力学。** 在[自旋-晶格（spin-lattice）MD](../spin-lattice.md) 中，磁矩在模型的场中运动。设 `device="cuda"` 后，整个模拟都在 GPU 上进行。用磁性模型的模拟只使用一个进程。

**在 GPU 上的限制。** 模型中描述磁矩的部分，最多可以有 12 个矢量通道、4 个张量通道、6 个角度通道和 8 个几何通道，阶数不超过 3。mirap 默认的大小依次是 8、2、4 和 4 个通道，阶数不超过 2。GPU 代码针对这个大小做了优化，所以它最快。

## MIRAP-X { #mirap-x }

MIRAP-X 在 MIRAP 的描述符上增加了等变消息层，因此更准确，但也慢得多。它的模型只能在 GPU 上运行，用法与其他 MIRAP 模型一样。已发布的模型可以从 [MIRAP_models 的 1.1 版](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1)下载。你也可以用 [`train_mirap`](../../mlip/training.md) 和 `preset="X"` 训练自己的模型，它会写出模型文件。如果用 mirap 训练，就用 `mirap export model.pt mirap-x.txt` 写成文件，这需要 mirap 1.2.0 或更新的版本。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.simulation import MolecularDynamics

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.1/mirap-x-omat.txt.xz
potential = MIRAP("mirap-x-omat.txt.xz", device="cuda")
nickel = build_crystal("fcc", 3.52, elements="Ni", repeat=12)
with MolecularDynamics(nickel, potential, timestep=0.001) as md:
    md.velocities(300, seed=1)
    md.run(1000, ensemble="nvt", temperature=300)
```

用双精度时，能量、力和维里与 mirap 的结果一致，只差舍入误差。用同样的原子计算两次，结果也只差舍入误差，但不是每一位都相同。自己训练 MIRAP-X 模型时，请采用与已发布的模型相同的大小：64 个通道、4 个头（heads），展开的最高阶数（degree 和 order）都是 4。其他大小的模型，MDAPY 不能计算。

**显存。** 为了节省时间，MDAPY 会把中间结果尽量留在 GPU 的空闲显存里，放不下的部分用到时再重新计算。这些都不需要你设置。体系占满显存时，速度大约是小体系的四分之三，结果相同，只差舍入误差。

**矩阵乘法。** 三分之二的时间花在矩阵乘法上。在 Linux 上使用 NVIDIA GPU 时，MDAPY 如果能找到 cuBLAS 库，就用它来计算。这个库可以是进程中已经加载的，可以在库路径中（来自 CUDA 工具包），也可以来自 `nvidia-cublas-cu12` 包。其他情况下，包括在 Windows 上，MDAPY 都用自己的内核。在 V100 上，模拟只会多用 1 到 3 % 的时间，所以不需要安装 cuBLAS。在 AMD GPU 上，MDAPY 使用本机 ROCm 中的 hipBLAS 和 rocBLAS，MIRAP 的其他档也是如此。完整安装的 ROCm 包含这两个库；没有它们时，模拟用时会更长。

这两项都可以用环境变量调整，MDAPY 在准备模型时读取它们：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `MDAPY_MIRAP_KEEP` | `1` | 保留多大比例的中间结果，取 0 到 1，但不会超出空闲显存。`0` 占用的显存最少，适合与其他程序共用一块 GPU 的情况 |
| `MDAPY_MIRAP_BLAS` | `1` | 设为 `0` 时，不用 cuBLAS（在 AMD GPU 上是 rocBLAS），改用 MDAPY 自己的矩阵乘法 |
| `MDAPY_MIRAP_TF32` | `0` | 设为 `1` 时，在混合精度下，cuBLAS 用尾数为 10 位的 TF32 格式计算乘法。这样更快，但精度较低，而且需要 Ampere 或更新的 GPU。没有 cuBLAS 时不起作用 |

**多个进程共用一块 GPU。** 同一个分子动力学模拟或能量最小化的各个进程会平分这块 GPU 的显存。在多个进程上运行的并行回火、`neb` 和路径积分不会这样做。如果它们的进程共用一块 GPU，请把 `MDAPY_MIRAP_KEEP` 设得更小，或设为 `0`。

**不支持的功能。** Green–Kubo 和 HNEMD 会拒绝 MIRAP-X 模型，因为它的原子维里只保证加起来等于总维里，不能用来计算热流。蒙特卡洛交换原子和 `descriptors` 也不能用于这类模型。

**多块 GPU。** 模拟可以在[多个进程](../processes.md#with-a-gpu-each)上运行，每个进程用一块 GPU，结果相同，只差舍入误差。每块 GPU 只为自己那部分盒子中的原子计算各层。它还需要这部分周围的原子的副本，也就是幽灵原子，范围是截断半径（已发布的模型是 6 Å）再加 skin。在每一层之前，各块 GPU 交换幽灵原子的特征。中间结果也分摊到各块 GPU 上，所以显存能放下更多。体系有 16,384 个原子时，每一步在一块 V100 上用 1052 ms，两块用 543 ms，四块用 288 ms。占用的显存也列在[性能页](../../performance/gpu.md#mirap)中。

## 错误 { #errors }

文件格式不对或无法解压时，`MIRAP` 抛出 [`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError)。读取 MIRAP-X 模型却没有设 `device="cuda"`，或者文件不存在时，抛出 `InvalidParameter`；文件不存在时，这个异常同时也是 `FileNotFoundError`。

体系没有 `element` 列，或者用磁性模型时没有 `magmoms` 列，`compute` 会抛出 `MissingProperty`。在下面几种情况会抛出 `InvalidParameter`：

- 体系中有模型不包含的元素；
- 磁矩不是有限的矢量；
- 某种元素在训练数据中从来没有磁矩（在 `moment_range` 中为 0），体系却给了它磁矩；
- 磁性模型或 MIRAP-X 模型太大，超出了上面说的 GPU 限制。

在 CPU 上，[`Overlay`](overlay.md) 可以包含 MIRAP，在 GPU 上不行。

!!! quote "请引用"
    [Wu 等 (2026)](../../reference/references.md#wu2026mirap)，以及所用模型的论文。

<!-- translated from 9873c374c0cd -->
