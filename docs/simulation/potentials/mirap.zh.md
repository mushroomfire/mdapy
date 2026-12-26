# MIRAP

`MIRAP(path)` 读取 [mirap](https://github.com/mushroomfire/mirap) 的模型，即 Moment-Invariant Radial–Angular Potential（矩不变量径向–角度势），读取的是 mirap 写出的模型文件（首行为 `mirap 4`，[磁性模型](#magnetic-models)为 `mirap 5`，[MIRAP-X 模型](#mirap-x)为 `mirap 6`），并在 CPU 或 GPU 上计算全部性质。mirap 面向 89 种元素的通用模型有五种大小，发布在 [MIRAP_models](https://github.com/mushroomfire/MIRAP_models) 的 releases 中；应选哪一个见 mirap 的 [Pretrained models](https://mushroomfire.github.io/mirap/latest/models/)。你自己的模型可由 [`train_mirap`](../../mlip/training.md) 或 `mirap train` 得到（见 [mirap 的文档](https://mushroomfire.github.io/mirap/)）。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-omat.txt.xz
potential = MIRAP("mirap-m-omat.txt.xz", device="cuda")
aluminium = build_crystal("fcc", 4.04, elements="Al", repeat=10)
result = potential.compute(aluminium, ("energy", "forces", "virial"))
descriptors = potential.descriptors(aluminium)  # (N, D)
```

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | 模型文件，未压缩或以 `.xz`、`.gz` 或 `.bz2` 压缩 |
| `device` | str | `"cpu"`，或用 `"cuda"` 在 GPU 上计算：见[在 GPU 上](../gpu.md) |
| `precision` | str 或 `None` | 在 GPU 上为 `"mixed"`（默认）或 `"double"`；CPU 只以双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 模型文件 |
| `elements` | str 元组 | 模型的元素，按文件中的顺序 |
| `cutoff` | float64 | 模型最大的截断半径，单位 Å |
| `magnetic` | bool | 模型是否接受原子的磁矩 |
| `moment_range` | dict 或 `None` | 磁性模型中每种元素在训练数据里的最大磁矩，单位 μ<sub>B</sub>；文件未说明时为 `None` |

| 方法 | 返回值 |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | 同所有计算器，并支持[并行](../../structures/parallelism.md#progress-and-cancellation)中的 `progress=` 和 `cancel=` |
| `descriptors(system, *, neighbors=None, progress=None, cancel=None)` | 每个原子的 (N, D) 描述符，即拟合网络的输入（mirap 的 `"fit"` 层级）：每个原子经缩放的不变量，随后是每个消息层的特征；在 CPU 上计算，GPU 上的计算器也是如此。[挑选构型](../../mlip/selection.md)和其他描述符分析使用它们 |

## 体系的模型 { #the-model-of-a-system }

体系从多元素模型中取出自身元素的模型，与 mirap 的 LAMMPS `pair_style mirap/kk` 做法相同：去掉其他元素的表，这只改变耗时和内存，不改变任何结果。带成分专家的模型按体系中各元素的比例混合专家，与 mirap 训练时一致：同样的原子放在另一种成分的盒子中，能量会不同。`MIRAP` 在第一个体系到来时构建模型，只有当体系的元素或成分改变时才重新构建；一次分子动力学运行从头到尾使用同一模型。在[多个进程](../processes.md)上（每个进程一块 GPU 或用 CPU），每个进程用全部原子的模型（专家按整个盒子的成分混合）计算自己区块中的原子和周围的幽灵原子，结果与单进程运行一致到力的舍入误差。幽灵原子取到“截断半径与各消息层截断半径之和”的两倍以内，在 GPU 上（[MIRAP-X](#mirap-x) 除外）只取一个截断半径：沿被切分的每个矢量方向，盒子厚度必须大于该距离加 skin。

能量和力与 mirap 双精度结果一致到舍入误差。在 GPU 混合精度下，原子能量与双精度相差在 1e-5 eV 以内，力在 1e-4 eV/Å 以内。两种精度下，对同样原子的每次运行都给出逐位相同的结果。

原子维里之和等于总维里。最多一个消息层时，它们就是 mirap 的原子维里并给出热流，因此 [Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 接受该模型；消息层更多时则不给出，这两种方法拒绝该模型。在处理器上，带消息层的模型只在请求 `atomic_virials` 时才给出原子维里：有一个消息层时，它们比只计算总维里更耗时。

## 原子交换蒙特卡洛 { #monte-carlo-of-swaps }

没有消息层的模型（mirap 的 S、M 和 L 大小）还能驱动[原子交换蒙特卡洛](../swap-monte-carlo.md#with-a-mirap-potential)：不同元素的原子交换位置，直到合金的排布达到平衡分布。

## 磁性模型 { #magnetic-models }

mirap 的磁性模型还接受原子的磁矩，即 `magmoms` 列，(N, 3)，单位为 Bohr 磁子，并给出 `mforces`，即作用在每个磁矩上的场 −∂E/∂**m**，单位 eV/μ<sub>B</sub>：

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

磁矩以完整形式输入，包括方向和大小，它们不必是基态的值。当全部磁矩一起转动（晶格不动）时，以及全部磁矩变号时，能量不变：模型没有自旋轨道耦合。

超过该元素 `moment_range` 的磁矩不会被拒绝，但模型并未学过它：请比较两者，尤其是在磁矩大小自由变化的运行中。对范围为 0 的元素的原子，`mforces` 是没有任何训练数据支撑的数值；动力学中无磁矩的原子保持原状。

在[自旋-晶格动力学](../spin-lattice.md)中，原子磁矩在模型给出的场中运动，在 CPU 上进行，或用 `device="cuda"` 全部在 GPU 上进行。磁性模型在单个进程中运行。在 GPU 上，磁矩输入最多 12 个矢量、4 个张量、6 个角度和 8 个几何通道，阶数至多 3；mirap 自身的大小（8、2、4 和 4，阶数至多 2）是内核针对设计的，运行最快。

## MIRAP-X { #mirap-x }

MIRAP-X 在 MIRAP 描述符上加入等变消息层：更准确，但慢得多。它的模型只能在 GPU 上运行，调用方式相同。已发布模型的模型文件在 [MIRAP_models 的 1.1 版](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1)中；你自己的模型的模型文件由 [`train_mirap`](../../mlip/training.md) 以 `preset="X"` 写出，或用 mirap 1.2.0 或更新的版本写出（`mirap export model.pt mirap-x.txt`）：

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

能量、力和维里与 mirap 双精度结果一致到舍入误差。内核针对已发布模型的大小设计：64 个通道、阶数和级数到 4、4 个头；其他大小抛出 `InvalidParameter`。无需你在内存和时间之间做取舍：内核按 GPU 空闲显存保留尽可能多的中间值，其余重新计算：占满 GPU 的体系以小体系约四分之三的速度运行，结果一致到舍入误差。对同样原子的两次运行也只一致到舍入误差，而非逐位相同。

矩阵乘法占三分之二的时间，当进程本身、库路径（CUDA 工具包）或 `nvidia-cublas-cu12` 包提供 cuBLAS 时由它执行，否则由 MDAPY 自己的内核执行，慢五分之一。以下环境变量在构建模型时读取：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `MDAPY_MIRAP_KEEP` | `1` | 在空闲显存允许的范围内保留中间值的比例，0 到 1；`0` 占用显存最少，用于与其他程序共享的 GPU |
| `MDAPY_MIRAP_BLAS` | `1` | `0`：使用 MDAPY 自己的矩阵乘法 |
| `MDAPY_MIRAP_TF32` | `0` | `1`：混合精度下，cuBLAS 的乘法使用 Ampere 及以后 GPU 的 TF32 格式（10 位尾数）：更快，精度更低 |

同一次动力学或能量最小化的多个进程共用一块 GPU 时，会平分其显存来保留这些中间值。在多个进程上运行的并行回火、`neb` 和路径积分则不会：它们共用一块 GPU 时，请调低 `MDAPY_MIRAP_KEEP`，或设为 `0`。

原子维里只是加起来等于总维里，因此 Green–Kubo 和 HNEMD 拒绝该模型；原子交换蒙特卡洛和 `descriptors` 也不接受它。

内核是为单块 GPU 设计的。在[多个进程](../processes.md)上运行的结果与单进程相同，但每块 GPU 还要计算其幽灵原子的全部消息层，对已发布的模型（截断半径 6 Å，外加 4 层 5 Å）幽灵原子向每侧延伸到 52 Å：只有当区块远厚于此时，它才比单块 GPU 快或能容纳更多原子。

## 错误 { #errors }

磁性模型缺少 `magmoms` 列时抛出 `MissingProperty`；磁矩不是有限矢量，或在训练数据中从未带磁矩的元素（`moment_range` 中为 0）上给出磁矩时，抛出 `InvalidParameter`。

原子需要有 `element` 列。模型中没有的元素抛出 `InvalidParameter`。格式错误或无法解压的文件抛出 [`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError)；文件不存在抛出 `FileNotFoundError`。在 GPU 上，[`Overlay`](overlay.md) 不能叠加 MIRAP。

!!! quote "请引用"
    [Wu et al. (2026)](../../reference/references.md#wu2026mirap)，以及所用模型的论文。

<!-- translated from 2d8b93b5f54c -->
