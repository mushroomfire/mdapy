# NEP

`NEP(path)` 读取 GPUMD `nep.txt` 格式的第 4 版神经演化势，不带（`nep4`）或带（`nep4_zbl`）ZBL 排斥，并计算全部性质。

<!-- skip-test -->
```python
from mdapy.calculators import NEP

potential = NEP("nep.txt")
result = potential.compute(system, ("energy", "forces", "virial"))
descriptors = potential.descriptors(system)  # (N, dim)
```

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | 势函数文件 |
| `device` | str | `"cpu"`，或用 `"cuda"` 在 NVIDIA GPU 上计算能量、力和维里：见[在 GPU 上](../gpu.md)；`descriptors` 和一次计算多个构型在 CPU 上进行 |
| `precision` | str 或 `None` | 在 GPU 上为 `"mixed"`（默认）或 `"double"`；CPU 只以双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 势函数文件 |
| `elements` | str 元组 | 势函数的元素，按文件中的顺序 |
| `cutoff` | float64 | 最大的径向或角度截断半径，单位 Å |

| 方法 | 返回值 |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | 同所有计算器，并支持[并行](../../structures/parallelism.md#progress-and-cancellation)中的 `progress=` 和 `cancel=` |
| `descriptors(system, *, neighbors=None, progress=None, cancel=None)` | 每个原子的 (N, dim) 描述符，按网络所见的方式缩放：先是径向描述符，然后是按 $l$ 和 $n$ 排列的角度描述符，再是按 $n$ 排列的四体和五体描述符；$n$ 为径向函数编号，$l$ 为球谐函数的阶数 |

原子需要有 `element` 列；出现势函数中没有的元素时抛出 `InvalidParameter`。GPUMD 的其他模型（NEP3、NEP5、电荷、偶极和极化率模型）以及格式错误的文件抛出 [`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError)。在 GPU 上，模型最多含 20 个径向函数和 20 个角度函数，以及同样多的各类 Chebyshev 多项式（与 GPUMD 相同）；更大的模型抛出 `InvalidParameter`。

该模型即 GPUMD 的模型（[Fan et al. (2022)](../../reference/references.md#fan2022)），第 4 版（[Song et al. (2024)](../../reference/references.md#song2024)）：由距离的 Chebyshev 函数得到径向描述符，由最高到文件中阶数 $l_\text{max}$ 的实球谐函数得到角度描述符，可选四体和五体不变量；每个描述符按文件中的因子缩放，输入每种元素各自的单隐层 $\tanh$ 神经网络，给出原子 $i$ 的能量 $E_i$。原子对的截断半径取两种元素截断半径的平均。带 ZBL 时，角度截断半径内的每对原子加上 [Ziegler et al. (1985)](../../reference/references.md#ziegler1985) 的屏蔽库仑排斥 $V(r) = \frac{k_e Z_i Z_j}{r}\,\phi(r/a)\, f_s(r)$，两个原子各分一半，其中 $r$ 是原子 $i$ 与 $j$ 的距离，$Z_i$ 和 $Z_j$ 是它们的原子序数，$k_e = 14.399645$ eV Å 是库仑常数，$a = 0.46848\,\text{Å} / (Z_i^{0.23} + Z_j^{0.23})$ 是屏蔽长度；开关函数 $f_s$ 在内截断半径以下为 1，按余弦形式在外截断半径处降到 0，截断半径由文件的 `zbl` 行决定：

| `zbl` 行 | 屏蔽函数 $\phi$ | 内截断半径 | 外截断半径 |
|---|---|---|---|
| `zbl r1 r2` | 通用 ZBL | r1 | r2 |
| `zbl r1 r2 f` | 通用 ZBL | 0 | r2 与 f 乘以 GPUMD 所用两个共价半径之和中的较小者 |
| `zbl 0 0` | 来自文件末尾按元素对给出的表 | 取自该表 | 取自该表 |

与 GPUMD 一致，$E_i$ 对指向近邻 $j$ 的矢量的导数计入原子 $j$ 的原子维里，因此原子维里与 GPUMD 的相同；EAM 则像 LAMMPS 那样把每对原子的维里在两个原子间平分。两者之和是同一个维里。

!!! quote "请引用"
    [Fan et al. (2022)](../../reference/references.md#fan2022) 和 [Song et al. (2024)](../../reference/references.md#song2024)；带 ZBL 时还需引用 [Ziegler et al. (1985)](../../reference/references.md#ziegler1985)；以及所用势函数的论文。

<!-- translated from 6b07ee33ccb3 -->
