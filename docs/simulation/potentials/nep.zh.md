# NEP

`NEP(path)` 计算神经演化势（neuroevolution potential），即 GPUMD 程序的机器学习势。它读取第 4 版模型的 `nep.txt` 文件。模型可以带有 ZBL 排斥（`nep4_zbl`），用来描述靠得很近的原子，也可以不带（`nep4`）。

<!-- skip-test -->
```python
from mdapy.calculators import NEP

potential = NEP("nep.txt")
result = potential.compute(system, ("energy", "forces", "virial"))
descriptors = potential.descriptors(system)  # (N, dim)
```

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | `nep.txt` 文件 |
| `device` | str | `"cpu"`（默认），或者用 `"cuda"` 在 [GPU](../gpu.md) 上计算能量、力和维里。描述符，以及一次计算多个构型，总是在 CPU 上进行 |
| `precision` | str 或 `None` | `"mixed"`（GPU 上的默认值）或 `"double"`。CPU 总是用双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 势函数文件 |
| `elements` | str 元组 | 势函数的元素，按文件中的顺序 |
| `cutoff` | float64 | 最大的径向或角度截断半径，单位 Å |

| 方法 | 返回值 |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | 与[其他计算器](calculators.md#results)相同的结果。`progress` 和 `cancel` 的用法见[并行](../../structures/parallelism.md#progress-and-cancellation) |
| `descriptors(system, *, neighbors=None, progress=None, cancel=None)` | 原子的描述符，形状为 (N, dim)，已经按网络的要求缩放。先是径向描述符，再是按 $l$ 和 $n$ 排列的角度描述符，最后是按 $n$ 排列的四体和五体描述符。这里 $n$ 是径向函数的编号，$l$ 是球谐函数的阶数 |

## 模型 { #the-model }

模型见 [Fan 等 (2022)](../../reference/references.md#fan2022)，第 4 版见 [Song 等 (2024)](../../reference/references.md#song2024)。它用一组数描述每个原子 $i$ 周围的环境，这组数就是描述符。径向描述符是到各个近邻的距离的 Chebyshev 函数，角度描述符用实球谐函数，阶数最高到文件中的 $l_\text{max}$，还可以加上四体和五体不变量。每个描述符先乘以文件中的系数，再由神经网络算出原子的能量 $E_i$。每种元素有自己的网络，网络有一个由 $\tanh$ 神经元组成的隐藏层。

两种元素之间的截断半径，取这两种元素截断半径的平均值。

**原子的维里。** 能量 $E_i$ 与指向每个近邻 $j$ 的矢量有关。MDAPY 把由 $E_i$ 对这个矢量的导数得到的维里计入原子 $j$，做法与 GPUMD 相同，所以原子的维里也与 GPUMD 的相同。EAM 则与 LAMMPS 一样，把每个原子对的维里平分给两个原子。用哪种分法，总维里都一样。

## 带 ZBL 的模型 { #with-zbl }

带 ZBL 时，角度截断半径以内的每个原子对，还要加上 [Ziegler 等 (1985)](../../reference/references.md#ziegler1985) 的屏蔽库仑排斥，两个原子的能量各加一半：

$$
V(r) = \frac{k_e Z_i Z_j}{r}\,\phi(r/a)\, f_s(r).
$$

这里 $r$ 是原子 $i$ 和 $j$ 的距离，$Z_i$ 和 $Z_j$ 是它们的原子序数，$k_e = 14.399645$ eV Å 是库仑常数，$a = 0.46848\,\text{Å} / (Z_i^{0.23} + Z_j^{0.23})$ 是屏蔽长度。开关函数 $f_s$ 在内截断半径以内等于 1，再按余弦函数下降，到外截断半径处为 0。这两个截断半径和屏蔽函数 $\phi$ 由文件的 `zbl` 行决定：

| `zbl` 行 | 屏蔽函数 $\phi$ | 内截断半径 | 外截断半径 |
|---|---|---|---|
| `zbl r1 r2` | 通用 ZBL | r1 | r2 |
| `zbl r1 r2 f` | 通用 ZBL | 0 | r2；如果 GPUMD 所用的两个共价半径之和乘以 f 更小，就取后者 |
| `zbl 0 0` | 取自文件末尾的表，每个元素对一份 | 取自该表 | 取自该表 |

## 错误 { #errors }

文件格式不对，或者文件是 GPUMD 的其他模型时，`NEP` 抛出 [`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError)。其他模型指 NEP3、NEP5，以及电荷、偶极和极化率模型。在 GPU 上，如果模型的径向函数或角度函数超过 20 个，或者其中任一种的 Chebyshev 多项式超过 20 个，则抛出 `InvalidParameter`。这个限制与 GPUMD 相同。文件不存在时也抛出 `InvalidParameter`，这个异常同时也是 `FileNotFoundError`。

体系没有 `element` 列时，`compute` 抛出 `MissingProperty`。体系中有势函数不包含的元素时，抛出 `InvalidParameter`。

!!! quote "请引用"
    [Fan 等 (2022)](../../reference/references.md#fan2022) 和 [Song 等 (2024)](../../reference/references.md#song2024)；带 ZBL 时还要引用 [Ziegler 等 (1985)](../../reference/references.md#ziegler1985)；以及所用势函数的论文。

<!-- translated from adcac730029e -->
