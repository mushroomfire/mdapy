# Stillinger–Weber

Stillinger–Weber 势最初是为硅建立的，也用于其他有四面体键的材料。除了原子对的能量，它还为两个键之间的每个夹角加上一项。`StillingerWeber(path, elements=None)` 读取 LAMMPS 的 `pair_style sw` 所用的势函数文件（metal 单位），结果与 LAMMPS 相同：

```python
from pathlib import Path

from mdapy.calculators import StillingerWeber

# Stillinger 和 Weber (1985) 的硅，写成 LAMMPS 的 .sw 文件中的一行：
# epsilon sigma a lambda gamma cos(theta0) A B p q tol
Path("Si.sw").write_text(
    "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0\n"
)
potential = StillingerWeber("Si.sw")
potential.elements, potential.cutoff
```

下面的例子比较硅在金刚石结构和简单立方结构中，不同体积下的能量：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import plot

scale = np.linspace(0.85, 1.25, 41)
with plot.style():
    fig, ax = plot.figure("single")
    for structure, a, label in (
        ("diamond", 5.431, "diamond"),
        ("sc", 2.53, "simple cubic"),
    ):
        cell = build_crystal(structure, a, elements="Si")
        cells = [
            cell.with_box(cell.box.matrix * s, scale_positions=True) for s in scale
        ]
        energy = [potential.compute(c, ("energy",)).energy / len(c) for c in cells]
        volume = [c.box.volume / len(c) for c in cells]
        ax.plot(volume, energy, label=label)
    ax.set_xlabel("Volume (Å³/atom)")
    ax.set_ylabel("Energy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/stillinger-weber", formats=("png",))
```

![用 Stillinger–Weber 势计算的两种硅晶体的能量](images/stillinger-weber.png)

*硅在金刚石结构和简单立方结构中，每个原子的能量随每个原子所占体积的变化。*

金刚石结构更稳定，在 20.0 Å³ 时，每个原子的能量为 −4.34 eV。它的四面体角正是夹角项所偏好的角度。

## 能量 { #the-energy }

能量是对所有原子对求和，再对每个原子 $i$ 与它的两个近邻形成的夹角求和：

$$
E = \sum_i \sum_{j > i} \phi_2(r_{ij}) + \sum_i \sum_{j \neq i} \sum_{k > j} \phi_3(r_{ij}, r_{ik}, \theta_{jik})
$$

$$
\phi_2(r) = A \varepsilon \left[ B \left( \frac{\sigma}{r} \right)^p - \left( \frac{\sigma}{r} \right)^q \right] e^{\sigma / (r - a \sigma)},
\qquad
\phi_3 = \lambda \varepsilon \left( \cos\theta_{jik} - \cos\theta_0 \right)^2
e^{\gamma \sigma / (r_{ij} - a \sigma)} e^{\gamma \sigma / (r_{ik} - a \sigma)}
$$

距离超过 a σ 时，两项都为零。

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | `.sw` 文件。每个元素三元组 i、j、k 有 11 个数，即 ε、σ、a、λ、γ、cos θ0、A、B、p、q 和 tol，可以写成一行或多行 |
| `elements` | str 序列或映射 | 使用哪些元素，相当于 LAMMPS 的 `pair_coeff` 中写在文件后面的名称。这些元素的每个三元组，文件中都必须有条目。如果文件中的标签不是元素，就传入从原子的元素到标签的映射。默认使用文件中的所有元素 |
| `device` | str | `"cpu"`（默认），或者用 `"cuda"` 在 [GPU](../gpu.md) 上计算 |
| `precision` | str 或 `None` | `"mixed"`（GPU 上的默认值）或 `"double"`。CPU 总是用双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 势函数文件 |
| `elements` | str 元组 | 势函数的元素 |
| `cutoff` | float64 | 原子对的最大截断半径（Å）：等于 a σ，tol 大于零时更小 |

**使用哪个条目。** 原子对 i–j 使用条目 i j j 的 ε、σ、a、A、B、p、q 和 tol。夹角 j–i–k 使用条目 i j k 的 λ 和 cos θ0，它的两个键则分别使用条目 i j j 和 i k k 的 γ、σ 和 a。

**容差。** 条目中的 tol 会缩短原子对的截断半径，与 LAMMPS 相同。它是一个没有单位的数。原子对的能量中有因子 $e^{\sigma/(r - a\sigma)}$，越接近截断半径 $a\sigma$，它越接近零。tol 大于零时，原子对在这个因子降到 tol 的距离处截止；如果 γ 小于 1，则看 $e^{\gamma\sigma/(r - a\sigma)}$。能量在这里跳变到零。例如硅，tol 取 0.01 时，截止在 3.316 Å 处，那里的能量是 −0.138 eV。大于 0.01 的 tol 按 0.01 处理。

**条目不一致时。** 夹角 j–i–k 在文件中出现两次，分别在条目 i j k 和 i k j 中。原子对 i–j 也是这样，在 i j j 和 j i i 中。两者一致时，结果与 LAMMPS 相同。两者不同时，例如在 LAMMPS 的 `CdTeZnSeHgS0.sw` 中相差 1e-8，LAMMPS 使用其中一个，用哪一个取决于近邻的顺序或原子的编号。MDAPY 取两者的平均值，所以结果与顺序无关。

**单个原子的值。** 原子对的能量和维里平分给两个原子，夹角的能量和维里分给三个原子。但用这样的值计算 [Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 的热流，结果是错的。所以计算热流时，MDAPY 把一个夹角的能量全部算给它的中心原子，每个原子的维里则由其他原子的能量对它的位置的导数得到（[Fan 等 (2015)](../../reference/references.md#fan2015)）。能量和维里的总量不变。

**不支持的功能。** `StillingerWeber` 不支持 LAMMPS 的 `threebody off` 关键字，也不支持 `sw/mod` 和 `sw/angle/table`。

## 错误 { #errors }

`StillingerWeber` 在下面几种情况会抛出 `InvalidParameter`：

- 文件无法读取，单位不是 metal，或者其中的内容不能分成每 14 个值一个的条目。文件不存在时，这个异常同时也是 `FileNotFoundError`；
- 条目中该写数字的地方写了单词，数值不是有限值，或者除 cos θ0 以外的参数是负数；
- 同一个三元组有两个条目，或者所用的元素缺少某个三元组；
- 某种元素不在文件中，或者写了两次；
- 标签不是元素，却没有传入映射。

某个原子的元素没有对应的条目时，`compute` 抛出 `InvalidParameter`。体系没有 `element` 列时，抛出 `MissingProperty`。

!!! quote "请引用"
    [Stillinger 和 Weber (1985)](../../reference/references.md#stillinger1985)，以及参数来源的论文。

<!-- translated from 0bc50be92831 -->
