# Stillinger–Weber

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

金刚石结构和简单立方结构的硅的能量随单个原子所占体积的变化：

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

![Stillinger–Weber 势给出的两种硅晶体的能量](images/stillinger-weber.png)

*Stillinger–Weber 势的硅：金刚石晶体最稳定，每原子 4.34 eV、20.0 Å³，其四面体键角受三体项青睐。*

`StillingerWeber(path, elements=None)` 读取 LAMMPS `pair_style sw` 的势函数文件（metal 单位），并按 LAMMPS 的方式计算。能量是对原子对、以及每个原子与其两个近邻构成的键角求和：

$$
E = \sum_i \sum_{j > i} \phi_2(r_{ij}) + \sum_i \sum_{j \neq i} \sum_{k > j} \phi_3(r_{ij}, r_{ik}, \theta_{jik})
$$

$$
\phi_2(r) = A \varepsilon \left[ B \left( \frac{\sigma}{r} \right)^p - \left( \frac{\sigma}{r} \right)^q \right] e^{\sigma / (r - a \sigma)},
\qquad
\phi_3 = \lambda \varepsilon \left( \cos\theta_{jik} - \cos\theta_0 \right)^2
e^{\gamma \sigma / (r_{ij} - a \sigma)} e^{\gamma \sigma / (r_{ik} - a \sigma)}
$$

两者在超过 a σ 时均为零。

## 参数 { #parameters }

| 参数 | 类型 | 含义 |
|---|---|---|
| `path` | str 或类路径对象 | `.sw` 文件：每个元素三元组 i、j、k 有 11 个数 ε、σ、a、λ、γ、cos θ0、A、B、p、q 和 tol，占一行或多行 |
| `elements` | str 序列或映射 | 要使用的元素，相当于 LAMMPS `pair_coeff` 中文件名之后的名称；它们的每个三元组都需要有条目。映射把原子的元素对应到文件中的标签。默认使用文件中的全部元素 |
| `device` | str | `"cpu"`，或用 `"cuda"` 在 NVIDIA GPU 上计算：见[在 GPU 上](../gpu.md) |
| `precision` | str 或 `None` | 在 GPU 上为 `"mixed"`（默认）或 `"double"`；CPU 只以双精度计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str | 势函数文件 |
| `elements` | str 元组 | 势函数的元素 |
| `cutoff` | float64 | 原子对的最大半径，单位 Å：a σ，给出 tol 时更小 |

原子对 i–j 的 ε、σ、a、A、B、p、q 和 tol 取自条目 i j j；键角 j–i–k 的 λ 和 cos θ0 取自条目 i j k，其两条臂的 γ、σ 和 a 分别取自 i j j 和 i k k。大于零的 tol（至多取 0.01）使每对原子在因子 exp(σ/(r − aσ)) 降到 tol 以下处截止，正是这个因子使能量趋于零；γ < 1 时用键角的因子 exp(γσ/(r − aσ))。这与 LAMMPS 相同。原子对的能量和维里由两个原子平分，键角的能量和维里由三个原子分担。对 [Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 热导率的热流，这种分配会给出错误结果，因此每个键角的能量整个归于其中心原子，每个原子的维里取其他原子能量对其位置的导数所给出的维里（[Fan et al. (2015)](../../reference/references.md#fan2015)）；两者之和相同。

**条目不一致时。** 键角 j–i–k 出现在条目 i j k 和 i k j 中，原子对 i–j 出现在 i j j 和 j i i 中。LAMMPS 按近邻顺序或原子编号取其中一个，因此当条目不同时其结果依赖于这些顺序，例如 LAMMPS 的 `CdTeZnSeHgS0.sw` 可相差 1e-8。MDAPY 取两者的平均值；当两者一致时，结果与 LAMMPS 相同。

LAMMPS 的 `threebody off` 关键字以及 `sw/mod` 和 `sw/angle/table` 形式不在 `StillingerWeber` 中。

## 错误 { #errors }

在以下情况下 `StillingerWeber` 抛出 `InvalidParameter`：文件无法读取（文件不存在时该异常同时也是 `FileNotFoundError`）、单位不是 metal，或数值不是 14 个一组的条目；条目中应为数字处是单词、数值非有限，或除 cos θ0 外的参数为负；同一个三元组有两个条目；所用元素缺少某个三元组；元素不在文件中、重复给出，或标签不是元素又没有映射；以及原子的元素没有对应条目。

!!! quote "请引用"
    [Stillinger and Weber (1985)](../../reference/references.md#stillinger1985)，以及参数来源的论文。

<!-- translated from c166b95edb83 -->
