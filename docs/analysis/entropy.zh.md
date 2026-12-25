# 熵指纹

熵指纹衡量每个原子周围的环境有多有序。它不需要参考结构，也不需要已知结构的列表，所以在结构未知时也能使用。它在晶体中较低，也就是更负，在液体和气体中较高。

在 MDAPY 中它是 `EntropyFingerprint` 类。它按 Piaggi 和 Parrinello 提出的方法，由每个原子到各近邻的距离计算这个原子的对熵：

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import EntropyFingerprint
from mdapy.build import build_crystal

# 由 4 x 4 x 4 个立方晶胞构成、略有无序的 fcc 铜
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
shake = np.random.default_rng(0).normal(0, 0.05, (len(crystal), 3))
system = crystal.with_columns(positions=crystal["positions"] + shake)

result = EntropyFingerprint(cutoff=5.0, sigma=0.2, average_cutoff=3.0).compute(system)
result.entropy  # 以玻尔兹曼常数为单位
system = system.with_columns(result)  # 列 entropy_average
```

下一个例子计算多晶的熵指纹，并画出盒子的一半：

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("fcc", 3.615, elements="Cu"), mp.Box(50.0), 5, seed=4
)
fingerprint = EntropyFingerprint(cutoff=5.0, sigma=0.2, average_cutoff=3.0).compute(
    grains
)
render(grains, "images/entropy.png", atoms=grains["positions"][:, 0] < 25,
       color=fingerprint.entropy, width=800, height=600, legend="entropy")  # fmt: skip
```

![多晶的熵指纹](images/entropy.png)

*剖成两半的铜多晶中取平均后的熵指纹，以玻尔兹曼常数为单位。它在晶粒内部最低（深色），约为 −8.6；在晶界上以及几条晶界相交的地方最高（绿色和黄色），最高达到 −2.9。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 距离小于它的原子是近邻 |
| `sigma` | float64 | 0.2 | Å | 每个近邻的高斯函数的宽度，要小于 `cutoff` |
| `local_density` | bool | `False` | | 使用每个原子周围 `cutoff` 以内近邻的数密度，而不是体系的数密度 |
| `average_cutoff` | float64 | `None` | Å | 把每个原子的值与这个距离以内的近邻的值一起取平均 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它的截断半径不能小于 `cutoff` 和 `average_cutoff` 中较大的那个。

## 结果 { #results }

`compute` 返回 `EntropyResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `entropy` | (N,) float64 | 每个原子的熵指纹，以玻尔兹曼常数为单位；它的列是 `entropy`，使用选项时写在列名中：`entropy_average`、`entropy_local_density`、`entropy_average_local_density` |
| `average` | bool | 这些值是否取过平均 |
| `local_density` | bool | 是否使用了每个原子周围的密度 |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `cutoff` 或 `average_cutoff` 不为正；
- `sigma` 不在 0 和 `cutoff` 之间，或者小到使积分的点数超过约 1700 万个。

如果近邻列表不合适，`compute` 会抛出该异常。

## 定义 { #definition }

对每个原子 $i$，MDAPY 由距离小于截断半径 $r_c$ 的近邻 $j$ 构造局部的径向分布函数 $g_i$。每个近邻用宽度为 $\sigma$ 的高斯函数展宽。熵指纹 $s_i$（`entropy`）是对这个函数的积分：

$$
g_i(r) = \frac{1}{4\pi\rho r^2} \sum_j \frac{1}{\sqrt{2\pi}\,\sigma}
e^{-(r - r_{ij})^2 / 2\sigma^2},
\qquad
s_i = -2\pi\rho \int_0^{r_c} \big[g_i \ln g_i - g_i + 1\big]\, r^2 \,\mathrm dr ,
$$

这里 $r_{ij}$ 是原子 $i$ 和 $j$ 之间的距离，$\rho$ 是体系的数密度。使用 `local_density` 时，$\rho$ 是近邻数除以截断球的体积。使用 `average_cutoff` 时，每个原子的结果是它自己的 $s_i$ 与距离小于 `average_cutoff` 的近邻的值的平均。

**积分。** MDAPY 在 $r = k\sigma$（$k = 0, 1, 2, \dots$，直到截断半径）这些点上计算 $g_i$，再用梯形公式积分，与 LAMMPS 相同。在 $g_i < 10^{-10}$ 的地方，被积函数取 $r^2$。

**与 LAMMPS 的差异。** LAMMPS 的 `compute entropy/atom` 只把每个近邻分布到七个点上。MDAPY 使用完整的高斯函数，所以等价的原子得到相等的值。我们用 fcc 铜做了测试，包括完美晶体和原子偏移 0.05 Å 的晶体，两者的值相差约 1 % 或更小。

## 另见 { #see-also }

- LAMMPS 中同样的指纹是 [`compute entropy/atom`](https://docs.lammps.org/compute_entropy_atom.html)。

!!! quote "请引用"
    [Piaggi and Parrinello (2017)](../reference/references.md#piaggi2017)。

<!-- translated from b540e85c2215 -->
