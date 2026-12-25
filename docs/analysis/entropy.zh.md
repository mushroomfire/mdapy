# 熵指纹

`EntropyFingerprint` 给出每个原子的对熵指纹，这是一种无需参考结构的局部有序度量：晶体中低（更负），液体和气体中高。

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

用于一个切成两半的多晶：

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

*平均后的熵在有序的晶粒内部最低（深色），在晶界及其交汇处最高（绿色和黄色）。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 距离小于它的是近邻 |
| `sigma` | float64 | 0.2 | Å | 每个近邻对应高斯函数的宽度，小于 `cutoff` |
| `local_density` | bool | `False` | | 使用每个原子近邻的密度，而不是体系的密度 |
| `average_cutoff` | float64 | `None` | Å | 把每个值与距离小于它的近邻的值一起平均 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到 `cutoff` 和 `average_cutoff` 中较大者；不给时，`cutoff` 以内的近邻在找到的同时即被使用，不保存。

## 结果 { #results }

返回 `EntropyResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `entropy` | (N,) float64 | 每个原子的指纹，以玻尔兹曼常数为单位；对应的列为 `entropy`，选项体现在列名中：`entropy_average`、`entropy_local_density`、`entropy_average_local_density` |
| `average` | bool | 数值是否经过平均 |

## 错误 { #errors }

截断半径不为正、`sigma` 不在 0 与截断半径之间，或 `average_cutoff` 不为正时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常。

## 定义 { #definition }

对每个原子 $i$，由距离小于截断半径 $r_c$ 的近邻 $j$ 构建局部径向分布，每个近邻用宽度为 $\sigma$ 的高斯函数展宽：

$$
g_i(r) = \frac{1}{4\pi\rho r^2} \sum_j \frac{1}{\sqrt{2\pi}\,\sigma}
e^{-(r - r_{ij})^2 / 2\sigma^2},
\qquad
s_i = -2\pi\rho \int_0^{r_c} \big[g_i \ln g_i - g_i + 1\big]\, r^2 \,\mathrm dr ,
$$

其中 $r_{ij}$ 是原子 $i$ 与 $j$ 的距离，$s_i$ 是原子 $i$ 的指纹（`entropy`），$\rho$ 是体系的数密度；给 `local_density` 时为近邻数除以截断球的体积。$g_i$ 在 $r = k\sigma$（$k = 0, 1, 2, \dots$，直到截断半径）处求值，积分是这些点上的梯形公式，与 LAMMPS 相同；当 $g_i < 10^{-10}$ 时被积函数取 $r^2$。给 `average_cutoff` 时，$s_i$ 与距离小于它的近邻的值一起平均。

LAMMPS `compute entropy/atom` 只把每个近邻分摊到七个点上；MDAPY 使用完整的高斯函数，因此等价的原子得到相等的值。两者相差在约 0.7 % 以内。

## 另见 { #see-also }

- LAMMPS [`compute entropy/atom`](https://docs.lammps.org/compute_entropy_atom.html)。

!!! quote "请引用"
    [Piaggi and Parrinello (2017)](../reference/references.md#piaggi2017)。

<!-- translated from 12bf80ea5c01 -->
