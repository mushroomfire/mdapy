# 直方图

`Histogram` 按等宽区间统计原子某一列的数值，与 OVITO 的直方图相同：可以是一列、某个分量（如 `"velocities.x"`）或对各列的表达式，对全部原子或选定的原子。

```python
import numpy as np
from mdapy.analysis import Histogram
from mdapy.build import build_crystal

# 300 K 的铜：Maxwell-Boltzmann 分布的速度（Å/ps）
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
kT, mass = 0.025852, 63.546  # eV, amu
sigma = np.sqrt(kT / mass / 1.0364269e-4)  # (Å/ps)²，由 eV/amu 换算
rng = np.random.default_rng(1)
copper = copper.with_columns(velocities=rng.normal(0, sigma, (len(copper), 3)))

histogram = Histogram("velocities.x", bins=40).compute(copper)
histogram.center, histogram.counts  # 区间中心，每个区间内的原子数
fast = Histogram("velocities.x", bins=40, range=(-10, 10)).compute(
    copper, atoms=copper.where("velocities.y > 0")
)
```

一个分量的分布及其服从的高斯分布：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    width = histogram.edges[1] - histogram.edges[0]
    ax.bar(histogram.center, histogram.density, width=width, color="#9ec5e8")
    v = np.linspace(histogram.edges[0], histogram.edges[-1], 200)
    ax.plot(v, np.exp(-0.5 * (v / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), "k")
    ax.set_xlabel("$v_x$ (Å/ps)")
    ax.set_ylabel("Density (ps/Å)")
    plot.save(fig, "images/histogram", formats=("png",))
```

![某速度分量的直方图](images/histogram.png)

*4000 个 $v_x$ 值分入 40 个区间并归一化为密度，对照方差为 $k_BT/m$ 的高斯分布，其中 $k_B$ 为玻尔兹曼常数，$T$ = 300 K，$m$ 为铜原子的质量。*

## 参数 { #parameters }

`Histogram(column, bins=50, range=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `column` | str | | | 数值列、某个分量（如 `"positions.z"`），或对各列的表达式 |
| `bins` | int32 | 50 | | 等宽区间的个数 |
| `range` | (float64, float64) | `None` | 同该列 | 区间的最小值和最大值；范围之外的值不计入。默认从最小有限值到最大有限值；只有一个值时，为该值以上一个单位 |

`compute(system, *, atoms=None)` 统计以布尔掩码或索引给出的原子（如 [`System.where`](../structures/selecting.md#masks) 给出的那些），默认统计全部。NaN 和无穷大的值被排除并单独计数。

## 结果 { #results }

返回 `HistogramResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `center` | (bins,) float64 | 区间中心 |
| `edges` | (bins + 1,) float64 | 区间边界；最后一个区间包含其上边界 |
| `counts` | (bins,) int64 | 每个区间内的数值个数 |
| `frequency` | (bins,) float64 | 计数除以所计数值的总数 |
| `density` | (bins,) float64 | 频率除以区间宽度 |
| `nonfinite` | int64 | 因 NaN 或无穷大而排除的数值个数 |
| `name` | str | 该列 |

## 错误 { #errors }

区间少于一个或范围不递增时，构造函数抛出 `InvalidParameter`；遇到文本列、多分量列（请给出其中一个分量）或错误的掩码时，`compute` 抛出该异常。

## 另见 { #see-also }

- [归约](reduce.md)：由一列得到一个数。
- [空间分箱](spatial-binning.md)：某一列沿盒子的分布。
- OVITO [Histogram](https://docs.ovito.org/reference/pipelines/modifiers/histogram.html)。

<!-- translated from a1038a9201f4 -->
