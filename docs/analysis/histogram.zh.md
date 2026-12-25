# 直方图

`Histogram` 给出某个性质的值在原子中的分布。它统计一列的值落在各个等宽区间中的个数。这一列也可以是一个分量，例如 `"velocities.x"`，或者由各列组成的表达式。还可以只统计一部分原子。

下面的例子统计 300 K 下铜原子的速度：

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

下面的代码画出一个分量的分布，以及它应服从的高斯分布：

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

![一个速度分量的直方图](images/histogram.png)

*$v_x$ 的 4000 个值分成 40 个区间，归一化为密度。曲线是方差为 $k_BT/m$ 的高斯分布，其中 $k_B$ 是 Boltzmann 常数，$T$ = 300 K，$m$ 是铜原子的质量。*

## 参数 { #parameters }

`Histogram(column, bins=50, range=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `column` | str | | | 一列数值、一个分量（例如 `"positions.z"`）或由各列组成的表达式 |
| `bins` | int32 | 50 | | 等宽区间的个数 |
| `range` | (float64, float64) | `None` | 与该列相同 | 区间的下端和上端；范围以外的值不计入。默认从最小的有限值到最大的有限值。如果所有值都相等，则从这个值到比它大一个单位处 |

`compute(system, *, atoms=None)` 统计所选的原子，可以用布尔掩码或索引选择，例如 [`System.where`](../structures/selecting.md#masks) 的结果；默认统计全部原子。NaN 和无穷大不计入直方图，另外统计。

## 结果 { #results }

`compute` 返回 `HistogramResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `center` | (bins,) float64 | 各区间的中心 |
| `edges` | (bins + 1,) float64 | 各区间的边界；最后一个区间包含它的上边界 |
| `counts` | (bins,) int64 | 每个区间中值的个数 |
| `frequency` | (bins,) float64 | 个数除以计入的值的总数 |
| `density` | (bins,) float64 | 频率除以区间的宽度 |
| `nonfinite` | int64 | NaN 或无穷大的值的个数 |
| `name` | str | 列的名称 |

## 错误 { #errors }

如果区间少于一个，或者范围不是递增的，构造函数会抛出 `InvalidParameter`。遇到下面的情况，`compute` 会抛出该异常：

- 这一列是文本；
- 这一列有多个分量；请选择其中一个；
- 掩码与体系不符。

## 另见 { #see-also }

- [归约](reduce.md)由一列计算一个数。
- [空间分箱](spatial-binning.md)给出一列沿盒子的变化。
- OVITO 中相同的分析是 [Histogram](https://docs.ovito.org/reference/pipelines/modifiers/histogram.html)。

<!-- translated from 0fe2311fb2e5 -->
