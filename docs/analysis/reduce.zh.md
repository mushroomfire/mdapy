# 归约

`reduce` 由原子某一列的数值得到一个数：均值、总和、极值、中位数、离散程度、非零值的个数，或取最小值、最大值的原子，与 OVITO 的 Reduce property 相同。对轨迹的各帧，[`TimeSeries`](time-series.md) 从每一帧取一个这样的数。

```python
import numpy as np
from mdapy.analysis import reduce
from mdapy.build import build_crystal

copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
rng = np.random.default_rng(2)
copper = copper.with_columns(
    velocities=rng.normal(0, 2.0, (len(copper), 3)),
    charge=rng.normal(0, 0.1, len(copper)),
)

reduce(copper, "charge", "sum")  # 总电荷
reduce(copper, "velocities", "mean")  # (3,) 每个分量的均值
reduce(copper, "velocities.z", "max")  # 沿 z 最快者
fastest = reduce(
    copper, "velocities.x**2 + velocities.y**2 + velocities.z**2", "argmax"
)
reduce(copper, "charge", "std", atoms=copper.where("positions.z > 10"))
```

`fastest` 是最快原子在全部原子中的索引，即使 `atoms` 只选了其中一部分也是如此。

## 参数 { #parameters }

`reduce(system, column, operation="mean", *, atoms=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 原子 |
| `column` | str | | 数值列、某个分量（如 `"positions.z"`），或对各列的表达式 |
| `operation` | str | `"mean"` | `OPERATIONS` 之一，见下表 |
| `atoms` | (N,) bool or indices | `None` | 要选取原子的布尔掩码或索引，如 [`System.where`](../structures/selecting.md#masks) 给出的那些；默认全部 |

| 操作 | 给出 |
|---|---|
| `"mean"` | 均值 |
| `"sum"` | 总和；没有数值时为 0 |
| `"min"`, `"max"` | 最小值和最大值 |
| `"median"` | 中位数，个数为偶数时取中间两个值的均值 |
| `"variance"`, `"std"` | 样本方差和样本标准差，除以数值个数减一 |
| `"nonzero"` | 非零值的个数 |
| `"argmin"`, `"argmax"` | 取最小值和最大值的原子索引，相等时取第一个 |

每种操作都排除 NaN 值。没有数值时，均值、极值和中位数为 NaN；少于两个数值时，方差和标准差也为 NaN。

## 结果 { #results }

返回 `float64`；`"nonzero"`、`"argmin"` 和 `"argmax"` 返回 `int64`。对多分量列（如 `"velocities"`），返回每个分量一个值的数组。

## 错误 { #errors }

操作未知、列为文本、掩码错误，或对没有数值的数据求 `"argmin"` 或 `"argmax"` 时抛出 `InvalidParameter`。

## 另见 { #see-also }

- [直方图](histogram.md)。
- OVITO [Reduce property](https://docs.ovito.org/reference/pipelines/modifiers/reduce_property.html)。

<!-- translated from 544b5f48cc9e -->
