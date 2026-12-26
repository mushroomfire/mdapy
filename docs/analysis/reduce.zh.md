# 归约

`reduce` 由原子的一列值计算一个数，例如平均值、总和，或者值最大的原子。要对轨迹的每一帧计算这样的数，请使用 [`TimeSeries`](time-series.md)。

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

`fastest` 是最快的原子在体系所有原子中的索引。即使用 `atoms` 只选择一部分原子，索引也是对所有原子而言的。

## 参数 { #parameters }

`reduce(system, column, operation="mean", *, atoms=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 原子 |
| `column` | str | | 一列数值、一个分量（例如 `"positions.z"`）或由各列组成的表达式 |
| `operation` | str | `"mean"` | `OPERATIONS` 之一，见下表 |
| `atoms` | (N,) bool 或索引 | `None` | 使用哪些原子，可以是布尔掩码，也可以是索引，例如 [`System.where`](../structures/selecting.md#masks) 的结果；默认使用全部原子 |

| 操作 | 结果 |
|---|---|
| `"mean"` | 平均值 |
| `"sum"` | 总和；没有值时为 0 |
| `"min"`、`"max"` | 最小值、最大值 |
| `"median"` | 中位数；值的个数为偶数时，是中间两个值的平均 |
| `"variance"`、`"std"` | 样本的方差和标准差，除以值的个数减一 |
| `"nonzero"` | 不为零的值的个数 |
| `"argmin"`、`"argmax"` | 值最小的和值最大的原子的索引；有相等的值时，取第一个原子 |

所有操作都忽略 NaN。如果没有值，平均值、最小值、最大值和中位数都是 NaN。值少于两个时，方差和标准差是 NaN。

## 结果 { #results }

`reduce` 返回 `float64`；对 `"nonzero"`、`"argmin"` 和 `"argmax"` 返回 `int64`。对于有多个分量的列，例如 `"velocities"`，它返回数组，每个分量一个值。

## 错误 { #errors }

遇到下面的情况，`reduce` 会抛出 `InvalidParameter`：

- 操作未知；
- 这一列是文本；
- 掩码与体系不符；
- 使用 `"argmin"` 或 `"argmax"`，但没有值。

## 另见 { #see-also }

- [直方图](histogram.md)给出这些值的分布。
- OVITO 中相同的功能是 [Reduce property](https://docs.ovito.org/reference/pipelines/modifiers/reduce_property.html)。

<!-- translated from 9ec2914e8e62 -->
