# 时间序列

`TimeSeries` 计算轨迹中每一帧的某个量，这样就可以画出它随时间的变化。这个量可以是原子的一列，像 [`reduce`](reduce.md) 那样归约为每帧一个数；也可以是函数由一帧计算出的任何量。

下面的例子把铜从 300 K 加热到 1200 K，计算每一帧中一个速度分量的标准差和温度：

```python
import numpy as np
from mdapy.analysis import TimeSeries
from mdapy.build import build_crystal

# 铜从 300 K 加热到 1200 K，共 20 帧，帧间隔 1000 步：
# 各温度下 Maxwell-Boltzmann 分布的速度（Å/ps）
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
mass, kB, unit = 63.546, 8.617333e-5, 1.0364269e-4  # amu, eV/K, 每 amu Å²/ps² 对应的 eV
rng = np.random.default_rng(3)
frames = []
for k, T in enumerate(np.linspace(300, 1200, 20)):
    sigma = np.sqrt(kB * T / mass / unit)
    v = rng.normal(0, sigma, (len(copper), 3))
    frames.append(copper.with_columns(velocities=v).with_info(timestep=1000 * k))


def temperature(frame):
    """The kinetic temperature in K of a frame."""
    v2 = (frame["velocities"] ** 2).sum(axis=1).mean()
    return mass * unit * v2 / (3 * kB)


spread = TimeSeries("velocities.x", "std").compute(frames)
heated = TimeSeries(temperature).compute(frames)
heated.timestep, heated.values  # 各为 (20,)
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(heated.timestep, heated.values, "o-")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Temperature (K)")
    plot.save(fig, "images/time-series", formats=("png",))
```

![每一帧的温度](images/time-series.png)

*2048 个原子在每一帧中的动能温度。它随设定的温度从 300 K 升到 1200 K，偏差不超过这样大小的样本应有的统计涨落。*

## 参数 { #parameters }

`TimeSeries(quantity, operation="mean")`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `quantity` | str 或可调用对象 | | 一列数值、一个分量（例如 `"positions.z"`）或由各列组成的表达式，每一帧用 `operation` 归约；或者一个函数，它接受一帧，返回一个数，或返回在各帧中形状相同的数组。位置直接取帧中的值，不跨越周期边界跟踪 |
| `operation` | str | `"mean"` | 对于一列，是 [`reduce` 的一种操作](reduce.md#parameters) |

`compute(frames)` 接受体系的可迭代对象，例如 [`Trajectory`](../structures/trajectory.md) 或它的切片，每次读取一帧。`trajectory[::10]` 每十帧取一帧。

## 结果 { #results }

`compute` 返回 `TimeSeriesResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `frame` | (F,) int64 | 每一帧在所给序列中的位置，从 0 开始 |
| `values` | (F,) 或 (F, k) float64 | 每一帧的量，每个分量或每个值占一列 |
| `timestep` | (F,) int64 或 None | 每一帧的时间步；只有每一帧的信息中都有时间步时才有，否则为 `None` |
| `name` | str 或 `None` | 列的名称；对于函数为 `None` |

## 错误 { #errors }

如果 `quantity` 既不是名称也不是函数，或者操作未知，构造函数会抛出 `InvalidParameter`。如果没有帧，或者函数的结果改变了形状，`compute` 会抛出该异常。[`reduce`](reduce.md#errors) 抛出它的情况，在这里也一样。

## 另见 { #see-also }

- [时间平均](time-average.md)计算对各帧的平均值。
- OVITO 中相同的分析是 [Time series](https://docs.ovito.org/reference/pipelines/modifiers/time_series.html)。

<!-- translated from 2a0b3988e810 -->
