# 时间序列

`TimeSeries` 给出某个量在轨迹每一帧中的值，与 OVITO 的时间序列相同：原子的某一列在每帧中归约成一个数（同 [`reduce`](reduce.md)），或任何由函数从一帧计算出的量。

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

每帧的温度：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(heated.timestep, heated.values, "o-")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Temperature (K)")
    plot.save(fig, "images/time-series", formats=("png",))
```

![每帧的温度](images/time-series.png)

*2048 个原子的动能温度沿着从 300 K 到 1200 K 的升温斜坡变化，偏差在该样本大小应有的离散范围内。*

## 参数 { #parameters }

`TimeSeries(quantity, operation="mean")`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `quantity` | str or callable | | 数值列、某个分量（如 `"positions.z"`）或对各列的表达式，在每帧中按 `operation` 归约；或一帧的函数，返回一个数，或每帧形状相同的数组。位置取帧中的原样，不跨周期边界追踪 |
| `operation` | str | `"mean"` | 对某一列，为 [`reduce` 的操作](reduce.md#parameters)之一 |

`compute(frames)` 接收体系的可迭代对象，如 [`Trajectory`](../structures/trajectory.md) 或其切片，逐帧读取；`trajectory[::10]` 每十帧取一帧。

## 结果 { #results }

返回 `TimeSeriesResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `frame` | (F,) int64 | 每帧在给定序列中的位置，从 0 开始 |
| `values` | (F,) or (F, k) float64 | 每帧中该量的值；每个分量或数值一列 |
| `timestep` | (F,) int64 or None | 每帧的 timestep（当每帧的信息中都有时） |
| `name` | str or `None` | 该列；函数时为 None |

## 错误 { #errors }

给定的量既不是列名也不是函数，或操作未知时，构造函数抛出 `InvalidParameter`；没有帧、函数返回值形状发生变化时 `compute` 抛出该异常，`reduce` 抛出该异常的情形同样适用。

## 另见 { #see-also }

- [时间平均](time-average.md)：对各帧的平均。
- OVITO [Time series](https://docs.ovito.org/reference/pipelines/modifiers/time_series.html)。

<!-- translated from 06c1f23e1e97 -->
