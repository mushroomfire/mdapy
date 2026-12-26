# Lindemann 指数

`LindemannIndex` 度量原子间距离在轨迹中相对其平均值涨落有多大；它在熔化时急剧上升，因而可作为团簇和纳米颗粒的熔化判据。

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import LindemannIndex

# 30 个原子的团簇在其格点附近振动 50 帧
rng = np.random.default_rng(0)
sites = rng.random((30, 3)) * 8 + 10
box = mp.Box(30.0, pbc=False)
frames = [
    mp.System(sites + rng.normal(scale=0.1, size=(30, 3)), box, elements="Ar")
    for _ in range(50)
]

result = LindemannIndex().compute(frames)
result.index  # 对所有原子对
result.running  # 截至每一帧的值
system = frames[0].with_columns(result)  # 列 'lindemann'
```

同一个团簇，原子像液体中那样游走开的情形，与振动的情形对比：

```python
from mdapy.visualization import plot

steps = rng.normal(scale=0.15, size=(50, 30, 3))
liquid = [
    mp.System(sites + walk, box, elements="Ar") for walk in np.cumsum(steps, axis=0)
]
melted = LindemannIndex().compute(liquid)

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.running, label="vibrating about sites")
    ax.plot(melted.running, label="wandering away")
    ax.axhline(0.1, color="0.5", linestyle="--")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Lindemann index")
    ax.legend()
    plot.save(fig, "images/lindemann", formats=("png",))
```

![累积 Lindemann 指数](images/lindemann.png)

*对在格点附近振动的原子，累积指数趋于平稳；对游走开的原子，它持续上升。虚线标出 0.1，大约是固体熔化时指数所处的值。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `unwrap` | bool | `True` | | 跨越周期边界追踪原子；否则直接使用给定位置（已展开） |

`compute(frames, *, progress=None, cancel=None)` 像[均方位移](msd.md#parameters)那样接收体系序列，原子按 id 匹配并以同样方式展开，并接收[所有分析](index.md#parameters)都有的 `progress` 和 `cancel`。距离是展开后位置之间的距离，而不是最近周期镜像之间的距离。

## 结果 { #results }

返回 `LindemannResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `index` | float64 | 对所有原子对和所有帧的指数 $\delta$ |
| `atomic` | (N,) float64 | 每个原子的指数 $\delta_i$，对其各原子对取平均，原子按第一帧的顺序；对应的列为 `lindemann`。若两个原子在每一帧都位于同一位置，则为 NaN |
| `running` | (T,) float64 | 从第一帧到每一帧的 $\delta$；第一帧为 0 |

## 错误 { #errors }

`compute` 在[均方位移](msd.md#errors)抛出 `InvalidParameter` 的情形下以及原子少于两个时抛出该异常，取消时抛出 `Cancelled`。

## 定义 { #definition }

记 $r_{ij}$ 为原子 $i$ 与 $j$ 的距离，$\langle \cdot \rangle$ 为对帧取平均，对 $N$ 个原子有

$$
\delta = \frac{2}{N(N-1)} \sum_{i<j}
\frac{\sqrt{\langle r_{ij}^2 \rangle - \langle r_{ij} \rangle^2}}{\langle r_{ij} \rangle} ,
\qquad
\delta_i = \frac{1}{N-1} \sum_{j \ne i}
\frac{\sqrt{\langle r_{ij}^2 \rangle - \langle r_{ij} \rangle^2}}{\langle r_{ij} \rangle} .
$$

$\delta$ 是各 $\delta_i$ 的平均值。全部原子的刚体运动使每个距离保持不变，给出 0。

!!! quote "请引用"
    [Lindemann (1910)](../reference/references.md#lindemann1910)；基于距离的这一指数另引 [Zhou et al. (2002)](../reference/references.md#zhou2002)。

<!-- translated from aa3413a87f87 -->
