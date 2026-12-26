# Lindemann 指数

Lindemann 指数用来判断团簇或纳米颗粒是否已经熔化。它衡量原子间距离在一条轨迹中的涨落相对其平均值有多大。在固体中，原子在格点附近振动，指数很小。熔化时，它急剧增大。

在 MDAPY 中它是 `LindemannIndex` 类。下面的例子对 30 个振动原子组成的团簇计算这个指数：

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

下面的例子把这个团簇与另一个团簇比较，后者的原子像在液体中那样离开格点：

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

![逐帧累计的 Lindemann 指数](images/lindemann.png)

*用从第一帧到每一帧的数据得到的 Lindemann 指数。原子在格点附近振动时，它趋于常数；原子离开格点时，它不断增大。虚线是 0.1，大约是固体在熔点处的指数。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `unwrap` | bool | `True` | | `True`：跨过周期边界跟踪原子；`False`：直接使用给出的位置，它们应当已经展开 |

`compute(frames, *, progress=None, cancel=None)` 接受一系列体系，原子的对应和展开与[均方位移](msd.md#parameters)相同。`progress` 和 `cancel` 与[其他分析](index.md#parameters)相同。这里的距离是展开后的位置之间的距离，不是最近的周期镜像之间的距离。

## 结果 { #results }

`compute` 返回 `LindemannResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `index` | float64 | 对所有原子对和所有帧计算的指数 $\delta$ |
| `atomic` | (N,) float64 | 每个原子的指数 $\delta_i$，对它参与的原子对取平均，原子按第一帧的顺序排列；两个原子在每一帧都处于同一位置时为 NaN；写入 `lindemann` 列 |
| `running` | (T,) float64 | 用从第一帧到每一帧的数据得到的指数 $\delta$；第一帧为 0 |

## 错误 { #errors }

如果原子少于两个，`compute` 会抛出 `InvalidParameter`。[均方位移](msd.md#errors)抛出这个异常的情况，在这里也一样。

## 定义 { #definition }

设 $r_{ij}$ 是原子 $i$ 和 $j$ 之间的距离，$\langle \cdot \rangle$ 是对各帧的平均。对于 $N$ 个原子，

$$
\delta = \frac{2}{N(N-1)} \sum_{i<j}
\frac{\sqrt{\langle r_{ij}^2 \rangle - \langle r_{ij} \rangle^2}}{\langle r_{ij} \rangle} ,
\qquad
\delta_i = \frac{1}{N-1} \sum_{j \ne i}
\frac{\sqrt{\langle r_{ij}^2 \rangle - \langle r_{ij} \rangle^2}}{\langle r_{ij} \rangle} .
$$

$\delta$ 是各 $\delta_i$ 的平均值。所有原子一起作刚体运动时，距离不变，所以指数为 0。

!!! quote "请引用"
    [Lindemann (1910)](../reference/references.md#lindemann1910)；这种由距离计算的指数，引用 [Zhou 等 (2002)](../reference/references.md#zhou2002)。

<!-- translated from 7ce7e45f1d4e -->
