# 时间平均

在高温晶体中，热振动会掩盖结构。把位置对许多帧取平均，就能消除热振动。`TimeAverage` 对轨迹的各帧计算这样的平均值。可以平均的量有：原子的一列（例如位置）、盒子，以及函数由一帧计算出的任何量（例如径向分布函数）。

下面的例子把振动的铜原子的位置和径向分布函数对 20 帧取平均：

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction, TimeAverage
from mdapy.build import build_crystal
from mdapy.identify import CommonNeighborAnalysis

# 原子在格点附近振动的铜，每个轴上幅度 0.18 Å
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
copper = copper.with_columns(id=np.arange(1, len(copper) + 1))
rng = np.random.default_rng(0)
frames = [
    copper.with_columns(
        positions=copper["positions"] + rng.normal(0, 0.18, (len(copper), 3))
    )
    for _ in range(20)
]

positions = TimeAverage("positions").compute(frames)  # (N, 3)
averaged = frames[0].with_columns(positions=positions.value)
rdf = TimeAverage(lambda f: RadialDistributionFunction(6.0).compute(f).g)
mean_g = rdf.compute(frames).value  # 各帧 g(r) 的平均
```

下面的例子对一帧和平均后的位置分别做共近邻分析，并比较结果：

```python
from mdapy.visualization import render, write_png

cna = CommonNeighborAnalysis()
one, mean = cna.compute(frames[0]), cna.compute(averaged)
options = dict(view="iso", width=500, height=500)
write_png(
    "images/time-average.png",
    np.hstack(
        [
            render(frames[0], color=one, **options, legend=True),
            render(averaged, color=mean, **options, legend=True),
        ]
    ),
)
```

![一帧的和平均位置的共近邻分析](images/time-average.png)

*振动的铜的共近邻分析。左：在一帧中，有一半的原子无法识别（白色），其余识别为 fcc（蓝色）。右：使用 20 帧平均后的位置，所有原子都是 fcc。*

## 参数 { #parameters }

`TimeAverage(quantity, *, unwrap=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `quantity` | str 或可调用对象 | | | 要平均的量：原子的一列数值，例如 `"positions"` 或 `"csp"`，也可以是分量（例如 `"positions.z"`）或由各列组成的表达式；`"box"` 表示晶格矢量；或者一个函数，它接受一帧，返回一个数，或返回在各帧中形状相同的数组 |
| `unwrap` | bool | `True` | | 只用于位置、位置的分量和含有位置的表达式。`True`：跨过周期边界跟踪原子；`False`：直接平均给出的位置。如果表达式还读取 `image` 列，则始终直接使用给出的位置 |

`compute(frames)` 接受体系的可迭代对象，例如 [`Trajectory`](../structures/trajectory.md) 或它的切片，每次读取一帧。对于一列，原子的对应和位置的展开与[均方位移](msd.md#parameters)相同。

## 结果 { #results }

`compute` 返回 `TimeAverageResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `value` | float64 | 平均值：对于一列，是每个原子的平均值，按第一帧的顺序排列；对于盒子，是 (3, 3) 的数组；对于函数，形状与它的结果相同 |
| `num_frames` | int32 | 帧数 |
| `name` | str 或 `None` | 列的名称；对于盒子和函数为 `None` |

对于一列，`system.with_columns(result)` 把平均值作为新列加入，列名是原列名加上 `_average`。其中的点换成下划线，所以 `positions.z` 变为 `positions_z_average`。

## 错误 { #errors }

如果 `quantity` 既不是名称也不是函数，构造函数会抛出 `InvalidParameter`。如果某一帧没有这一列，`compute` 会抛出 `MissingProperty`。遇到下面的情况，它会抛出 `InvalidParameter`：

- 没有帧；
- 各帧的原子不同，与[均方位移](msd.md#errors)的情况一样；
- 这一列不是数值；
- 函数的结果在后面某一帧中改变了形状。

## 另见 { #see-also }

- [时间序列](time-series.md)计算每一帧的量。
- OVITO 中相同的分析是它的 time averaging 修改器。它按原子出现的顺序对应原子，并且要求位置已经展开。

<!-- translated from a8c332fc17a0 -->
