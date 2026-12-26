# 时间平均

`TimeAverage` 给出某个量对轨迹各帧的平均：原子的某一列（如位置）、盒子，或任何由函数从一帧计算出的量（如径向分布函数），与 OVITO 的时间平均相同。平均后的位置去掉了晶体中的热振动，使其结构清晰显现。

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

单帧和平均位置的共近邻分析：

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

![单帧和平均位置的共近邻分析](images/time-average.png)

*左：单帧，其中振动使半数原子无法识别（白色），与 fcc 原子（蓝色）混在一起。右：对 20 帧平均的位置，全部为 fcc。*

## 参数 { #parameters }

`TimeAverage(quantity, *, unwrap=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `quantity` | str or callable | | | 原子的某个数值列，如 `"positions"` 或 `"csp"`，某个分量（如 `"positions.z"`），或对各列的表达式；`"box"` 表示晶格矢量；或一帧的函数，返回一个数，或每帧形状相同的数组 |
| `unwrap` | bool | `True` | | 对位置、其分量和含位置的表达式：跨周期边界追踪原子，否则按原样平均位置；同时读取 `image` 列的表达式总是按原样取位置 |

`compute(frames)` 接收体系的可迭代对象，如 [`Trajectory`](../structures/trajectory.md) 或其切片，逐帧读取。对于某一列，原子像[均方位移](msd.md#parameters)那样按 id 匹配，位置以同样方式展开：依据镜像标志，否则依据每一步的最近周期镜像。OVITO 的时间平均则按原子出现的顺序取原子，并要求位置事先展开。

## 结果 { #results }

返回 `TimeAverageResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `value` | float64 | 平均值：对某一列，是按第一帧顺序的每个原子的值；对盒子为 (3, 3)；否则形状同函数返回值 |
| `num_frames` | int32 | 帧数 |
| `name` | str or `None` | 该列；`system.with_columns(result)` 添加 `name_average`，分量如 `positions.z` 写作 `positions_z_average` |

## 错误 { #errors }

没有帧时 `compute` 抛出 `InvalidParameter`；各帧原子不同（同[均方位移](msd.md#errors)）、列不是数值，或函数在后面的帧中返回不同形状时也抛出该异常；某帧缺少该列时抛出 `MissingProperty`。给定的量既不是名称也不是函数时，`TimeAverage` 抛出 `InvalidParameter`。

<!-- translated from b65383d845ba -->
