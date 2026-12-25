# 轨迹线

`trajectory_lines` 给出每个原子在轨迹各帧上的路径，跨周期边界追踪，与 OVITO 的生成轨迹线相同；`render(lines=...)` 绘制这些路径。

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import trajectory_lines
from mdapy.visualization import colormap, render

# 十二个原子在周期盒子中游走 300 帧
rng = np.random.default_rng(1)
box = mp.Box(20.0)
walk = rng.random((12, 3)) * 20 + np.cumsum(rng.normal(0, 0.3, (300, 12, 3)), axis=0)
frames = [
    mp.System(box.wrap(x)[0], box, elements="Ar").with_columns(id=np.arange(1, 13))
    for x in walk
]

paths = trajectory_lines(frames)  # (12, 300, 3)，已展开
some = trajectory_lines(frames, atoms=[0, 3, 5])  # (3, 300, 3)
colors = colormap(np.arange(12), "labels")  # 每个原子及其路径一种颜色
render(
    frames[-1],
    "images/trajectory-lines.png",
    color=colors,
    radius=0.8,
    lines=paths,
    line_radius=0.12,
    line_color=colors,
    wrap_lines=True,
    view=(-1.0, -0.7, -0.5),
    width=600,
    height=600,
)
```

![游走原子的路径](images/trajectory-lines.png)

*十二个原子在 300 帧中的路径，每条用其原子的颜色，在周期盒子的面处切开并从对面移入，原子画在路径终点。*

## 参数 { #parameters }

`trajectory_lines(frames, *, atoms=None, unwrap=True)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `frames` | iterable of `System` | | 各帧，如 [`Trajectory`](../structures/trajectory.md) 或其切片，逐帧读取 |
| `atoms` | mask or indices | all | 要取路径的第一帧中的原子 |
| `unwrap` | bool | `True` | 跨周期边界追踪原子，否则直接使用给定位置 |

原子像[均方位移](msd.md#parameters)那样按 id 匹配并展开：依据镜像标志，否则依据每一步的最近周期镜像。OVITO 只依据最近镜像，因此对帧间移动超过盒子一半的原子，它的线会有所不同。

`render` 用 `lines`、`line_radius`（Å，0.1 相当于 OVITO 线宽 0.2）、`line_color`（一种，或每条线一种）和 `wrap_lines` 绘制折线，后者在盒子的周期面处切开线，并把外面的部分从对面移入；见[渲染](visualization/rendering.md#parameters)。

## 结果 { #results }

返回 (M, T, 3) float64 数组：每个所选原子在每一帧的位置，原子按第一帧的顺序。

## 错误 { #errors }

`trajectory_lines` 在[均方位移](msd.md#errors)抛出 `InvalidParameter` 的情形下，以及给出的原子不是第一帧的掩码或索引时抛出该异常。

<!-- translated from 19937d97cab4 -->
