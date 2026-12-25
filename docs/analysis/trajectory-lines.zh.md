# 轨迹线

画出原子的路径，可以看出原子怎样运动，例如怎样在格点之间扩散。`trajectory_lines` 计算每个原子在一条轨迹中的路径，并跨过周期边界跟踪原子。`render(lines=...)` 画出这些路径。

下面的例子画出十二个原子的路径，它们在周期性的盒子中随机移动：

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

![随机移动的原子的路径](images/trajectory-lines.png)

*十二个原子在 300 帧中的路径。每条路径的颜色与它的原子相同，原子画在路径的终点。路径到达周期性盒子的一个面时断开，再从对面继续。*

## 参数 { #parameters }

`trajectory_lines(frames, *, atoms=None, unwrap=True)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `frames` | `System` 的可迭代对象 | | 各帧，例如 [`Trajectory`](../structures/trajectory.md) 或它的切片，逐帧读取 |
| `atoms` | 掩码或索引 | 全部 | 计算哪些原子的路径，在第一帧中选择 |
| `unwrap` | bool | `True` | `True`：跨过周期边界跟踪原子；`False`：直接使用给出的位置 |

原子的对应和展开与[均方位移](msd.md#parameters)相同。

**画图。** `render` 用下面的参数画折线，完整的说明见[渲染](visualization/rendering.md#parameters)：

- `lines`：路径；
- `line_radius`：线的半径（Å）；默认值 0.1 相当于 OVITO 中的线宽 0.2；
- `line_color`：一种颜色，或每条线各一种颜色；
- `wrap_lines`：在盒子的周期性面上把线切断，并把盒外的部分移到对面。

## 结果 { #results }

`trajectory_lines` 返回 (M, T, 3) 的 float64 数组，包含每个所选原子在每一帧中的位置。原子按第一帧的顺序排列。

## 错误 { #errors }

如果 `atoms` 不是第一帧的掩码或索引，`trajectory_lines` 会抛出 `InvalidParameter`。[均方位移](msd.md#errors)抛出这个异常的情况，在这里也一样。

## 另见 { #see-also }

- OVITO 中相同的功能是它的 generate trajectory lines 修改器。它不使用镜像标志，总是取最近的周期镜像。因此，如果各帧有镜像标志，那么对于两帧之间移动超过半个盒子的原子，它画出的线与 MDAPY 不同。

<!-- translated from bcec512881d7 -->
