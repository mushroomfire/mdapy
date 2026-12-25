# 质心漂移

`remove_drift` 平移轨迹的每一帧，使其原子的质心停留在参考帧中的位置，与 OVITO 的质心修正相同。在对位置做平均或画路径之前，它去掉整个体系的漂移，这种漂移可能来自不守恒动量的恒温器，或飞走的团簇。

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import trajectory_lines
from mdapy.transform import remove_drift
from mdapy.visualization import colormap, render

# 十个原子在周期盒子中游走并一起漂移
rng = np.random.default_rng(2)
box = mp.Box(20.0)
steps = rng.normal(0, 0.3, (200, 10, 3)) + [0.08, 0.05, 0.0]
walk = rng.random((10, 3)) * 20 + np.cumsum(steps, axis=0)
frames = [mp.System(box.wrap(x)[0], box, elements="Ar") for x in walk]

steady = remove_drift(frames)  # 平移后的帧，使用时才读取
colors = colormap(np.arange(10), "labels")  # 每个原子及其路径一种颜色
for name, these in (("drift", frames), ("steady", steady)):
    paths = trajectory_lines(these)  # 已展开，(10, 200, 3)
    render(
        these[-1].with_columns(positions=paths[:, -1]),
        f"images/{name}.png",
        color=colors,
        radius=0.8,
        lines=paths,
        line_radius=0.12,
        line_color=colors,
        view=(0.0, 0.0, -1.0),
        width=420,
        height=420,
    )
```

![带漂移的路径](images/drift.png){ width="49%" }
![去掉漂移的路径](images/steady.png){ width="49%" }

*十个原子在 200 帧中展开后的路径，沿 z 轴观察，每条路径用其原子的颜色，原子画在路径终点：整个体系向右上方漂移（左），以及质心保持在第一帧的位置（右）。*

## 参数 { #parameters }

`remove_drift(frames, reference=0, *, atoms=None, unwrap=True)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `frames` | sequence of `System` | | 各帧，如 [`Trajectory`](../structures/trajectory.md)、其切片或列表 |
| `reference` | int32 | `0` | 保持其质心的那一帧；负数从末尾数起 |
| `atoms` | 掩码或索引 | 全部 | 第一帧中保持其质心的原子，相当于 OVITO 的“仅选中的原子” |
| `unwrap` | bool | `True` | 跨越周期边界追踪原子以求质心，否则直接使用给定位置 |

质量取第一帧的 `mass` 列，否则取其元素的质量，再否则全部相等，此时得到几何中心。原子按 id 匹配，并像[均方位移](msd.md#parameters)中那样跨周期边界追踪：依据镜像标志，否则依据每一步的最近周期镜像。OVITO 直接使用给定的位置，与 `unwrap=False` 相同；对于卷回盒内的位置（原子越过边界时其质心会跳变），它只有在使用其展开轨迹（unwrap trajectories）修改器之后才给出正确的漂移，此时与 `unwrap=True` 相同。

## 结果 { #results }

返回长度与 `frames` 相同的帧序列，像 [`Trajectory`](../structures/trajectory.md) 一样使用时才读取：用整数索引给出一帧，用切片给出所选各帧，迭代则依次遍历。每一帧的所有原子平移同一个矢量，其他列和盒子不变；平移后原子可能位于盒外，[`wrap`](../structures/build/transform.md) 可把它们放回。它的 `shifts` 是 (T, 3) 的平移量（Å），即质心漂移反号。各帧质心在调用 `remove_drift` 时对各帧遍历一次求出。

## 错误 { #errors }

当没有帧、参考帧不在各帧之中、给出的原子不是第一帧的掩码或索引、所选原子质量之和为零，或各帧的原子不相同（同[均方位移](msd.md#errors)）时，`remove_drift` 抛出 `InvalidParameter`。

<!-- translated from 5225e2a951a9 -->
