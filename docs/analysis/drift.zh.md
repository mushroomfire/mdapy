# 质心漂移

模拟中，有时整个体系都在移动，例如恒温器不保持动量守恒，或者团簇飞走了。这种漂移会干扰位置的平均值，也会干扰原子路径的图片。`remove_drift` 可以消除漂移：它移动每一帧，使原子的质心保持在参考帧中的位置。

下面的例子画出十个原子的路径，它们一起漂移，穿过周期性的盒子。图中有未消除漂移和消除漂移两种情况：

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

![有漂移的路径](images/drift.png){ width="49%" }
![没有漂移的路径](images/steady.png){ width="49%" }

*十个原子在 200 帧中展开后的路径，沿 z 轴观察。每条路径的颜色与它的原子相同，原子画在路径的终点。左：整个体系向右上方漂移。右：质心保持在第一帧中的位置。*

## 参数 { #parameters }

`remove_drift(frames, reference=0, *, atoms=None, unwrap=True)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `frames` | `System` 的序列 | | 各帧：[`Trajectory`](../structures/trajectory.md)、它的切片或列表 |
| `reference` | int32 | `0` | 参考帧的索引，质心保持在这一帧中的位置；负的索引从末尾数起 |
| `atoms` | 掩码或索引 | 全部 | 用哪些原子的质心，在第一帧中选择 |
| `unwrap` | bool | `True` | `True`：跨过周期边界跟踪原子，再求质心；`False`：直接使用给出的位置 |

**质量。** 质量取自第一帧的 `mass` 列，没有这一列时由元素得到。如果两者都没有，所有质量相等，质心就是几何中心。

**原子的对应和展开。** 与[均方位移](msd.md#parameters)相同。如果位置卷回盒内，那么原子跨过周期边界时，质心会突然跳动。因此，只有位置已经展开时，才使用 `unwrap=False`。

## 结果 { #results }

`remove_drift` 返回一个序列，帧数与 `frames` 相同。与 [`Trajectory`](../structures/trajectory.md) 一样，每一帧在用到时才读取，整数索引取出一帧，切片取出多帧。

在每一帧中，所有原子都平移相同的距离。其他列和盒子不变。平移后，有些原子可能在盒子外面，可以用 [`wrap`](../structures/build/transform.md) 把它们放回盒内。

属性 `shifts` 是 (T, 3) 的数组，包含各帧的平移（Å），也就是质心漂移的相反数。调用 `remove_drift` 时，MDAPY 会把所有帧读一遍，算出质心。

## 错误 { #errors }

遇到下面的情况，`remove_drift` 会抛出 `InvalidParameter`：

- 没有帧；
- `reference` 不是其中的一帧；
- `atoms` 不是第一帧的掩码或索引；
- 所选原子的质量之和为零；
- 各帧的原子不同，与[均方位移](msd.md#errors)的情况一样。

## 另见 { #see-also }

- OVITO 中相同的功能是它的质心修正（center of mass correction）。它直接使用给出的位置，相当于 `unwrap=False`。如果位置卷回盒内，要先使用它的 unwrap trajectories 修改器。

<!-- translated from 019c34ce883f -->
