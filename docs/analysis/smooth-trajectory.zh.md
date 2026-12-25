# 平滑轨迹

在高温体系的视频中，原子振动得很快，较慢的运动就很难看清。`smooth_trajectory` 把每一帧的位置对相邻的若干帧取平均。这样，热振动互相抵消，慢的运动保留下来。函数会跨过周期边界跟踪原子。它也平均速度、力和其他实数列。

下面的例子平滑一个原子的路径，这个原子在振动的同时缓慢漂移，穿过周期性的盒子：

```python
import numpy as np
import mdapy as mp
from mdapy.transform import smooth_trajectory

# 一个原子在 10 Å 的周期盒子中沿 x 缓慢漂移，
# 100 帧中每帧有 0.3 Å 的振动
box = mp.Box(10.0)
rng = np.random.default_rng(6)
t = np.arange(100)
x = 0.12 * t + rng.normal(0, 0.3, 100)
frames = [
    mp.System(box.wrap([[x[k], 5.0, 5.0]])[0], box, elements="Ar").with_columns(id=[1])
    for k in t
]

smoothed = smooth_trajectory(frames, 9)  # 各帧，使用时才计算
smoothed[50]["positions"]  # 第 46 到 54 帧中原子的平均位置
```

下面的代码画出展开后的路径，包括逐帧的和平滑后的：

```python
from mdapy.analysis import trajectory_lines
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(
        t, trajectory_lines(frames)[0, :, 0], ".", color="#bbbbbb", label="each frame"
    )
    ax.plot(t, trajectory_lines(smoothed)[0, :, 0], label="smoothed over 9 frames")
    ax.set_xlabel("Frame")
    ax.set_ylabel("x (Å), unwrapped")
    ax.legend(frameon=False)
    plot.save(fig, "images/smooth-trajectory", formats=("png",))
```

![对九帧平滑后的路径](images/smooth-trajectory.png)

*原子展开后的 x 坐标：每一帧的值，以及对 9 帧平滑后的值。原子大约每 80 帧穿过盒子一次。平滑后的路径跨过边界跟随漂移，其中没有振动。*

## 参数 { #parameters }

`smooth_trajectory(frames, window)`

| 名称 | 类型 | 含义 |
|---|---|---|
| `frames` | `System` 的序列 | 各帧，例如 [`Trajectory`](../structures/trajectory.md)，每一帧的原子都相同。如果各帧有 `id` 列，原子按 id 对应；否则各帧中原子的顺序必须相同。没有 `image` 列时，原子在两帧之间移动的距离必须小于盒子的一半 |
| `window` | int32 | 参与平均的帧数：这一帧本身、它前面的 `(window - 1) // 2` 帧和后面的 `window // 2` 帧。超出两端时，重复使用第一帧或最后一帧。取 1 时位置不变 |

## 结果 { #results }

`smooth_trajectory` 返回一系列体系，每一帧对应一个，用到时才计算。每个体系包含：

- 平均位置，放在原子在这一帧中的位置附近；
- 其他实数列的平均值，按原子对应；
- 整数列和文本列，例如 id 和元素，保持不变。

## 错误 { #errors }

如果窗口不是正整数，或者没有帧，`smooth_trajectory` 会抛出 `InvalidParameter`。使用某一帧时，如果它的窗口内各帧的原子不同，会抛出 `InvalidParameter`；如果索引超出末尾，会抛出 `IndexError`。

## 另见 { #see-also }

- [时间平均](time-average.md)计算对所有帧的平均值。
- OVITO 中相同的功能是 [Smooth trajectory](https://docs.ovito.org/reference/pipelines/modifiers/smooth_trajectory.html)。

<!-- translated from 1047174dd04b -->
