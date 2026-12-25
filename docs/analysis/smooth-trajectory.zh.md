# 轨迹平滑

`smooth_trajectory` 把每一帧的位置在其附近若干帧的窗口内取平均，原子跨周期边界追踪，与 OVITO 的轨迹平滑相同。热振动被平均掉，缓慢运动保留下来；速度、力和其他实数列也同样取平均。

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

逐帧和平滑后的原子展开路径：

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

![在九帧上平滑的路径](images/smooth-trajectory.png)

*原子大约每 80 帧穿越盒子一次；平滑后的路径跨过边界跟随漂移，没有跳变。*

## 参数 { #parameters }

`smooth_trajectory(frames, window)`

| 名称 | 类型 | 含义 |
|---|---|---|
| `frames` | sequence of `System` | 各帧原子相同，如 [`Trajectory`](../structures/trajectory.md)；帧带 `id` 列时按该列匹配，否则按相同顺序；没有 `image` 列时，原子在帧间的移动必须小于盒子的一半 |
| `window` | int32 | 参与平均的帧数：本帧、之前的 `(window - 1) // 2` 帧和之后的 `window // 2` 帧，超出两端时重复首末帧；1 表示位置保持不变 |

## 结果 { #results }

返回体系序列，每帧一个，使用时才计算：平均位置放在原子在该帧所处位置的附近；其他实数列取按原子匹配的平均值；整数列和文本列（如 id 和元素）保持原样。

## 错误 { #errors }

窗口不是正整数、没有帧或各帧原子不相同时抛出 `InvalidParameter`；访问超出末尾的帧时抛出 `IndexError`。

## 另见 { #see-also }

- [时间平均](time-average.md)：对所有帧的平均。
- OVITO [Smooth trajectory](https://docs.ovito.org/reference/pipelines/modifiers/smooth_trajectory.html)。

<!-- translated from a9bcd834d1bf -->
