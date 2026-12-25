# 帧间差值

`FrameDifference` 计算每个原子的某一列相对参考帧变化了多少，参考帧可以是轨迹的第一帧。例如，用它可以看出哪些原子的近邻增加或减少了。它按 id 对应原子，所以两帧中原子的顺序可以不同。

下面的例子使铜晶体的原子随机位移，再计算配位数的变化：

```python
import numpy as np
from mdapy.analysis import CoordinationNumber, FrameDifference
from mdapy.build import build_crystal

# 带 id 的铜，然后是同样的原子扰动 0.4 Å 并打乱顺序
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
copper = copper.with_columns(id=np.arange(1, len(copper) + 1))
rng = np.random.default_rng(4)
hot = copper.with_columns(
    positions=copper["positions"] + rng.normal(0, 0.4, (len(copper), 3))
)
hot = hot.gather(rng.permutation(len(hot)))

coordination = CoordinationNumber(3.0)
before = copper.with_columns(coordination.compute(copper))
after = hot.with_columns(coordination.compute(hot))
change = FrameDifference("coordination").compute(after, before)
after = after.with_columns(change)  # 列 coordination_change
```

```python
from mdapy.visualization import render, write_png

write_png(
    "images/frame-difference.png",
    render(
        after,
        color="coordination_change",
        colormap="coolwarm",
        value_range=(-6, 6),
        view="iso",
        width=680,
        height=500,
        legend=True,
    ),
)
```

![每个原子配位数的变化](images/frame-difference.png)

*随机位移后的铜原子，按配位数的变化着色。位移之前，每个原子在 3 Å 内有 12 个近邻。现在大多数原子的近邻变少（蓝色），少数变多（橙色）。*

## 参数 { #parameters }

`FrameDifference(column)`

| 名称 | 类型 | 含义 |
|---|---|---|
| `column` | str | 一列数值、一个分量（例如 `"velocities.z"`）或由各列组成的表达式 |

`compute(system, reference)` 接受当前帧和参考帧。如果两帧都有 `id` 列，原子按 id 对应。否则，两帧中原子的顺序必须相同。

位置直接相减，所以原子跨过周期边界时，它的位置会变化一整个盒子的长度。要考虑跨过边界的情况，请使用[原子位移](displacement.md)。

## 结果 { #results }

`compute` 返回 `FrameDifferenceResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `difference` | (N,) 或 (N, k) float64 | 每个原子在体系中的值减去它在参考帧中的值 |
| `name` | str | 列的名称 |

`System.with_columns(result)` 把 `difference` 作为新列加入，列名是原列名加上 `_change`。其中的点换成下划线，例如 `velocities_z_change`。

## 错误 { #errors }

如果给出的列不是名称，构造函数会抛出 `InvalidParameter`。如果有原子不在参考帧中，`compute` 会抛出 `MissingProperty`。遇到下面的情况，它会抛出 `InvalidParameter`：

- 这一列是文本；
- 参考帧中有重复的 id；
- 没有 id，而参考帧的原子数不同。

## 另见 { #see-also }

- [冻结值](freeze.md)保留参考帧中的值本身。
- OVITO 中相同的分析是 [Difference between frames](https://docs.ovito.org/reference/pipelines/modifiers/difference_between_frames.html)。

<!-- translated from 46e477116746 -->
