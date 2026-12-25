# 帧间差值

`FrameDifference` 给出每个原子某一列相对参考帧（如轨迹的第一帧）的变化，原子按 id 匹配，与 OVITO 的帧间差值相同。它向体系添加列 `<name>_change`。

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

原子按近邻数的变化着色：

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

![每个原子配位的变化](images/frame-difference.png)

*晶体中每个原子在 3 Å 内有 12 个近邻；扰动后，大多数原子的近邻变少（蓝色），少数变多（橙色）。*

## 参数 { #parameters }

`FrameDifference(column)`

| 名称 | 类型 | 含义 |
|---|---|---|
| `column` | str | 数值列、某个分量（如 `"velocities.z"`），或对各列的表达式 |

`compute(system, reference)` 接收待比较的帧和参考帧。两者都有 `id` 列时按该列匹配原子，否则按相同顺序取用。位置按给定值直接相减，因此跨过周期边界的原子会相差整个盒子；[原子位移](displacement.md)会考虑这种跨越。

## 结果 { #results }

返回 `FrameDifferenceResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `difference` | (N,) or (N, k) float64 | 体系中每个原子的值减去它在参考帧中的值 |
| `name` | str | 该列 |

`System.with_columns(result)` 把 `difference` 添加为一列，列名是原列名（点号换成下划线）后接 `_change`，如 `velocities_z_change`。

## 错误 { #errors }

列名不是名称时，构造函数抛出 `InvalidParameter`；遇到文本列、参考帧中 id 重复，或在没有 id 时参考帧原子数不同，`compute` 抛出该异常；某原子不在参考帧中时抛出 `MissingProperty`。

## 另见 { #see-also }

- [冻结值](freeze.md)：参考帧本身的值。
- OVITO [Difference between frames](https://docs.ovito.org/reference/pipelines/modifiers/difference_between_frames.html)。

<!-- translated from baa818d88f21 -->
