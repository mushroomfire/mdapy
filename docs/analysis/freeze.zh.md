# 冻结值

`freeze` 把某一帧中一列的值复制给另一帧的原子。这样，后面的帧可以保留开始时的性质，例如每个原子当时的位置或结构，用来与现在的状态比较。函数按 id 对应原子。

下面的例子要看熔体中每个原子最初在哪里。它在 2500 K 下用 10 ps 的[分子动力学](../simulation/running.md)使铜熔化：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.identify import CommonNeighborAnalysis
from mdapy.simulation import MolecularDynamics
from mdapy.transform import freeze

copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 6, 6))
copper = copper.with_columns(id=np.arange(1, len(copper) + 1))
potential = EAM.zhou(["Cu"])
with MolecularDynamics(copper, potential, timestep=0.002) as md:
    md.velocities(5000, seed=1)
    md.run(5000, ensemble="npt", temperature=2500.0, pressure=0.0)
    liquid = md.system

liquid = freeze(liquid, copper, "positions.x")  # 列 positions_x_frozen

# 结构也一样处理：找出已不是原来结构的原子
cna = CommonNeighborAnalysis()
start = copper.with_columns(cna.compute(copper))
liquid = freeze(liquid.with_columns(cna.compute(liquid)), start, "cna_structure")
changed = liquid.where("cna_structure != cna_structure_frozen")
changed.sum()  # 1728：所有原子，晶体已经熔化
```

下面的代码画出晶体和液体。每个原子的颜色表示它最初在 x 方向上的位置：

```python
from mdapy.visualization import render, write_png

options = dict(
    colormap="jet",
    value_range=(0, copper.box.matrix[0, 0]),
    legend="x at the start (Å)",
    view="front",
    width=640,
    height=420,
)
write_png(
    "images/freeze.png",
    np.hstack(
        [
            render(copper, color=copper["positions.x"], **options),
            render(liquid, color="positions_x_frozen", **options),
        ]
    ),
)
```

![按最初的位置着色的原子](images/freeze.png)

*熔化前后的铜。左：晶体，沿 x 方向由蓝到红着色。右：10 ps 后的液体，每个原子仍保留最初位置的颜色。彩色条纹已在几个 Å 的范围内混合。在盒子两端跨过周期边界的原子，把颜色带到了另一侧。*

## 参数 { #parameters }

`freeze(system, reference, column, *, name=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 接受这些值的帧 |
| `reference` | `System` | | 提供这些值的帧。如果两帧都有 `id` 列，原子按 id 对应；否则两帧中原子的顺序必须相同 |
| `column` | str | | 一列、一个分量（例如 `"positions.z"`）或由各列组成的表达式 |
| `name` | str | `None` | 新列的名称；默认是原列名加上 `_frozen`，其中的点换成下划线 |

## 结果 { #results }

`freeze` 返回一个体系，新列中是参考帧的值。其他列不变。

## 错误 { #errors }

如果体系中有原子不在参考帧中，`freeze` 会抛出 `MissingProperty`。如果参考帧中有重复的 id，或者没有 id 而参考帧的原子数不同，它会抛出 `InvalidParameter`。

## 另见 { #see-also }

- [帧间差值](frame-difference.md)计算相对参考帧的变化。
- OVITO 中相同的功能是 [Freeze property](https://docs.ovito.org/reference/pipelines/modifiers/freeze_property.html)。

<!-- translated from 6df7cb07f63a -->
