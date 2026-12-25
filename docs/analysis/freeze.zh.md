# 冻结值

`freeze` 让一帧的原子带上某一列在另一帧（如轨迹的第一帧）中的值，原子按 id 匹配，与 OVITO 的冻结属性相同。它让起始时的某个性质（如每个原子原来在哪里，或它原来的结构）在之后的每一帧都可用，以便与原子现在的状态比较。

铜在 2500 K 下熔化，这里用[分子动力学](../simulation/running.md)运行 10 ps。液体中每个原子从哪里出发？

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

晶体和液体，每个原子按它出发时的 x 位置着色：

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

![按出发位置着色的原子](images/freeze.png)

*左：晶体，沿 x 从蓝到红着色。右：10 ps 后的液体，每个原子仍是它出发处的颜色：条带在几埃的范围内发生了混合，越过盒子两端周期边界的原子把颜色带到了另一侧。*

## 参数 { #parameters }

`freeze(system, reference, column, *, name=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 接收这些值的帧 |
| `reference` | `System` | | 提供这些值的帧，两者都有 `id` 列时按该列匹配原子，否则按相同顺序 |
| `column` | str | | 一列、某个分量（如 `"positions.z"`），或对各列的表达式 |
| `name` | str | `None` | 新列名；默认为原列名（点号换成下划线）后接 `_frozen` |

## 结果 { #results }

返回新列中带有参考帧数值的体系；它的其他列保持不变。

## 错误 { #errors }

体系中某原子不在参考帧中时抛出 `MissingProperty`；参考帧中 id 重复，或在没有 id 时参考帧原子数不同时抛出 `InvalidParameter`。

## 另见 { #see-also }

- [帧间差值](frame-difference.md)：相对参考帧的变化。
- OVITO [Freeze property](https://docs.ovito.org/reference/pipelines/modifiers/freeze_property.html)。

<!-- translated from b0ed61b92c6b -->
