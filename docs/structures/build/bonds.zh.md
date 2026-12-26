# 创建化学键

`create_bonds` 在相距很近的原子之间创建化学键，并保存到体系的拓扑里，和 OVITO 的 create bonds 修改器一样。可以给一个截断半径，也可以让 MDAPY 根据元素的半径找出共价键。之后，[键长分布](../../analysis/bond-lengths.md)统计的就是这些键，LAMMPS data 文件会保存它们，`render(..., bonds="topology")` 会把它们画出来。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.transform import create_bonds

silicon = create_bonds(
    build_crystal("diamond", 5.431, elements="Si", repeat=(2, 2, 2)), 2.6
)
len(silicon.topology.bonds)  # 每个原子 4 个 2.35 Å 的键，每对只列一次

ethanol = mp.System(
    [[0.0, 0.0, 0.0], [1.52, 0.0, 0.0], [2.0, 1.35, 0.0], [2.95, 1.30, 0.0],
     [-0.38, 1.02, 0.0], [-0.38, -0.51, 0.88], [-0.38, -0.51, -0.88],
     [1.90, -0.52, 0.89], [1.90, -0.52, -0.89]],
    mp.Box(20.0, pbc=False),
    elements=["C", "C", "O", "H", "H", "H", "H", "H", "H"],
)  # fmt: skip
ethanol = create_bonds(ethanol, "covalent")  # 8 个键
```

下面画出这两个体系的化学键：

```python
from mdapy.visualization import render, write_png

write_png(
    "images/bonds.png",
    np.hstack(
        [
            render(silicon, bonds="topology", radius=0.5, bond_radius=0.2,
                   view="iso", width=400, height=400),
            render(ethanol, bonds="topology", representation="ball_and_stick",
                   box=False, view=(0.35, 0.5, -1.0), style="shiny", samples=8,
                   width=400, height=400, legend=True),
        ]
    ),
)  # fmt: skip
```

![硅和乙醇的化学键](images/bonds.png)

*左：硅，键长不超过 2.6 Å。跨过周期边界的键只画到盒子边上。右：乙醇的共价键。*

## 参数 { #parameters }

`create_bonds(system, cutoff)`

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `system` | `System` | | 原子 |
| `cutoff` | float64 或 `"covalent"` | Å | 距离小于这个值的原子成键，跨过周期边界的也算。用 `"covalent"` 时，如果两个原子的距离小于它们的共价半径之和再加 0.45 Å，它们就成键，和 [`covalent_bonds`](../../analysis/visualization/rendering.md#molecules) 一样 |

## 结果 { #results }

`create_bonds` 返回拓扑中带有新化学键的体系。原有的键会被替换，键角、二面角和反常二面角则保留。

每一对原子只出现一次，索引较小的在前。在很小的盒子里，同一对原子可能有好几个周期镜像都很近，这时也只算一次。原子不会和自己的镜像成键。

## 错误 { #errors }

如果 `cutoff` 既不是正数，也不是 `"covalent"`，或者要找共价键而体系没有 `element` 列，`create_bonds` 会抛出 `InvalidParameter`。

## 另见 { #see-also }

- [拓扑](../topology.md)说明化学键是怎样保存的。
- OVITO 对应的修改器是 [Create bonds](https://docs.ovito.org/reference/pipelines/modifiers/create_bonds.html)。

<!-- translated from 5676abc3675c -->
