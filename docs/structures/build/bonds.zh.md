# 创建化学键

`create_bonds` 在相邻原子之间创建化学键并写入体系的拓扑，做法同 OVITO 的 create bonds：在距离小于截断半径的原子之间，或根据元素半径创建共价键。拓扑中的键是[键长分布](../../analysis/bond-lengths.md)所统计的对象、LAMMPS data 文件写出的内容，以及 `render(..., bonds="topology")` 所画的键。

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

画出拓扑中的键：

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

*左：2.6 Å 以内成键的硅，跨周期边界的键画到盒子边界为止。右：乙醇的共价键。*

## 参数 { #parameters }

`create_bonds(system, cutoff)`

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `system` | `System` | | 原子 |
| `cutoff` | float64 或 `"covalent"` | Å | 在距离小于它的原子之间成键，也跨周期边界；或为 `"covalent"`，在距离小于两者共价半径之和加 0.45 Å 的原子之间成键，与 [`covalent_bonds`](../../analysis/visualization/rendering.md#molecules) 查找的方式相同 |

## 结果 { #results }

拓扑中带有这些键的体系，每对只列一次，且第一个原子在第二个之前；原有的键被替换，键角、二面角和反常二面角保留。

## 错误 { #errors }

截断半径既不为正也不是 `"covalent"` 时抛出 `InvalidParameter`；共价键需要 `element` 列。

## 另见 { #see-also }

- [拓扑](../topology.md)。
- OVITO 的 [Create bonds](https://docs.ovito.org/reference/pipelines/modifiers/create_bonds.html)。

<!-- translated from 20028fcbc954 -->
