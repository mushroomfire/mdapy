# 多晶石墨烯

二维晶粒就是只有一层原子厚的柱状多晶。本页用 [`build_polycrystal`](../structures/build/polycrystals.md) 构建四个石墨烯晶粒，用势函数让晶界处的原子松弛到位，并根据薄片中的环找出晶界。

## 晶粒 { #the-grains }

结构单元需要正交盒子，例如 x 和 y 沿面内两个方向、z 方向留真空的石墨烯。多晶的盒子在 z 方向不比结构单元长，因此每个晶粒都在该方向贯穿盒子，并绕 z 轴旋转。`min_distance` 取 1.2 Å，删除晶界两侧距离远小于键长的原子：

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal

sheet = build_crystal(
    "graphene",
    2.46,
    c=10.0,
    elements="C",
    orientation=[(1, -1, 0, 0), (1, 1, -2, 0), (0, 0, 0, 1)],
)
flakes = build_polycrystal(
    sheet, mp.Box([80.0, 80.0, 1.0]), 4, min_distance=1.2, seed=4
)
flakes.box.lengths  # 80、80 和 10 Å
```

含两种原子的结构单元，例如 `elements=["B", "N"]` 的氮化硼，做法相同。

## 晶界弛豫 { #the-boundaries-settle }

能量最小化加上 300 K 下的一段短时间运行，使晶界处彼此够得着的原子成键；这里用的是用 TorchNEP 在 GAP-2017 数据上训练的碳 [NEP](../simulation/potentials/nep.md) 模型。`barostat="xy"` 使盒子随薄片调整。

!!! note "请引用模型和数据"

    模型来自 [Wu et al. (2026), TorchNEP](../reference/references.md#wu2026torchnep)，在 [Deringer and Csányi (2017)](../reference/references.md#deringer2017) 的数据上训练。使用时请引用两者。

<!-- files: carbon -->

下载模型 [`nep.txt`](carbon/nep.txt)（即 [TorchNEP 模型库](https://github.com/mushroomfire/TorchNEP_models)中 `carbon/nep_torchnep.txt` 的副本）到工作目录：

```python
from mdapy.calculators import NEP
from mdapy.simulation import MolecularDynamics, minimize

carbon = NEP("nep.txt")
minimized = minimize(flakes, carbon, max_force=0.05, max_steps=2000).system
with MolecularDynamics(minimized, carbon, timestep=0.0005) as md:
    md.velocities(600, seed=1)
    md.run(6000, ensemble="npt", temperature=300.0, pressure=0.0, barostat="xy")
    settled = md.system
```

## 由环看出晶界 { #the-rings-show-the-boundaries }

[环统计](../analysis/rings.md)在晶粒内部找到六元环，沿晶界找到其他环。大于 `max_size`（这里为 20）的环不会被找出，保持白色：

```python
from mdapy.analysis import RingStatistics
from mdapy.visualization import render, write_png

rings = RingStatistics(20, cutoff=1.8).compute(settled)
rings.counts[6] / rings.counts.sum()  # 约 0.91 的环是六元环
mesh, ring = rings.polygons(settled)
colors = {
    3: (0.30, 0.69, 0.29),
    4: (0.65, 0.85, 0.33),
    5: (1.00, 0.85, 0.18),
    6: (0.90, 0.90, 0.90),
    7: (0.45, 0.62, 0.94),
    8: (0.97, 0.51, 0.47),
    9: (0.60, 0.31, 0.64),
    10: (0.20, 0.20, 0.20),  # 更大的环也用此色
}
sizes = np.minimum(rings.sizes, 10)
top = {"view": "top", "box": False, "width": 1100, "height": 800, "bonds": 1.8}
by_grain = render(
    settled,
    color="grain",
    colormap="labels",
    representation="ball_and_stick",
    legend=True,
    **top,
)
by_ring = render(
    settled,
    radius=0.3,
    style="flat",
    mesh=mesh,
    mesh_color=np.array([colors[size] for size in sizes[ring]]),
    legend={
        f"{size}{'+' if size == 10 else ''} atoms": colors[size]
        for size in np.unique(sizes)
    },
    **top,
)
write_png("images/graphene-polycrystal.png", np.hstack([by_grain, by_ring]))
```

![石墨烯晶粒](images/graphene-polycrystal.png)

*四个绕薄片法线旋转的石墨烯晶粒，300 K 下运行 3 ps 之后。左：晶粒保持完整。右：20 个原子以内的环，10 个及以上原子的环用同一种颜色。晶界闭合处形成五元环、七元环以及四到九个原子的环；用这一势函数，晶界完全闭合，没有留下更大的环。*

完美薄片的弹性常数和声子见[二维材料](../properties/sheets.md)。

## 另见 { #see-also }

- [多晶与孪晶](../structures/build/polycrystals.md)和[晶界上的石墨烯](../structures/build/graphene.md)。
- [NEP](../simulation/potentials/nep.md)、[能量最小化](../simulation/minimize.md)和[运行分子动力学](../simulation/running.md)。
- [环统计](../analysis/rings.md)和[渲染](../analysis/visualization/rendering.md)。

下一篇：[分子多晶](molecular-polycrystal.md)。

<!-- translated from aaec091d8ec0 -->
