# 分子多晶

在分子组成的多晶中，晶界不能切断分子。如果结构单元有 `molecule` 列，[`build_polycrystal`](../structures/build/polycrystals.md) 就保持每个分子完整。分子属于包含其中心的晶粒；分子彼此过近时，删除的是整个分子。本页构建并检查一个冰的多晶。

## 结构单元 { #the-unit }

MDAPY 没有构建分子晶体的函数，因此结构单元来自文件或几行代码。这里用的是立方冰。氧原子构成金刚石点阵，每个氧原子沿它四个键中的两个各有一个氢原子，使每个键上有一个氢原子。`molecule` 列说明哪些原子属于同一个分子，拓扑（topology）包含分子的键和键角：

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal

oxygen = build_crystal("diamond", 6.35, elements="O")
centers = oxygen["positions"]
odd = np.rint(4 * oxygen.box.to_fractional(centers)).astype(int)[:, 0] % 2 == 1
bonds = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
given = np.where(odd[:, None, None], -bonds[[2, 3]], bonds[[0, 1]])
count = len(centers)
atoms = np.stack(
    [centers, centers + 0.96 * given[:, 0], centers + 0.96 * given[:, 1]], axis=1
).reshape(-1, 3)
first = 3 * np.arange(count)[:, None]
unit = (
    mp.System(atoms, oxygen.box, elements=["O", "H", "H"] * count)
    .with_columns(molecule=np.repeat(np.arange(1, count + 1), 3))
    .with_topology(
        mp.Topology(
            bonds=np.vstack([first + [0, 1], first + [0, 2]]),
            angles=first + [1, 0, 2],
        )
    )
)
```

如果从文件中读取的晶体没有 `molecule` 列，可以用 [`ChemicalSpecies`](../analysis/species.md) 找出分子：`unit.with_columns(ChemicalSpecies().compute(unit))`。

## 多晶 { #the-polycrystal }

调用方式与原子组成的晶体相同。属于不同分子的任意两个原子，距离都不小于 `min_distance`。它的默认值是结构单元中分子间最近距离的 0.7 倍，这里为 1.25 Å。示例设为 1.78 Å，略小于晶体中氢键的 1.79 Å，这样任意两个分子都不会近到足以形成化学键：

```python
ice = build_polycrystal(unit, mp.Box(100.0), 8, min_distance=1.78, seed=3)
ice["molecule"].max(), len(ice)  # 29805 个分子，89415 个原子
```

## 分子是否完整？ { #are-the-molecules-whole }

[`ChemicalSpecies`](../analysis/species.md) 只根据距离找出分子，不使用 `molecule` 列：

```python
from mdapy.analysis import ChemicalSpecies

ChemicalSpecies().compute(ice).counts()  # H2O 29805 个，没有别的
```

拓扑包含留下来的分子的键和键角。有些分子在盒子的面上被切开，`image` 列说明怎样把它们重新拼合。因此，`mdapy.io.write("ice.data", ice)` 写出的是完整的 LAMMPS data 文件。

## 是哪种冰？ { #which-ice }

[CHILL+](../analysis/chill-plus.md) 只需要氧原子。它在晶粒内部找到立方冰，在晶界处找到其他结构。

```python
from mdapy.identify import ChillPlus
from mdapy.visualization import render, write_png

water = ice.filter(element="O")
chill = ChillPlus(cutoff=3.5).compute(water)
chill.counts()  # {'other': 6196, 'cubic_ice': 20883, 'interfacial_ice': 2291, ...}
```

```python
half = water["positions.z"] < 50.0
structures = render(
    water,
    atoms=half,
    color=chill,
    width=950,
    height=700,
    box=False,
    legend=True,
)
# 由完整分子组成的薄层，按其中的氧原子选取
middle = (water["positions.z"] > 48.0) & (water["positions.z"] < 54.0)
slab = np.isin(ice["molecule"], water["molecule"][middle])
molecules = render(
    ice,
    atoms=slab,
    color="grain",
    colormap="labels",
    representation="ball_and_stick",
    bonds="topology",
    view="top",
    box=False,
    width=800,
    height=700,
    legend=True,
)
write_png("images/molecular-polycrystal.png", np.hstack([structures, molecules]))
```

![冰的多晶](images/molecular-polycrystal.png)

*左：盒子下半部分的氧原子，按 CHILL+ 识别出的结构着色。右：由完整分子组成的薄层，按晶粒着色，并画出拓扑中的键。*

晶界处的氢键不遵循冰规则（ice rules）。如果要计算任何依赖氢键的量，请先用水的势函数弛豫这个多晶。

## 另见 { #see-also }

- [多晶与孪晶](../structures/build/polycrystals.md)。
- [化学物种](../analysis/species.md)和 [CHILL+](../analysis/chill-plus.md)。
- [渲染](../analysis/visualization/rendering.md)。

下一篇（分子动力学部分）：[铜团簇的熔化](cluster-melting.md)。

<!-- translated from ad12332b1e0b -->
