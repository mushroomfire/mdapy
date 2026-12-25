# 分子多晶

分子晶体在晶界处不能把分子切断。当结构单元带有 `molecule` 列时，[`build_polycrystal`](../structures/build/polycrystals.md) 会保持每个分子完整：分子属于包含其中心的晶粒；对相距过近的分子，则整个分子地删除。本页构建一个冰的多晶并加以检查。

## 结构单元 { #the-unit }

MDAPY 没有分子晶体的构建器，因此结构单元来自文件或几行代码。这里用的是立方冰：氧原子位于金刚石点阵上，每个氧沿其四个键中的两个各带一个氢原子，使每个键上恰有一个氢。`molecule` 列指明哪些原子属于同一分子，拓扑（topology）中保存它们的键和键角：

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

不含分子信息的文件可由 [`ChemicalSpecies`](../analysis/species.md) 得到分子：`unit.with_columns(ChemicalSpecies().compute(unit))`。

## 多晶 { #the-polycrystal }

调用方式与原子体系相同。不同分子的两个原子之间距离不会小于 `min_distance`。其默认值是结构单元中分子间最近距离的 0.7 倍，这里为 1.25 Å。取 1.78 Å（略小于晶体中氢键的 1.79 Å）时，任何两个分子都不会近到处于化学键的作用范围内：

```python
ice = build_polycrystal(unit, mp.Box(100.0), 8, min_distance=1.78, seed=3)
ice["molecule"].max(), len(ice)  # 29805 个分子，89415 个原子
```

## 分子是否完整？ { #are-the-molecules-whole }

[`ChemicalSpecies`](../analysis/species.md) 仅根据原子间距离找出分子，不使用 `molecule` 列：

```python
from mdapy.analysis import ChemicalSpecies

ChemicalSpecies().compute(ice).counts()  # H2O 29805 个，没有别的
```

键和键角随分子一起保留，`image` 列说明如何把被盒子边界卷回的分子拼合起来，因此 `mdapy.io.write("ice.data", ice)` 即可生成 LAMMPS 的 data 文件。

## 是哪种冰？ { #which-ice }

[CHILL+](../analysis/chill-plus.md) 只考察氧原子：晶粒内部是立方冰，晶界处是其他结构。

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

晶界处的氢键不遵循冰的成键规则，因此在计算任何依赖它们的量之前，应先用水的势函数弛豫该多晶。

## 另见 { #see-also }

- [多晶与孪晶](../structures/build/polycrystals.md)。
- [化学物种](../analysis/species.md)和 [CHILL+](../analysis/chill-plus.md)。
- [渲染](../analysis/visualization/rendering.md)。

下一篇（分子动力学部分）：[铜团簇的熔化](cluster-melting.md)。

<!-- translated from 8d1de23d86da -->
