# 冰

`build_ice` 搭建氢原子无序的冰，水结成的冰就是这样。氧原子位于规则的点阵上，水分子的取向则是随机的，但仍然遵守**冰规则**（ice rules）：每个分子给出两个氢键、接受两个氢键，每个氢键上恰好有一个氢原子（[Bernal 和 Fowler 1933](../../reference/references.md#bernal1933)，[Pauling 1935](../../reference/references.md#pauling1935)）。整个盒子的净偶极矩为零。`build_ice` 只搭建几何结构，不涉及势函数，也不做模拟。

```python
import mdapy as mp
from mdapy.build import build_ice
from mdapy.io import write

# 六方冰：4 x 3 x 3 个晶胞，每个晶胞 8 个分子，带 TIP3P 电荷、键和键角
ice = build_ice("Ih", repeat=(4, 3, 3), water="TIP3P", seed=1)
write("ice.data", ice)  # atom_style 为 full 的 LAMMPS data 文件

# 立方冰，分子取实验几何构型，不带电荷
cubic = build_ice("Ic", repeat=3, seed=1)
```

模拟熔化或凝固时，常常要让冰和液态水相邻。把盒子沿 z 方向加倍，再用 [`pack_molecules`](molecules.md) 填满空着的一半：

```python
import polars as pl
from mdapy.build import Block, pack_molecules
from mdapy.transform import unwrap

whole = unwrap(ice)  # 让分子不被盒子的面切开
lengths = whole.box.matrix.diagonal()
both = pack_molecules(
    whole.with_box(mp.Box(lengths * [1, 1, 2])),
    "TIP3P",
    density=1.0,
    region=Block(z=(lengths[2], None)),
    seed=1,
)
# 液态水的键和键角另有类型编号；把所有水改成同一种类型
one = pl.lit(1, dtype=pl.Int32)
topology = both.topology
both = both.with_topology(
    mp.Topology(
        bonds=topology.bonds.with_columns(type=one),
        angles=topology.angles.with_columns(type=one),
    )
)
```

下面的代码画出这三个结构：

```python
import numpy as np
from mdapy.transform import wrap
from mdapy.visualization import render, write_png

pictures = [
    render(
        system,
        representation="ball_and_stick",
        view=view,
        box_radius=0.08,
        width=width,
        height=450,
    )
    for system, view, width in (
        (ice, (0, 0, -1), 450),
        (cubic, (-1, -1, 0), 450),
        (wrap(both), (0, 1, 0), 350),
    )
]
write_png("images/ice.png", np.hstack(pictures))
```

![六方冰、立方冰，以及与液态水相邻的冰](images/ice.png)

*沿 c 轴看到的六方冰（左），沿面对角线看到的立方冰（中），以及下半部分为六方冰、上半部分为液态水的体系（右）。两种冰以不同的方式堆叠由六个分子组成的环。*

得到的结构只是模拟的起点。测量任何性质之前，先用你选择的势函数弛豫并平衡它。

## 结构与晶胞 { #structures-and-cells }

| `structure` | 冰 | 氧原子点阵 | 含 8 个分子的晶胞 |
|---|---|---|---|
| `"Ih"` | 六方冰 | 六方金刚石（lonsdaleite） | 正交晶胞，a × √3 a × c，c 轴沿 z |
| `"Ic"` | 立方冰 | 金刚石 | 立方晶胞，边长 a |

冰 Ih 的默认晶胞为 a = 4.51842 Å、c = 7.35556 Å，是 250 K 下的实测值（[Röttger 等 1994](../../reference/references.md#rottger1994)），对应的密度是 0.920 g/cm³。冰 Ic 默认取 a = 6.3835 Å，使两者密度相同。其他温度或压强下，请传入 `a` 和 `c`，或者 `density`。

## 参数 { #parameters }

`build_ice(structure="Ih", repeat=(1, 1, 1), *, water="water", a=None, c=None, density=None, seed=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `structure` | str | `"Ih"` | | `"Ih"` 或 `"Ic"` |
| `repeat` | int32 或 3 个 int32 | `(1, 1, 1)` | | 沿 x、y、z 方向的晶胞数 |
| `water` | str | `"water"` | | 分子：实验几何构型的 `"water"`，或者水模型 `"SPC/E"`、`"TIP3P"`（同时设置电荷）。见[填充分子](molecules.md#molecules) |
| `a` | float64 | 见上文 | Å | 晶格常数 |
| `c` | float64 | 见上文 | Å | 冰 Ih 的晶格常数 c。只给 `a` 时，c/a 保持不变 |
| `density` | float64 | | g/cm³ | 用来代替 `a` 和 `c`，c/a 保持不变 |
| `seed` | int64 或 `numpy.random.Generator` | | | 决定分子的取向。同一个种子得到同一个结构 |

## 结果 { #results }

`build_ice` 返回一个周期性的 `System`，每个晶胞有 8 个分子，每个分子的原子顺序都是 O、H、H。

- `molecule` 从 1 开始给分子编号，拓扑中每个分子有两个键和一个键角。
- `"SPC/E"` 和 `"TIP3P"` 带有 `charge` 列。这时 LAMMPS data 文件的 atom_style 为 `full`，否则为 `molecular`。
- 原子已卷回盒内。对于被盒子切开的分子，`image` 记录如何把它拼完整，例如用 [`unwrap`](transform.md)。
- 氧原子位于点阵格点上，分子是刚性的，键长和键角由 `water` 决定。每个分子位于它给出的两个氢键所在的平面内，分子的角平分线与这两个氢键的角平分线重合。`"water"` 和 `"TIP3P"` 的 H–O–H 角小于两个氢键之间的夹角，所以每个 O–H 键偏离氢键约 2.5°。`"SPC/E"` 的键角正好是正四面体角。
- 所有分子的偶极矩之和为零（在舍入误差内）。

如果冰 Ih 的 c/a 不等于正四面体对应的 √(8/3)，分子仍按正四面体的方向摆放。默认晶胞下两者相差约 0.1°。

可以用 [CHILL+](../../analysis/chill-plus.md) 检查氧原子点阵：

```python
from mdapy.identify import ChillPlus

oxygen = ice.filter("element == 'O'")
types = ChillPlus().compute(oxygen).structure  # 每个分子都是 hexagonal_ice
```

## 工作原理 { #how-it-works }

氧原子和氢键构成一个网络，每个格点上有四个键。氢原子靠近键的哪一端，这个键就有了方向，冰规则要求每个格点上两个键向外、两个键向内。MDAPY 从一个晶胞的无偶极排布出发，周期性地重复它，然后反复随机选取首尾同向的闭合回路并把它反向，这样冰规则始终成立（[Rahman 和 Stillinger 1972](../../reference/references.md#rahman1972)）。寻找回路时，从一个随机的分子出发，沿随机的出边前进，直到路径与自身相交（[Barkema 和 Newman 1998](../../reference/references.md#barkema1998)）。

一个回路和它的反向回路被选中的概率相同。因此经过许多次反向之后，这些操作能够到达的每一种构型出现的概率都相等。只有绕周期盒子一圈的回路才会改变偶极矩，MDAPY 只在偶极矩为零时返回结构。

- 分子数不超过 1000 时，中间过程允许经过带偶极矩的构型。对 16 个分子的冰 Ih 晶胞，穷举搜索找到 380 种无偶极矩的构型，`build_ice` 返回每一种的频率在统计误差内相同。
- 分子数超过 1000 时，MDAPY 拒绝会产生偶极矩的回路。我们没有证明这样仍能到达所有无偶极矩的构型。

MDAPY 对每个分子抽取两个回路，总数至少 5000。在 Apple M5 上，100 000 个分子约需 1.4 s。

## 错误 { #errors }

遇到下面几种情况，`build_ice` 抛出 `InvalidParameter`：

- `structure` 或 `water` 的名称未知，或者 `repeat` 不是一个正整数或三个正整数；
- `a`、`c` 或 `density` 不是正数；
- 为冰 Ic 给了 `c`，或者同时给了 `density` 和 `a` 或 `c`。

## 另见 { #see-also }

- [填充分子](molecules.md)搭建液态水。
- [晶体](crystals.md)搭建六方金刚石和金刚石点阵本身。
- [拓扑](../topology.md)介绍键和键角。

<!-- translated from e02d90c752ad -->
