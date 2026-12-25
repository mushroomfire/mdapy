# 原子着色 { #coloring-atoms }

颜色在图中显示原子的性质。三个函数计算颜色，并把它们保存在体系的 `color` 列中。[`render`](rendering.md) 默认用这些颜色画原子，你也可以继续调用这些函数，一步步修改颜色：

| 函数 | 怎样给原子着色 | 在 OVITO 中 |
|---|---|---|
| `color_coding(system, column, *, colormap="rainbow", value_range=None, atoms=None)` | 按某一列的值，通过色图 | color coding |
| `color_by_type(system, column, *, atoms=None)` | 某一列的每个值一种颜色 | color by type |
| `assign_color(system, color, *, atoms=None)` | 用单一颜色 | assign color |

每个函数给所有原子着色，或只给你用 `atoms` 选出的原子着色，它可以是 [`System.where`](../../structures/selecting.md#masks) 得到的掩码，也可以是索引。其他原子的颜色不变。

下面的例子给一块合金着色：先按高度，再按元素，最后把其中一层涂成单一颜色：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import (
    assign_color,
    atom_colors,
    atom_radii,
    color_by_type,
    color_coding,
    render,
)

alloy = build_crystal("fcc", 3.6, elements="Cu", repeat=(8, 8, 8))
rng = np.random.default_rng(7)
alloy = alloy.with_columns(element=rng.choice(["Cu", "Ni", "Al"], size=len(alloy)))

by_height = color_coding(alloy, "positions.z")  # 从下到上为彩虹色
by_element = color_by_type(alloy, "element")
layer = alloy.where("positions.z > 12 and positions.z < 16")
marked = assign_color(by_element, "#222222", atoms=layer)
```

下一段代码画出这三个体系，并加上图例。`color` 列只包含颜色，不包含它们的含义，所以你要向图例说明含义。色条需要数值和色图，类型的颜色需要从名称到颜色的映射：

```python
from mdapy.visualization import write_png

element = np.asarray(alloy["element"])
kinds = {kind: by_element["color"][element == kind][0] for kind in np.unique(element)}
options = dict(view="iso", width=520, height=400)
write_png(
    "images/colors.png",
    np.hstack(
        [
            render(
                by_height,
                color=alloy["positions.z"],
                colormap="rainbow",
                legend="z (Å)",
                **options,
            ),
            render(by_element, legend=kinds, **options),
            render(marked, legend=kinds | {"the layer": "#222222"}, **options),
        ]
    ),
)
```

![按高度、按元素着色的原子，以及用一种颜色标出的一层](images/colors.png)

*Al、Cu 和 Ni 的合金的三种着色。左：按 z，用 rainbow 色图，从最低值到最高值。中：按元素。右：按元素，其中一层为深灰色。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `column` | str | | 对 `color_coding`：数值列、`"velocities.z"` 这样的分量，或表达式。对 `color_by_type`：只有一个分量的列，例如 `"element"`、`"type"` 或 `"cluster"`，或表达式 |
| `colormap` | str | `"rainbow"` | [`COLORMAPS`](rendering.md#colormaps) 之一 |
| `value_range` | (float64, float64) | 有限值的范围 | 色图两端对应的值，默认为着色的原子中最小和最大的有限值。超出一端的值取该端的颜色 |
| `color` | 颜色 | | `"#rrggbb"`、`"red"` 这样的名称，或三个从 0 到 1 的数 |
| `atoms` | 掩码或索引 | 全部 | 要着色的原子 |

`color_by_type` 把 `LABEL_COLORS` 的十二种不同颜色按递增顺序分给各个值。第十三个值又用第一种颜色。

## 结果 { #results }

每个函数返回体系，它的 `color` 列是从 0 到 1 的 (N, 3) 颜色。其他列不变。

## 原子的颜色和半径 { #the-colors-and-radii-of-atoms }

两个函数返回 `render` 所用的颜色和半径，便于你修改：

- `atom_colors(system, color=None, *, colormap="viridis", value_range=None, elements=None)` 返回 (N, 3) 颜色。`color` 与 [`render`](rendering.md#colors-of-the-atoms) 中相同。默认的颜色来自 `color` 列，没有这一列时来自元素。`elements` 替换某些元素的颜色，例如 `{"Cu": "#d4875a"}`。
- `atom_radii(system, kind="display", *, elements=None, scale=1.0)` 返回 (N,) 半径，单位为 Å。它们来自 `radius` 列，没有这一列时来自元素，这时 `kind` 为 `"display"`、`"covalent"` 或 `"vdw"`。`elements` 替换某些元素的半径，`scale` 乘以所有半径。

```python
colors = atom_colors(alloy, elements={"Al": "#9ecae1"})
radii = atom_radii(alloy, elements={"Al": 1.0}, scale=0.8)
picture = render(alloy, color=colors, radius=radii, width=400, height=400)
```

**有类型而没有元素的体系。** 列为 `id type x y z` 的 LAMMPS dump 有 `type` 列而没有 `element` 列。这时 MDAPY 用类型代替元素，命名为 `Type 1`、`Type 2` 等等。类型 k 的颜色是 `TYPE_COLORS[(k - 1) % 9]`。所有类型的半径相同，因为类型不包含大小的信息。`elements` 接受这些名称，例如 `{"Type 2": "#222222"}`。`atom_names(system)` 返回每个原子的名称。未知元素 X 的原子也按类型命名。

要给类型指定元素，读取文件时用 [`elements=`](../../reference/formats/lammps-dump.md)。这样原子就有这些元素的颜色和半径，由体系写出的文件也包含元素：

```python
from mdapy.io import read_trajectory, write
from mdapy.visualization import atom_names

typed = alloy.with_columns(type=np.arange(len(alloy)) % 2 + 1).drop("element")
write("types.dump", typed)
frames = read_trajectory("types.dump", elements=["Cu", "X"])
print(sorted(set(atom_names(frames[0]))))  # ['Cu', 'Type 2']
```

## 元素的颜色 { #the-colors-of-elements }

每种元素有自己的颜色，色调与结构的颜色一致：

```python
import numpy as np
from mdapy.elements import SYMBOLS
from mdapy.visualization import element_colors, plot


def place(z):  # 元素周期表中的列和行
    if 57 <= z <= 70 or 89 <= z <= 102:
        return 3 + (z - 57) % 32, 8.4 + (z > 70)
    last = np.array([0, 2, 10, 18, 36, 54, 86, 118])  # 稀有气体
    row = np.searchsorted(last, z)
    first, k = z - last[row - 1], z - last[row]
    return (first if first <= (1 if row == 1 else 2) else 18 + k), row


symbols = SYMBOLS[1:104]
with plot.style():
    fig, ax = plot.figure("double", 95)
    for z, (symbol, color) in enumerate(zip(symbols, element_colors(symbols)), 1):
        x, y = place(z)
        dark = color @ [0.3, 0.6, 0.1] < 0.55
        ax.scatter(x, y, s=330, color=color, edgecolor="0.4", linewidth=0.4)
        ax.text(x, y, symbol, ha="center", va="center", color="w" if dark else "k")
    ax.set(xlim=(0.4, 18.6), ylim=(10.1, 0.4))
    ax.axis("off")
    plot.save(fig, "images/element-colors", formats=("png",))
```

![元素周期表中各元素的颜色](images/element-colors.png)

如果一种元素有惯用的颜色，MDAPY 就用它的色相：氧为红色，氮为蓝色，碳为深灰色，硫为黄色，铜和金为这两种金属的颜色，铁为铁锈色。在合金和化合物中一起出现的元素，颜色对红绿色盲的读者也能区分，例如 Al、Zr 和 Cu；Cr、Co 和 Ni；W、Mo、Ta、Nb 和 V。元素共有 103 种，有些很少一起出现的元素看起来相近。从 Rf 起的元素共用一种灰色。要给某种元素换一种颜色，请用 `elements=`。

## 结构的颜色 { #the-colors-of-structures }

同一种结构在所有识别它的分析中颜色相同：

| 结构 | 颜色 | |
|---|---|---|
| `other` | 白色 | `#f1ede4` |
| `fcc` | 浅蓝色 | `#7bb4f5` |
| `hcp` | 红色 | `#d32b48` |
| `bcc` | 琥珀色 | `#f3aa02` |
| `ico` | 绿色 | `#50c697` |
| `sc` | 紫色 | `#9a7cf0` |
| `cubic_diamond` | 蓝绿色 | `#1b9db1` |
| `hexagonal_diamond` | 橙色 | `#ed733f` |
| `graphene` | 石板灰色 | `#5c6b82` |

红绿色盲的读者也能区分这些颜色。[金刚石的近邻](../diamond.md#results)、[各种冰](../chill-plus.md#definition)、[有序结构](../ptm.md)、[面缺陷](../planar-faults.md)和[位错线](../dislocations.md)使用同样的颜色，或它们较浅、较深的色调。

每个分析的类把它的颜色放在 `COLORS` 中，顺序与 `NAMES` 相同，它的结果把颜色放在 `colors` 中。要用其他颜色画图，请把每个原子的颜色和图例交给 `render`：

```python
from mdapy.identify import CommonNeighborAnalysis

found = CommonNeighborAnalysis().compute(alloy)
mine = np.array(found.colors)
mine[found.names.index("fcc")] = [0.6, 0.8, 0.6]
picture = render(
    alloy,
    color=mine[found.structure],
    legend=dict(zip(found.names, mine)),
    width=400,
    height=400,
)
```

## 错误 { #errors }

遇到下面的情况，这些函数会抛出 `InvalidParameter`：

- 色图或颜色未知；
- `color_coding` 用于文本列；
- 列有几个分量；
- `atoms` 不是有效的掩码或索引。

## 另见 { #see-also }

- OVITO 中相同的功能是 [Color coding](https://docs.ovito.org/reference/pipelines/modifiers/color_coding.html)、[Color by type](https://docs.ovito.org/reference/pipelines/modifiers/color_by_type.html) 和 [Assign color](https://docs.ovito.org/reference/pipelines/modifiers/assign_color.html)。

<!-- translated from d232425d8082 -->
