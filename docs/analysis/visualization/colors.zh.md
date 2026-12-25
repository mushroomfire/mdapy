# 原子着色 { #coloring-atoms }

三个函数给体系的原子着色，并把颜色保存在它的 `color` 列中，[`render`](rendering.md) 默认绘制该列，下一次着色也从它开始：

| 函数 | 着色方式 | 对应 OVITO 的 |
|---|---|---|
| `color_coding(system, column, *, colormap="rainbow", value_range=None, atoms=None)` | 按某列的值经色图着色 | color coding |
| `color_by_type(system, column, *, atoms=None)` | 某列的每个值一种颜色 | color by type |
| `assign_color(system, color, *, atoms=None)` | 一种颜色 | assign color |

每个函数给全部原子着色，或只给 `atoms` 指定的原子着色（掩码，如 [`System.where`](../../structures/selecting.md#masks) 给出的，或索引）；其他原子保留原有颜色。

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

画出这三个体系，每个带一个图例。颜色列只保存颜色，所以图例需要说明它们的含义：色条需要数值和色图，类型的颜色需要名称到颜色的映射：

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

*左：从最低到最高的 z 呈彩虹色，用同一色图由数值绘出。中：Al、Cu、Ni 各一种颜色。右：在按元素着色之上，一层为深灰色。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `column` | str | | 对 `color_coding`，是数值列、某个分量（如 `"velocities.z"`）或表达式；对 `color_by_type`，是单分量的列（如 `"element"`、`"type"` 或 `"cluster"`）或表达式 |
| `colormap` | str | `"rainbow"` | [`COLORMAPS`](rendering.md#colormaps) 之一 |
| `value_range` | (float64, float64) | 有限值范围 | 色图两端对应的值；默认为被着色原子中最小和最大的有限值；超出的值取所在端的颜色 |
| `color` | color | | `"#rrggbb"`、名称（如 `"red"`）或三个 0 到 1 的数 |
| `atoms` | mask or indices | 全部 | 被着色的原子 |

`color_by_type` 把各个值按递增顺序依次赋以 `LABEL_COLORS` 的颜色：十二种互不相同的颜色，第十三个值又取第一种。

## 结果 { #results }

每个函数都返回体系，其 `color` 列为 (N, 3) 的 0 到 1 颜色；其他列保持原样。

## 原子的颜色和半径 { #the-colors-and-radii-of-atoms }

`atom_colors(system, color=None, *, colormap="viridis",
value_range=None, elements=None)` 给出 `render` 绘制时的 (N, 3) 颜色：即 [`render`](rendering.md#parameters) 所接受的 `color` 的颜色，默认为 `color` 列，没有该列时为元素的颜色；`elements`（如 `{"Cu": "#d4875a"}`）中给出的颜色替代元素自身的颜色。
`atom_radii(system, kind="display", *, elements=None, scale=1.0)` 给出 (N,) 半径（Å）：即 `radius` 列，没有该列时为该类元素半径（`"display"`、`"covalent"` 或 `"vdw"`），`elements` 中给出的替代元素自身的；各自再乘以 `scale`。

只有 `type` 列而没有 `element` 列的体系（如 `id type x y z` 的 LAMMPS dump），以原子类型代替元素，命名为 `Type 1`、`Type 2` 等：每种有自己的颜色，类型 k 取 `TYPE_COLORS[(k - 1) % 9]`，半径全部相同，因为类型不说明大小。`elements` 接受这些名称，如 `{"Type 2": "#222222"}`；`atom_names(system)` 给出每个原子的名称，元素 X 的原子也按类型命名。

要给类型指定元素，读文件时用 [`elements=`](../../reference/formats/lammps-dump.md)：颜色和半径就按这些元素取，由它写出的文件也带有元素。

```python
from mdapy.io import read_trajectory, write
from mdapy.visualization import atom_names

typed = alloy.with_columns(type=np.arange(len(alloy)) % 2 + 1).drop("element")
write("types.dump", typed)
frames = read_trajectory("types.dump", elements=["Cu", "X"])
print(sorted(set(atom_names(frames[0]))))  # ['Cu', 'Type 2']
```

```python
colors = atom_colors(alloy, elements={"Al": "#9ecae1"})
radii = atom_radii(alloy, elements={"Al": 1.0}, scale=0.8)
picture = render(alloy, color=colors, radius=radii, width=400, height=400)
```

## 元素的颜色 { #the-colors-of-elements }

每种元素有自己的颜色，色调与结构类型的颜色一致：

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

元素在有惯用色调时就取该色调：氧为红色，氮为蓝色，碳为深灰色，硫为黄色，铜为铜色，金为金色，铁为铁锈色。在合金和化合物中一起出现的元素，如 Al、Zr 和 Cu，Cr、Co 和 Ni，或 W、Mo、Ta、Nb 和 V，红绿色盲读者也能分辨。103 种元素中一些很少一起出现的元素看起来相似；从 Rf 起的元素共用一种灰色。`elements=` 可给某元素另一种颜色。

## 结构的颜色 { #the-colors-of-structures }

同一结构在找出它的每一种分析中颜色相同：

| 结构 | 颜色 | |
|---|---|---|
| `other` | 白色 | `#f1ede4` |
| `fcc` | 浅蓝 | `#7bb4f5` |
| `hcp` | 红色 | `#d32b48` |
| `bcc` | 琥珀色 | `#f3aa02` |
| `ico` | 绿色 | `#50c697` |
| `sc` | 紫色 | `#9a7cf0` |
| `cubic_diamond` | 青色 | `#1b9db1` |
| `hexagonal_diamond` | 橙色 | `#ed733f` |
| `graphene` | 石板灰 | `#5c6b82` |

红绿色盲读者也能分辨它们。[金刚石的近邻](../diamond.md#results)、[各种冰](../chill-plus.md#definition)、[化学有序](../ptm.md)、[面缺陷](../planar-faults.md)和[位错线](../dislocations.md)取这些颜色，或它们更浅、更深的色调。

每个分析把自己的颜色保存为 `COLORS`（按其 `NAMES` 的顺序），结果中为 `colors`。要用其他颜色绘制，请给出每个原子的颜色和图例：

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

色图或颜色未知、`color_coding` 给了文本列、列有多个分量，或掩码错误时，抛出 `InvalidParameter`。

## 另见 { #see-also }

- OVITO [Color coding](https://docs.ovito.org/reference/pipelines/modifiers/color_coding.html)、[Color by type](https://docs.ovito.org/reference/pipelines/modifiers/color_by_type.html) 和 [Assign color](https://docs.ovito.org/reference/pipelines/modifiers/assign_color.html)。

<!-- translated from 8697917aaf04 -->
