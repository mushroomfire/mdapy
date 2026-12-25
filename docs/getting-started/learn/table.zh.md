# 1. 晶体就是一张表

八节简短的教程讲授 MDAPY 的 Python 用法。每节都可以独立运行，不需要任何输入文件，结尾有可以动手尝试的内容。三个理念贯穿全部教程，本课讲前两个：

1. **原子体系由一张原子表和一个盒子组成。**
2. **原子体系从不改变。** 每次修改都生成一个新的体系。
3. **所有分析的用法都一样**（[第 2 课](analyses.md)）。

## 构建一个结构并打印它 { #build-something-and-print-it }

```python
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
print(crystal)
```

```text
System: 2048 atoms (Cu2048)
  box:      28.92 × 28.92 × 28.92 Å, orthogonal, periodic x y z
  columns:  positions (3), element
```

拿到任何原子体系后首先要做的就是打印它：它会告诉你原子、盒子以及现有的列。

## 按名称读取列 { #read-a-column-by-its-name }

关于原子的一切都是一列，每一列的读取方式相同。得到的是一个 NumPy 数组，每个原子一行：

```python
crystal["positions"]  # (2048, 3)，单位 Å
crystal["positions.z"]  # 单个分量，(2048,)
crystal["element"]  # ['Cu', 'Cu', ...]
crystal["positions.x**2 + positions.y**2"]  # 基于各列的表达式
crystal.box.volume  # 单位 Å³
```

## 修改它：得到一个新体系 { #change-it-you-get-a-new-system }

用 `with_columns` 给部分原子换成另一种元素。数组可以是任意每个原子一个值的 NumPy 数组：

```python
import numpy as np

rng = np.random.default_rng(0)
alloy = crystal.with_columns(element=rng.choice(["Cu", "Ni"], len(crystal)))
print(alloy)
```

```text
System: 2048 atoms (Ni1066 Cu982)
  box:      28.92 × 28.92 × 28.92 Å, orthogonal, periodic x y z
  columns:  positions (3), element
```

`crystal` 仍然是纯铜。由于没有任何东西会在你不知情的情况下改变，你可以保留每一步的体系并进行比较。

## 选择原子 { #select-atoms }

`filter` 保留满足条件的原子，条件按你口头描述的方式书写：

```python
top = alloy.filter("positions.z > 20")
nickel = alloy.filter(element="Ni")
top_nickel = alloy.filter("positions.z > 20", element="Ni")
print(len(top), len(nickel), len(top_nickel))
```

```text
512 1066 263
```

## 表是一个 polars DataFrame { #the-table-is-a-polars-dataframe }

其他任何需求，可以用 `system.table`，它是一个 [polars](https://pola.rs) DataFrame：

```python
print(alloy.table.group_by("element").len().sort("element"))
```

```text
shape: (2, 2)
┌─────────┬──────┐
│ element ┆ len  │
│ ---     ┆ ---  │
│ enum    ┆ u32  │
╞═════════╪══════╡
│ Ni      ┆ 1066 │
│ Cu      ┆ 982  │
└─────────┴──────┘
```

## 查看并保存 { #look-at-it-and-save-it }

`render` 绘制原子体系。`atoms` 选择要显示哪些原子，因此用一个 x 较小原子的掩码就可以把晶体切开：

```python
from mdapy.visualization import render

render(
    alloy,
    "images/alloy.png",
    atoms=alloy["positions.x"] < 15,
    width=900,
    height=600,
    legend=True,
)
```

![切开的随机铜镍合金](images/alloy.png)

*fcc 晶格上随机分布的铜和镍，x 小于 15 Å 的那一半。*

`mdapy.io.write` 和 `mdapy.io.read` 支持任何常见格式，由文件名决定：

```python
from mdapy.io import read, write

write("alloy.xyz", alloy)
back = read("alloy.xyz")
print(len(back))
```

```text
2048
```

## 动手试试 { #try-it }

1. 构建晶格常数为 3.303 Å 的 bcc 钽。
2. 添加一列 `layer`，其值为 z 除以 3.303 的整数部分，并用 `color="layer"` 和离散色图 `colormap="labels"` 按它给图片着色。

??? note "参考答案"

    ```python
    tantalum = build_crystal("bcc", 3.303, elements="Ta", repeat=(10, 10, 10))
    layered = tantalum.with_columns(layer=(tantalum["positions.z"] // 3.303).astype(int))
    render(layered, "images/layers.png", color="layer", colormap="labels")
    ```

下一课：[向原子提问](analyses.md)。本课对应的参考页面是[原子体系](../../structures/system.md)、[修改原子体系](../../structures/changing.md)、[选择与排序原子](../../structures/selecting.md)和[渲染](../../analysis/visualization/rendering.md)。

<!-- translated from 1553bd81ee53 -->
