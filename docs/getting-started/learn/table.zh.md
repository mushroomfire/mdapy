# 1. 晶体就是一张表

这八节短课教你在 Python 中使用 MDAPY。每一课都能单独运行，不需要输入文件，最后都有可以动手尝试的内容。三个想法贯穿所有课程，本课讲前两个：

1. **体系就是一张原子表加一个盒子。**
2. **体系从不改变。** 每次修改都生成一个新的体系。
3. **每种分析的用法都一样**（[第 2 课](analyses.md)）。

你只需要 [MDAPY 本身](../installation.md)。请按顺序运行一课中的各段代码，例如在 notebook 中。这些课把图片保存在 `images` 文件夹中，所以请先在运行 Python 的地方创建这个文件夹。

## 搭建并打印它 { #build-something-and-print-it }

`build_crystal` 由结构、晶格常数（Å）和元素搭建晶体。`repeat` 是沿每个方向的晶胞数：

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

拿到每个新体系，都先打印它。你会看到它有多少个原子，盒子有多大，有哪些列。

## 按名称读取列 { #read-a-column-by-its-name }

原子的所有数据都是列，每一列的读法都相同。你得到一个 NumPy 数组，每个原子一行：

```python
crystal["positions"]  # (2048, 3)，单位 Å
crystal["positions.z"]  # 单个分量，(2048,)
crystal["element"]  # ['Cu', 'Cu', ...]
crystal["positions.x**2 + positions.y**2"]  # 基于各列的表达式
crystal.box.volume  # 单位 Å³
```

## 修改它：得到新的体系 { #change-it-you-get-a-new-system }

`with_columns` 添加一列或替换一列。值可以是任何 NumPy 数组，每个原子一个值。这里每个原子随机地变成铜或镍：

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

`crystal` 本身仍是纯铜。因为体系从不改变，你可以保留每一步的体系，之后再比较它们。

## 选择原子 { #select-atoms }

`filter` 保留满足条件的原子。你可以把条件写成字符串，也可以给出某一列必须有的值，或者两者都用：

```python
top = alloy.filter("positions.z > 20")
nickel = alloy.filter(element="Ni")
top_nickel = alloy.filter("positions.z > 20", element="Ni")
print(len(top), len(nickel), len(top_nickel))
```

```text
512 1066 263
```

## 这张表是 polars DataFrame { #the-table-is-a-polars-dataframe }

其他的事都可以用 `system.table` 来做。它是 [polars](https://pola.rs) 的 DataFrame，可以使用这个包的所有工具。下面这一行统计每种元素的原子数：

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

## 查看它，保存它 { #look-at-it-and-save-it }

`render` 画出体系并保存图片。`atoms` 选择要画的原子。这里只画 x 较小的原子，相当于把晶体切开：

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

*合金中 x 小于 15 Å 的那一半。铜和镍随机地占据 fcc 晶格的格点。*

`write` 把体系本身保存到文件，`read` 再读入它。格式由文件名决定：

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

1. 搭建晶格常数为 3.303 Å 的 bcc 钽。
2. 添加一列 `layer`，它的值是 z 除以 3.303 的整数部分。然后用 `color="layer"` 按这一列给图片着色，并使用 `colormap="labels"`，它给每个值一种单独的颜色。

??? note "参考答案"

    ```python
    tantalum = build_crystal("bcc", 3.303, elements="Ta", repeat=(10, 10, 10))
    layered = tantalum.with_columns(layer=(tantalum["positions.z"] // 3.303).astype(int))
    render(layered, "images/layers.png", color="layer", colormap="labels")
    ```

下一课：[向原子提问](analyses.md)。关于本课的更多内容，见[原子体系](../../structures/system.md)、[修改原子体系](../../structures/changing.md)、[选择与排序原子](../../structures/selecting.md)和[渲染](../../analysis/visualization/rendering.md)。

<!-- translated from 82fafb63b449 -->
