# 正交胞

有些程序和方法要求盒子的角都是直角。`mdapy.transform.orthogonal_cell` 为晶体找出这样的盒子，它的三个矢量分别沿 x、y 和 z。例如，金属的六方晶胞中 **a** 与 **b** 的夹角是 120°，它会变成一个长方形的晶胞。沿每个轴，这个函数把盒子的晶格矢量组合起来，取正好沿着这个轴的组合中最短的一个，和 atomsk 的 orthogonal cell 一样。

```python
from mdapy.build import build_crystal
from mdapy.transform import orthogonal_cell, replicate

magnesium = build_crystal("hcp", 3.21, c=5.21, elements="Mg")  # 2 个原子
cell = orthogonal_cell(magnesium)
len(cell)  # 4
cell.box.lengths  # Å，[3.21, 5.56, 5.21]：a、a √3 和 c

many = replicate(magnesium, (2, 2, 1))
len(orthogonal_cell(many))  # 16：2 × 2 晶胞的盒子给出 2a 和 2a √3
len(orthogonal_cell(many, minimal=True))  # 4：从原胞出发
```

下面画出六方晶胞和正交胞，各重复 3 × 3 次：

```python
import numpy as np
from mdapy.visualization import render, write_png

pictures = [
    render(replicate(system, (3, 3, 1)), width=500, height=500, view="top")
    for system in (magnesium, cell)
]
write_png("images/orthogonal-cell.png", np.hstack(pictures))
```

![镁的六方晶胞和正交胞](images/orthogonal-cell.png)

*沿 z 方向看到的镁。左：3 × 3 个六方晶胞，每个有两个原子。右：3 × 3 个正交胞，每个有四个原子。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体，盒子在每个方向都是周期的 |
| `minimal` | bool | `False` | | 是否从晶体的[原胞](../../properties/phonons.md)出发，这样得到的正交胞最小。默认从盒子出发，和 atomsk 一样，所以如果盒子里有好几个周期，得到的晶胞也会更大 |
| `max_search` | int32 | 20 | | 尝试各种组合时，每个晶格矢量的最大倍数 |
| `tolerance` | float64 | 1e-6 | Å | 一个组合最多可以偏离坐标轴多远 |

不是每个晶体都有沿 x、y、z 的正交胞，因为它必须在这三个方向上都有晶格矢量。沿晶轴搭建的晶体有这样的矢量，转过任意角度的晶体则没有。

## 结果 { #results }

这个函数返回一个 `System`，盒子的三个矢量分别沿 x、y 和 z，原点和原来的盒子相同。盒子里填满原来原子的副本，用 `minimal` 时则是原胞中原子的副本，每一列都会复制。如果出发时的盒子已经是沿 x、y、z 的正交盒子，就直接返回那个体系：原来的晶体，或者用 `minimal` 时它的原胞。

- **id 和分子。** 每个副本的 `id` 和大于 0 的 `molecule` 编号，都按原体系中的最大值依次错开，和 [`replicate`](transform.md#results) 一样。
- **镜像标志。** 有 `image` 列时，原子按未卷回的位置放置，并得到新盒子的镜像标志。
- **拓扑。** 每个键、键角、二面角和反常二面角连接的都是彼此相邻的原子，由镜像标志说明是哪些原子。没有 `image` 列，或者按标志算出的键比取最近的周期镜像时更长，一项中的每个原子就取离该项第一个原子最近的镜像，和 [`replicate`](transform.md#replicate) 一样。`minimal` 的原胞容纳不下连接不同原胞中原子的项，遇到这样的项，函数会抛出异常。不用 `minimal` 时，这些项会保留。
- **全局值。** `info` 会保留，但 `energy`、`virial` 和 `entropy_term` 除外，因为它们描述的是整个原体系。

## 错误 { #errors }

遇到下面的情况，`orthogonal_cell` 会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- 盒子不是在每个方向都是周期的；
- 在 `max_search` 以内，至少有一个轴找不到沿着它的晶格矢量组合；
- `max_search` 不是正整数，或者 `tolerance` 不是正数；
- 使用了 `minimal`，而某个键或拓扑中的其他项连接了不同原胞中的原子。

## 另见 { #see-also }

- [周期复制与镜像](transform.md)沿盒子自己的矢量重复盒子。
- atomsk 也有同样的 [orthogonal cell](https://atomsk.univ-lille.fr/doc/en/option_orthocell.html)。

<!-- translated from e1826ddcce24 -->
