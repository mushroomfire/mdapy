# 正交胞

`mdapy.transform.orthogonal_cell` 把晶体放进一个晶格矢量分别沿 x、y、z 的盒子，做法同 atomsk 的 orthogonal cell：沿每个轴取盒子晶格矢量沿该轴的最短组合。金属的六方晶胞（**a** 与 **b** 夹角 120°）变为矩形晶胞，供需要它的程序和方法使用。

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

六方晶胞和正交晶胞，各重复 3 × 3 次：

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

*沿 z 观察的镁：3 × 3 个含两个原子的六方晶胞，以及 3 × 3 个含四个原子的正交胞。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 盒子在每个方向都周期的晶体 |
| `minimal` | bool | `False` | | 从晶体的[原胞](../../properties/phonons.md)出发，得到最小的正交胞；否则从盒子出发（同 atomsk），因此含几个周期的盒子给出含同样多周期的晶胞 |
| `max_search` | int32 | 20 | | 搜索组合中每个晶格矢量的最大倍数 |
| `tolerance` | float64 | 1e-6 | Å | 组合偏离某轴的最大允许距离 |

晶体需要在 x、y、z 各方向都有晶格矢量才能有正交胞：沿其晶轴构建的晶体有，旋转了任意角度的晶体没有。

## 结果 { #results }

一个 `System`，盒子沿 x、y、z，原点同原盒子：其内各格点处的原子副本，每一列都复制；盒子本来就正交时直接返回该晶体本身。

- 每个副本的 id 和大于 0 的分子号加上原体系中的最大值，同 [`replicate`](transform.md)。
- 有 `image` 列时，每个原子按其未卷回的位置放置，其镜像标志按新盒子计算。
- 每个键、键角、二面角和反常二面角连接这些副本中位于其第一个原子旁边的原子：依据镜像标志，否则取最近的周期镜像；镜像标志使某个键长于最近镜像时也取最近的周期镜像。
- 描述整个原体系的 `energy` 和 `virial` 从 info 中去掉。

## 错误 { #errors }

盒子不是每个方向都周期、`max_search` 不是正整数、`tolerance` 不为正，以及在 `max_search` 内找不到沿某个轴的晶格矢量组合的晶体时抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。使用 `minimal` 时，若有键或其他拓扑项连接不同原胞的原子也抛出该异常，因为原胞容纳不下它们；不用 `minimal` 则保留它们。

## 另见 { #see-also }

- [周期复制与镜像](transform.md)。
- atomsk 的 [orthogonal cell](https://atomsk.univ-lille.fr/doc/en/option_orthocell.html)。

<!-- translated from 79de569ee9ce -->
