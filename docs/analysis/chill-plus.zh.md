# CHILL+

`ChillPlus` 根据相邻分子键序的关联，把六方冰、立方冰、笼形水合物及其界面与液态水区分开。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.identify import ChillPlus

# 六方冰的氧原子，每个分子一个，上半部分打乱成类似液态水
ice = build_crystal("lonsdaleite", 4.52, c=7.36, elements="O", repeat=(8, 8, 6))
upper = ice["positions"][:, 2] > 22.0
shake = np.random.default_rng(0).normal(0, 0.5, (len(ice), 3))
water = ice.with_columns(positions=ice["positions"] + shake * upper[:, None])

result = ChillPlus(cutoff=3.5).compute(water)
result.counts()  # {'other': 719, 'hexagonal_ice': 698, ...}
water = water.with_columns(result)  # 列 'chill_plus_structure'
```

对于不只含氧原子的水，`water.filter(element="O")` 为每个分子保留一个原子。每个分子按其结构着色：

```python
from mdapy.visualization import render

side = [0, -1, 0.15]  # 从侧面看，略微俯视
render(
    water,
    "images/chill-plus.png",
    color=result,
    view=side,
    width=800,
    height=600,
    legend=True,
)
```

![冰和无序水的 CHILL+ 结果](images/chill-plus.png)

*六方冰（浅蓝色）位于打乱的上半部分（白色，other）之下。两个界面处的分子（下面那个界面跨过周期边界）是界面冰（紫色）；少数无序分子碰巧具有水合物的键（绿色）。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | 3.5 | Å | 距离小于它的分子为近邻；对水的氧原子取 3.5 Å |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数；体系中每个分子一个原子，对水即其氧原子。给定的近邻列表必须达到截断半径。

## 结果 { #results }

返回 [`StructureResult`](index.md#results)，类型如下表。

## 错误 { #errors }

截断半径不为正时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常。

## 定义 { #definition }

每个分子 $i$ 对其近邻 $j$ 求和得到键序 $q_{3m}(i) = \sum_j Y_{3m}(\hat{\mathbf r}_{ij})$，其中 $\hat{\mathbf r}_{ij}$ 是从 $i$ 指向 $j$ 的单位矢量，$Y_{3m}$ 是 3 阶球谐函数，$m$ 从 $-3$ 到 3；每根键得到关联

$$
c(i, j) = \frac{\operatorname{Re} \sum_m q_{3m}(i)\, q_{3m}(j)^*}{|q_3(i)|\, |q_3(j)|},
$$

其中 $\operatorname{Re}$ 表示实部，$^*$ 表示复共轭，$|q_3(i)| = \big(\sum_m |q_{3m}(i)|^2\big)^{1/2}$。

当 $c < -0.8$ 时键为交错式（staggered），当 $-0.35 < c < 0.25$ 时为重叠式（eclipsed）。有四个近邻的分子，按下表自上而下依次判断：

| 索引 | 名称 | 默认颜色 | 键 |
|---|---|---|---|
| 1 | `hexagonal_ice` | 浅蓝 | 3 根交错、1 根重叠 |
| 2 | `cubic_ice` | 深蓝 | 4 根交错 |
| 3 | `interfacial_ice` | 紫色 | 3 根交错且没有重叠，或 2 根交错 |
| 4 | `hydrate` | 绿色 | 4 根重叠 |
| 5 | `interfacial_hydrate` | 浅绿 | 3 根重叠 |
| 0 | `other` | 白色 | 任何其他分子 |

!!! quote "请引用"
    [Nguyen and Molinero (2015)](../reference/references.md#nguyen2015)。

<!-- translated from f2f02e5af490 -->
