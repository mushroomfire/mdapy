# CHILL+

CHILL+ 把六方冰、立方冰、笼形水合物和它们的界面与液态水区分开。它比较相邻分子的键的取向。在 MDAPY 中它是 `ChillPlus` 类。体系中每个分子只能有一个原子，对于水就是氧原子：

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

如果体系中还有氢原子，用 `water.filter(element="O")` 只保留氧原子。下面的图按结构给每个分子着色：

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

*下面是六方冰（浅蓝色），上面是打乱的一半（白色，other）。两个界面处的分子是界面冰（紫色），其中下面的界面跨过周期边界。少数无序的分子碰巧具有水合物的键（绿色）。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | 3.5 | Å | 两个分子相距多远以内算作近邻；3.5 Å 适合水的氧原子 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它的截断半径不能小于分析的截断半径。

## 结果 { #results }

`compute` 返回 [`StructureResult`](index.md#results)，类型见[下面的表](#definition)。它的列是 `chill_plus_structure`。

## 错误 { #errors }

如果截断半径不是正数，构造函数会抛出 `InvalidParameter`。如果近邻列表不属于这个体系，或者截断半径不够，`compute` 会抛出该异常。

## 定义 { #definition }

分子 $i$ 的键取向序参数是 $q_{3m}(i) = \sum_j Y_{3m}(\hat{\mathbf r}_{ij})$。求和对它的近邻 $j$ 进行，$\hat{\mathbf r}_{ij}$ 是从 $i$ 指向 $j$ 的单位矢量，$Y_{3m}$ 是 3 阶球谐函数，$m$ 从 $-3$ 到 3。每根键的关联是

$$
c(i, j) = \frac{\operatorname{Re} \sum_m q_{3m}(i)\, q_{3m}(j)^*}{|q_3(i)|\, |q_3(j)|},
$$

其中 $\operatorname{Re}$ 是实部，$^*$ 是复共轭，$|q_3(i)| = \big(\sum_m |q_{3m}(i)|^2\big)^{1/2}$。

当 $c < -0.8$ 时，键是交错式（staggered）；当 $-0.35 < c < 0.25$ 时，键是重叠式（eclipsed）。如果一个分子正好有四个近邻，它的结构由交错键和重叠键的数目决定。近邻数不是四个的分子是 `other`。

| 编号 | 名称 | 默认颜色 | 键 |
|---|---|---|---|
| 1 | `hexagonal_ice` | 浅蓝 | 3 根交错、1 根重叠 |
| 2 | `cubic_ice` | 深蓝 | 4 根交错 |
| 3 | `interfacial_ice` | 紫色 | 3 根交错且没有重叠，或 2 根交错 |
| 4 | `hydrate` | 绿色 | 4 根重叠 |
| 5 | `interfacial_hydrate` | 浅绿 | 3 根重叠 |
| 0 | `other` | 白色 | 任何其他分子 |

!!! quote "请引用"
    [Nguyen and Molinero (2015)](../reference/references.md#nguyen2015)。

<!-- translated from ebc41c694b10 -->
