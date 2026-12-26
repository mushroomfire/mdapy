# 2. 向原子提问

本课讲第三个想法：**每种分析的用法都一样。** 会用一种，就会用所有的分析。作为例子，你将取一个铜纳米颗粒，找出它有多少原子在表面上，以及哪些原子仍保持晶体的结构。

## 一个纳米颗粒 { #a-nanoparticle }

从晶体中切出一个球，就得到颗粒。先添加一列，保存每个原子到中心的距离。然后用 `filter` 保留 18 Å 以内的原子：

```python
import numpy as np
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
center = crystal["positions"].mean(axis=0)
crystal = crystal.with_columns(
    distance=np.linalg.norm(crystal["positions"] - center, axis=1)
)
particle = crystal.filter("distance < 18")
print(particle)
```

```text
System: 2112 atoms (Cu2112)
  box:      43.38 × 43.38 × 43.38 Å, orthogonal, periodic x y z
  columns:  positions (3), element, distance
```

盒子仍然是周期性的，但它比颗粒宽 7 Å。这超过下面使用的所有截断半径，因此颗粒不会接触到自己的周期镜像。

## 三个步骤 { #the-three-steps }

`CoordinationNumber` 统计每个原子的近邻数，这里是 3 Å 以内的近邻：

```python
from mdapy.analysis import CoordinationNumber

analysis = CoordinationNumber(cutoff=3.0)  # 1. 参数
result = analysis.compute(particle)  # 2. 计算
particle = particle.with_columns(result)  # 3. 结果作为一列
print(particle)
```

```text
System: 2112 atoms (Cu2112)
  box:      43.38 × 43.38 × 43.38 Å, orthogonal, periodic x y z
  columns:  positions (3), element, distance, coordination, coordination_Cu
```

MDAPY 的每种分析都有这三步。如果某个参数不对，在第 1 步就会报错，这时还没有开始计算。结果现在与其他列一样是一列，所以上一课的一切都可以用在它上面。在 fcc 中，晶体内部的原子有 12 个近邻，所以近邻较少的原子就是表面上的原子：

```python
surface = particle.filter("coordination < 12")
print(f"{len(surface)} of {len(particle)} atoms are on the surface")
print(particle.table.group_by("coordination").len().sort("coordination"))
```

```text
724 of 2112 atoms are on the surface
shape: (7, 2)
┌──────────────┬──────┐
│ coordination ┆ len  │
│ ---          ┆ ---  │
│ i64          ┆ u32  │
╞══════════════╪══════╡
│ 6            ┆ 168  │
│ 7            ┆ 108  │
│ 8            ┆ 84   │
│ 9            ┆ 172  │
│ 10           ┆ 72   │
│ 11           ┆ 120  │
│ 12           ┆ 1388 │
└──────────────┴──────┘
```

`render` 可以按一列给原子着色，只要给出这一列的名称：

```python
from mdapy.visualization import render

render(
    particle,
    "images/coordination.png",
    atoms=particle["positions.x"] < center[0],
    color="coordination",
    colormap="labels",
    box=False,
    width=800,
    height=600,
    legend=True,
)
```

![切成两半的纳米颗粒，按配位数着色](images/coordination.png)

*切成两半的颗粒，按近邻数着色。内部的每个原子都有 12 个近邻。表面的原子较少，棱和角上的最少。*

## 另一个问题，同样的步骤 { #another-question-the-same-steps }

哪些原子仍保持晶体的结构？共近邻分析由每个原子的近邻之间的键来判断：

```python
from mdapy.identify import CommonNeighborAnalysis

structures = CommonNeighborAnalysis().compute(particle)
print(structures.counts())
particle = particle.with_columns(structures)
```

```text
{'other': 724, 'fcc': 1388, 'hcp': 0, 'bcc': 0, 'ico': 0}
```

结构分析的结果也可以直接交给 `render`，因为它知道每种结构的颜色：

```python
render(
    particle,
    "images/structures.png",
    atoms=particle["positions.x"] < center[0],
    color=structures,
    box=False,
    width=800,
    height=600,
    legend=True,
)
```

![同一个纳米颗粒，按结构着色](images/structures.png)

*同一半颗粒，按结构着色。fcc 原子为蓝色。表面的原子为白色，因为共近邻分析只能识别近邻齐全的原子。*

## 动手试试 { #try-it }

1. 把 `CommonNeighborAnalysis()` 换成 `PolyhedralTemplateMatching()`，它也在 `mdapy.identify` 中。它找到的 fcc 原子一样多吗？
2. 把 `CentroSymmetryParameter(12)` 的列加到颗粒上，并按 `"csp"` 给图片着色。

??? note "参考答案"

    ```python
    from mdapy.identify import CentroSymmetryParameter, PolyhedralTemplateMatching

    print(PolyhedralTemplateMatching().compute(particle).counts())
    centro = particle.with_columns(CentroSymmetryParameter(12).compute(particle))
    render(centro, "images/csp.png", color="csp")
    ```

    两种方法都找到 1388 个 fcc 原子。

下一课：[从数据到图表](figures.md)。[分析总览](../../analysis/index.md)列出所有的分析。

<!-- translated from 7a068affbf50 -->
