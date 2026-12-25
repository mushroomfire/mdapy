# 2. 向原子提问

这是第三个理念：**所有分析的用法都一样。** 学会一次，就能使用全部分析。本课对一个铜纳米颗粒提出问题：有多少原子在表面上，哪些原子仍处于晶体结构中？

## 纳米颗粒 { #a-nanoparticle }

从晶体中切出一个球。新增一列保存到中心的距离，再用 `filter` 保留 18 Å 以内的原子：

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

盒子仍然是周期性的，但它比颗粒宽 7 Å，超过下面用到的任何截断半径，因此颗粒不会碰到自己的周期镜像。

## 使用模式 { #the-pattern }

统计每个原子的近邻数：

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

MDAPY 中每种分析都是这三步。参数错误会在第 1 步就报错，此时还没有进行任何计算。新增的列和其他列一样，所以上一课的所有操作对它都适用：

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

可以按列名用某一列给图片着色：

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

*内部的每个原子有 12 个近邻。表面原子的近邻更少，棱和角处最少。*

## 另一个问题，同样的模式 { #another-question-the-same-pattern }

哪些原子处于晶体结构中？共近邻分析考察每个原子的近邻之间如何成键：

```python
from mdapy.identify import CommonNeighborAnalysis

structures = CommonNeighborAnalysis().compute(particle)
print(structures.counts())
particle = particle.with_columns(structures)
```

```text
{'other': 724, 'fcc': 1388, 'hcp': 0, 'bcc': 0, 'ico': 0}
```

结构分析的结果还带有自己的颜色，因此可以直接传给 `render`：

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

*蓝色为 fcc 原子，白色为其余原子：即表面，因为共近邻分析需要完整的近邻壳层。*

## 动手试试 { #try-it }

1. 把 `CommonNeighborAnalysis()` 换成同样来自 `mdapy.identify` 的 `PolyhedralTemplateMatching()`。它找到的 fcc 原子一样吗？
2. 把 `CentroSymmetryParameter(12)` 得到的列添加到颗粒上，并按 `"csp"` 着色。

??? note "参考答案"

    ```python
    from mdapy.identify import CentroSymmetryParameter, PolyhedralTemplateMatching

    print(PolyhedralTemplateMatching().compute(particle).counts())
    centro = particle.with_columns(CentroSymmetryParameter(12).compute(particle))
    render(centro, "images/csp.png", color="csp")
    ```

下一课：[从数据到图表](figures.md)。全部分析见[分析总览](../../analysis/index.md)。

<!-- translated from f77a2ceeb745 -->
