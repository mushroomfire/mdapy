# Wigner–Seitz 分析

辐照和塑性变形会产生空位和间隙原子：空位是失去原子的格点，间隙原子是没有自己格点的原子。Wigner–Seitz 分析把一个构型与参考晶格的格点比较，找出这两种缺陷。它把每个原子归属于最近的格点，也就是原子所在的 Wigner–Seitz 胞的格点，再统计每个格点上的原子数。没有原子的格点是空位，有两个或更多原子的格点上有间隙原子。

在 MDAPY 中它是 `WignerSeitz` 类。下面的例子把铜晶体中的一个原子移到八面体间隙位置，再找出由此产生的 Frenkel 对：

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import WignerSeitz
from mdapy.build import build_crystal

# 以 4 x 4 x 4 个立方晶胞构成的完美 fcc 铜作为参考
a = 3.615
reference = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))

# 产生一个 Frenkel 对后的晶体：原子 0 移到一个八面体间隙位置
moved = reference["positions"].copy()
moved[0] = [0.5 * a, 0.5 * a, 0.5 * a]
current = reference.with_columns(positions=moved)

analysis = WignerSeitz(reference)  # 参考格点只需准备一次
result = analysis.compute(current)
result.vacancy_count, result.interstitial_count  # 1, 1
result.vacancies  # 空格点，0
current = current.with_columns(result)  # 列 site 和 occupancy
```

下面的例子在较大的晶体中放入十二个 Frenkel 对，只画出空位和位于双重占据格点上的原子：

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

reference = build_crystal("fcc", a, elements="Cu", repeat=(8, 8, 8))
rng = np.random.default_rng(5)
moved = reference["positions"].copy()
chosen = rng.choice(len(reference), 12, replace=False)
moved[chosen] = (moved[chosen] + a * (rng.integers(0, 6, (12, 3)) + 0.5)) % (8 * a)
current = reference.with_columns(positions=moved)

result = WignerSeitz(reference).compute(current)
occupancy = current.with_columns(result)["occupancy"]
vacancies = reference["positions"][result.vacancies]
crowded = current["positions"][occupancy > 1]
defects = mp.System(np.vstack([vacancies, crowded]), reference.box)
colors = [[0.23, 0.44, 0.85]] * len(vacancies) + [[0.88, 0.29, 0.2]] * len(crowded)
render(
    defects,
    "images/wigner-seitz.png",
    color=np.array(colors),
    radius=1.2,
    width=800,
    height=600,
    legend={"vacancy": (0.23, 0.44, 0.85), "interstitial": (0.88, 0.29, 0.2)},
)
```

![空位和间隙原子](images/wigner-seitz.png)

*十二个 Frenkel 对的缺陷。12 个空的格点为蓝色。12 个格点上各有两个原子，这 24 个原子为红色：移动过的原子，以及它到达的格点上原有的原子。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `reference` | `System` | | | 参考格点，通常是完美晶体 |
| `affine` | bool | `False` | | 先按分数坐标把原子映射到参考盒子中，这样可以去掉盒子的均匀变形 |

`compute(system, *, progress=None, cancel=None)` 接受要分析的构型，`progress` 和 `cancel` 与[其他分析](index.md#parameters)相同。体系的盒子与参考构型的盒子必须在相同的方向上具有周期性。体系的原子可以不是参考构型中的原子，数目也可以不同。

## 结果 { #results }

`compute` 返回 `WignerSeitzResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `site` | (N,) `index_dtype` | 每个原子的参考格点；写入 `site` 列 |
| `occupancy` | (sites,) int64 | 每个参考格点上的原子数；`occupancy` 列中是每个原子所在格点的原子数 |
| `vacancies` | (V,) int64 | 没有原子的格点的索引 |
| `interstitials` | (I,) int64 | 原子多于一个的格点的索引 |
| `vacancy_count` | int64 | 没有原子的格点数 |
| `interstitial_count` | int64 | 多余的原子数，即每个格点上除第一个以外的原子数之和 |

原子数减去格点数，等于 `interstitial_count` 减去 `vacancy_count`。

## 错误 { #errors }

如果参考构型中没有原子，构造函数会抛出 `InvalidParameter`。如果体系的周期方向与参考构型不同，`compute` 会抛出该异常。

## 定义 { #definition }

每个原子属于离它最近的参考格点，周期镜像也考虑在内。如果有几个格点同样近，原子属于其中索引最小的一个。

使用 `affine` 时，先把原子在自身盒子中的分数坐标用作参考盒子中的分数坐标。不使用它时，如果盒子拉伸了 10 %，靠近盒子远端的原子会归属于错误的格点。

## 另见 { #see-also }

- OVITO 中相同的分析是 [Wigner–Seitz defect analysis](https://docs.ovito.org/reference/pipelines/modifiers/wigner_seitz_analysis.html)。

!!! quote "请引用"
    [Nordlund et al. (1998)](../reference/references.md#nordlund1998)。

<!-- translated from 445ec77f8d17 -->
