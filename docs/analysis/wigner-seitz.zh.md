# Wigner–Seitz 分析

`WignerSeitz` 找出空位和间隙原子：每个原子归属于参考晶格中离它最近格点的 Wigner–Seitz 胞，格点的占据数显示缺陷。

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

较大晶体中的十二个 Frenkel 对，单独画出空位和双重占据的格点：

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

*蓝色：12 个空格点。红色：12 个各容纳两个原子的格点上的 24 个原子，每个移动过的原子与它所到达格点的原子在一起。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `reference` | `System` | | | 参考格点，通常是完美晶体 |
| `affine` | bool | `False` | | 先按分数坐标把原子映射到参考盒子中，从而去掉盒子的均匀变形 |

`compute(system, *, progress=None, cancel=None)` 接收待分析的构型，其盒子的周期性与参考盒子相同；原子不必是参考中的原子，数目也不必相同。

## 结果 { #results }

返回 `WignerSeitzResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `site` | (N,) `index_dtype` | 每个原子的参考格点；对应的列为 `site` |
| `occupancy` | (sites,) int64 | 每个参考格点上的原子数；列 `occupancy` 保存每个原子所在格点的占据数 |
| `vacancies` | (V,) int64 | 没有原子的格点 |
| `interstitials` | (I,) int64 | 原子多于一个的格点 |
| `vacancy_count` | int64 | 没有原子的格点数 |
| `interstitial_count` | int64 | 每个格点上超出一个的原子数之和 |

原子数减去格点数等于 `interstitial_count` 减去 `vacancy_count`。

## 错误 { #errors }

参考体系没有原子时，构造函数抛出 `InvalidParameter`；体系的周期方向与参考体系不同时，`compute` 抛出该异常。

## 定义 { #definition }

每个原子归属于离它最近的参考格点（包括周期镜像）；距离相等时归属索引较小的格点。给 `affine` 时，先把原子在自身盒子中的分数坐标当作参考盒子中的分数坐标。不给时，拉伸 10 % 的盒子会使靠近其远端的原子归到错误的格点。

## 另见 { #see-also }

- OVITO [Wigner–Seitz defect analysis](https://docs.ovito.org/reference/pipelines/modifiers/wigner_seitz_analysis.html)。

!!! quote "请引用"
    [Nordlund et al. (1998)](../reference/references.md#nordlund1998)。

<!-- translated from 5d4ff0767e9b -->
