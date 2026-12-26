# 空间群

`SpaceGroup` 用 [spglib](https://spglib.readthedocs.io) 找出晶体的空间群：其编号和符号、对称操作，以及被这些操作联系为等价的原子。同样的操作使[声子](../properties/phonons.md)和[弹性常数](../properties/elastic-constants.md)计算可以跳过那些由对称性与其他项相联系的位移和应变。

```python
from mdapy.analysis import SpaceGroup
from mdapy.build import build_crystal

cell = build_crystal("l1_2", 3.75, elements=("Cu", "Au"))
result = SpaceGroup().compute(cell)
result.number, result.symbol  # 221, 'Pm-3m'
len(result.rotations)  # 48 个操作
result.equivalent  # Au 顶角单独一类，三个 Cu 面心归为一类
```

## 点群 { #the-point-group }

这些操作去掉平移后的旋转部分构成晶体的点群：使晶体在各个方向上看起来都与原来相同的绕轴旋转、镜面、反演及其组合。$n$ 重旋转转过 $360°/n$，其迹为 $1 + 2\cos(360°/n)$；镜面的行列式为 $-1$，迹为 1。每根旋转轴和每个镜面法向是本征值 1 或 $-1$ 的本征矢量：

```python
import numpy as np


def symmetry_elements(result):
    """The axes of the rotations with their largest order, and the mirrors."""
    axes, mirrors = {}, set()
    for rotation in result.rotations:
        values, vectors = np.linalg.eig(rotation)
        proper = np.linalg.det(rotation) > 0
        if proper and not np.allclose(rotation, np.eye(3)):
            vector = vectors[:, np.argmin(np.abs(values - 1))]
            cosine = np.clip((np.trace(rotation) - 1) / 2, -1, 1)
            order = round(2 * np.pi / np.arccos(cosine))
        elif not proper and np.isclose(np.trace(rotation), 1):
            vector, order = vectors[:, np.argmin(np.abs(values + 1))], 0
        else:
            continue  # 恒等、反演和旋转反演
        vector = np.real(vector) / np.linalg.norm(vector)
        vector *= np.sign(vector[np.flatnonzero(np.abs(vector) > 1e-6)[0]])
        key = tuple(np.round(vector, 6))
        if order:
            axes[key] = max(axes.get(key, 0), order)
        else:
            mirrors.add(key)
    return axes, mirrors


axes, mirrors = symmetry_elements(result)
sorted(axes.values())  # 6 根二重轴、4 根三重轴和 3 根四重轴
len(mirrors)  # 9 个镜面：点群 m-3m
```

过晶体中央一个 Au 原子画出各旋转轴：

```python
from mdapy.transform import replicate
from mdapy.visualization import element_colors, render

ORDERS = {6: "#9467bd", 4: "#d62728", 3: "#1f77b4", 2: "#2ca02c"}
crystal = replicate(cell, (2, 2, 2))
middle = crystal.box.matrix.sum(axis=0) / 2  # 一个 Au 原子
reach = 0.6 * np.linalg.norm(crystal.box.matrix.sum(axis=0))
legend = dict(zip(["Au", "Cu"], element_colors(["Au", "Cu"])))
render(
    crystal,
    "images/space-group-axes.png",
    radius=0.6,
    lines=[np.array([middle - reach * np.array(a), middle + reach * np.array(a)]) for a in axes],
    line_color=[ORDERS[order] for order in axes.values()],
    line_radius=0.05,
    view=[1, 0.6, 0.45],
    legend=legend | {f"{n}-fold axes": ORDERS[n] for n in (4, 3, 2)},
    width=760,
    height=600,
)  # fmt: skip
```

![Cu3Au 的旋转轴](images/space-group-axes.png)

*Cu<sub>3</sub>Au 的 2 × 2 × 2 个立方晶胞：沿立方体棱的三根四重轴、沿体对角线的四根三重轴，以及沿面对角线的六根二重轴。*

点群的常用图示是其极射赤面投影图：每根轴和每个镜面与以晶体为心的球面相交，球的上半部分从南极投影到赤道面上。镜面变为直线或圆弧，轴变为用其重数符号表示的点。下面是 Cu<sub>3</sub>Au 的图，以及操作中包含螺旋轴 6<sub>3</sub> 的 hcp 镁的图：

```python
from mdapy.visualization import plot

SYMBOLS = {6: "h", 4: "s", 3: "^", 2: "o"}


def stereogram(ax, axes, mirrors):
    turn = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(turn), np.sin(turn), color="black", lw=0.8)
    for normal in map(np.array, mirrors):
        u = np.cross(normal, [0, 0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0, 0])
        u /= np.linalg.norm(u)
        circle = np.outer(np.cos(turn), u) + np.outer(np.sin(turn), np.cross(normal, u))
        circle[circle[:, 2] < -1e-9] = np.nan  # 只取上半部分
        ax.plot(*(circle[:, :2].T / (1 + circle[:, 2])), color="0.4", lw=0.8)
    for axis, order in axes.items():
        for end in (np.array(axis), -np.array(axis)):
            if end[2] > -1e-9:
                ax.plot(
                    *(end[:2] / (1 + end[2])),
                    SYMBOLS[order],
                    color=ORDERS[order],
                    ms=7 if order > 2 else 4.5,
                    zorder=3,
                )
    ax.set_aspect("equal")
    ax.set_axis_off()


magnesium = build_crystal("hcp", 3.21, c=5.21, elements="Mg")
with plot.style():
    fig, panels = plot.figure("double", 82, ncols=2)
    for ax, crystal, title in zip(
        panels, (cell, magnesium), ("Cu$_3$Au, Pm-3m: m-3m", "Mg, P6$_3$/mmc: 6/mmm")
    ):
        stereogram(ax, *symmetry_elements(SpaceGroup().compute(crystal)))
        ax.set_title(title)
    for n in (6, 4, 3, 2):
        ax.plot([], [], SYMBOLS[n], color=ORDERS[n], label=f"{n}-fold axis")
    ax.plot([], [], color="0.4", label="mirror")
    fig.legend(loc="outside right center")
    plot.save(fig, "images/space-group", formats=("png",))
```

![点群 m-3m 和 6/mmm 的极射赤面投影图](images/space-group.png)

*左：m-3m，即 Cu<sub>3</sub>Au 和每种立方金属的点群，48 个操作：九个镜面，其中三个垂直于立方体的棱（其中一个是赤道面），六个垂直于其面对角线。右：6/mmm，即 hcp 的点群，24 个操作：沿 c 的一根六重轴，赤道面为镜面，绕轴分布着六个镜面和六根二重轴。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `tolerance` | float64 | 1e-5 | Å | 距离小于它的原子视为互为对称像（即重合） |

`compute(system)` 接收沿每个方向都周期、至多 2000 个原子的晶体晶胞：spglib 逐对搜索其平移，10 万个原子需要数分钟，而单胞只需毫秒。不同元素的原子不同；没有 `element` 列时，不同类型的原子不同；两者都没有时，所有原子等同。磁矩和质量不计入。弛豫过的晶体，其对称性的偏差远小于默认容差；原子移动得更多的结构（如处于某温度的晶体）需要更大的容差才能显示其晶格的对称性。

## 结果 { #results }

返回 `SpaceGroupResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `number` | int32 | 空间群在 International Tables 中的编号，1 到 230 |
| `symbol` | str | 其 Hermann–Mauguin 符号，如 `"Fm-3m"` |
| `rotations` | (K, 3, 3) float64 | K 个对称操作的旋转部分，作用于笛卡尔列矢量 |
| `translations` | (K, 3) float64 | 它们的平移部分（Å）：操作 k 把点 **r** 移到 `rotations[k] @ r + translations[k]` |
| `equivalent` | (N,) int64 | 对称性使每个原子与之等价的第一个原子 |

超胞的操作包含其晶格平移中不属于超胞平移的那些：fcc 的立方晶胞有 192 个操作，是其原胞 48 个的四倍。

## 错误 { #errors }

容差不为正时，构造函数抛出 `InvalidParameter`；盒子不是周期的、体系没有原子或超过 2000 个原子时，`compute` 抛出该异常。

## 定义 { #definition }

空间群是把晶体映射到自身（每个原子映射到同种原子）的旋转、反射和平移构成的群。spglib（[Togo et al. 2024](../reference/references.md#togo2024)）在容差范围内根据晶格和原子位置找出它。

<!-- translated from c12177005bbb -->
