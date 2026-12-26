# 空间群

`SpaceGroup` 用 [spglib](https://spglib.readthedocs.io) 求出晶体的空间群。结果中有空间群的编号和符号、对称操作，以及哪些原子在对称性下等价。MDAPY 用同样的操作来减少计算量：计算[声子](../properties/phonons.md)和[弹性常数](../properties/elastic-constants.md)时，如果某个位移或应变能由对称性从别的位移或应变得到，就不再计算。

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

晶体的点群由对称操作的旋转部分组成，不含平移：绕轴的旋转、镜面、反演以及它们的乘积。经过这样的操作，晶体在每个方向上看起来都与原来一样。

从矩阵可以找出轴和镜面。$n$ 重旋转转过的角度是 $360°/n$，它的迹是 $1 + 2\cos(360°/n)$。镜面的行列式是 $-1$，迹是 1。旋转轴是本征值为 1 的本征矢量，镜面的法向是本征值为 $-1$ 的本征矢量：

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

下面的例子画出通过晶体中央一个 Au 原子的各根轴：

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

*Cu<sub>3</sub>Au 的旋转轴，晶体有 2 × 2 × 2 个立方晶胞。三根四重轴沿立方体的棱，四根三重轴沿体对角线，六根二重轴沿面对角线。*

点群通常用极射赤面投影图来表示。以晶体为中心的球面与每根轴和每个镜面相交，球的上半部分从南极投影到赤道面上。镜面变成直线或圆弧。轴变成一个点，用表示重数的符号画出。下面的例子画出 Cu<sub>3</sub>Au 和 hcp 镁的极射赤面投影图，后者的操作包括螺旋轴 6<sub>3</sub>：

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

*两个点群的极射赤面投影图。左：m-3m，有 48 个操作，是 Cu<sub>3</sub>Au 以及 fcc 和 bcc 金属的点群。它有九个镜面：三个垂直于立方体的棱，其中一个就是赤道面；六个垂直于面对角线。右：6/mmm，有 24 个操作，是 hcp 的点群。它有一根沿 c 的六重轴，赤道面是镜面，六重轴周围还有六个镜面和六根二重轴。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `tolerance` | float64 | 1e-5 | Å | 经对称操作后，两个原子相距小于它就算互为对称像 |

`compute(system)` 接收晶体的晶胞，它必须在每个方向上都是周期的，最多 2000 个原子。应该给一个小晶胞：spglib 逐对比较原子，单胞只需要几毫秒，100,000 个原子则需要几分钟。

不同元素的原子算作不同的原子。没有 `element` 列时，不同类型的原子算作不同。两者都没有时，所有原子都相同。磁矩和质量不在考虑之内。

默认的容差适合弛豫后的晶体，它们的对称性偏差远小于这个值。如果原子移动得更多，例如晶体处于一定温度时，就需要更大的容差才能找到晶格的对称性。

## 结果 { #results }

`compute` 返回 `SpaceGroupResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `number` | int32 | 空间群在 International Tables 中的编号，1 到 230 |
| `symbol` | str | 其 Hermann–Mauguin 符号，如 `"Fm-3m"` |
| `rotations` | (K, 3, 3) float64 | K 个对称操作的旋转部分，作用于笛卡尔列矢量 |
| `translations` | (K, 3) float64 | 它们的平移部分（Å）：操作 k 把点 **r** 移到 `rotations[k] @ r + translations[k]` |
| `equivalent` | (N,) int64 | 对于每个原子，在对称性下与它等价的第一个原子 |

超胞的操作比原胞多，因为超胞内部的晶格平移也算在内。例如 fcc 的立方晶胞有 192 个操作，是原胞 48 个操作的四倍。

## 错误 { #errors }

如果容差不是正数，构造函数会抛出 `InvalidParameter`。遇到下面的情况，`compute` 会抛出该异常：

- 盒子不是在每个方向上都是周期的；
- 体系没有原子，或者超过 2000 个原子；
- spglib 找不到对称性，例如因为原子重叠。

## 定义 { #definition }

空间群包含所有把晶体映射到自身的旋转、反射和平移，每个原子都映射到同种原子上。spglib（[Togo 等 2024](../reference/references.md#togo2024)）在容差范围内，根据晶格和原子位置求出它。

<!-- translated from f0628795164d -->
