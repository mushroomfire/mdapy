# 晶体

`build_crystal` 在周期盒子中生成完美晶体，可以是单质，也可以在若干子晶格上有序排列，晶向任意。

```python
from mdapy.build import build_crystal

copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))

# x 沿 [110]，y 沿 [-112]，z 沿 [1-11]
oriented = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, 1, 0), (-1, 1, 2), (1, -1, 1)]
)

salt = build_crystal("rocksalt", 5.64, elements=("Na", "Cl"), repeat=(4, 4, 4))

# 正交盒子中的 hcp：x 沿 [10-10]，y 沿 [-12-10]，z 沿 [0001]
magnesium = build_crystal(
    "hcp",
    3.21,
    c=5.21,
    elements="Mg",
    orientation=[(1, 0, -1, 0), (-1, 2, -1, 0), (0, 0, 0, 1)],
    repeat=(6, 10, 6),
)
```

其中八种结构，用[渲染器](../../analysis/visualization/rendering.md)画出：

```python
import numpy as np
from mdapy.visualization import element_radii, render, write_png

crystals = [
    build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)),
    build_crystal("bcc", 2.87, elements="Fe", repeat=(4, 4, 4)),
    build_crystal("hcp", 3.21, elements="Mg", repeat=(4, 4, 3)),
    build_crystal("diamond", 5.43, elements="Si", repeat=(2, 2, 2)),
    build_crystal("rocksalt", 5.64, elements=("Na", "Cl"), repeat=(2, 2, 2)),
    build_crystal("perovskite", 3.9, elements=("Sr", "Ti", "O"), repeat=(3, 3, 3)),
    build_crystal("wurtzite", 3.25, c=5.21, elements=("Zn", "O"), repeat=(4, 4, 3)),
    build_crystal("graphite", 2.46, c=6.7, elements="C", repeat=(6, 6, 2)),
]
pictures = [
    render(
        c,
        radius=0.75 * element_radii(c["element"]),
        view=(1, 0.45, 0.25),  # 沿体对角线方向，前面的原子会挡住后面的
        zoom=0.82,  # 给图例留空间
        width=400,
        height=400,
        legend=True,
    )
    for c in crystals
]
write_png(
    "images/crystals.png", np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])])
)
```

![八种晶体结构](images/crystals.png)

*上：fcc 铜、bcc 铁、hcp 镁和金刚石硅。下：岩盐 NaCl、钙钛矿 SrTiO<sub>3</sub>、纤锌矿 ZnO 和石墨。球的半径为显示半径的四分之三，以便看到内部的原子。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `structure` | str | | | 下列结构之一 |
| `a` | float64 | | Å | 晶格常数 |
| `c` | float64 | `None` | Å | 六方结构的晶格常数 $c$；默认为理想值 $\sqrt{8/3}\,a$，石墨和石墨烯必须给出 |
| `elements` | str 或 str 序列 | `"X"` | | 所有原子的元素，或按表中顺序给每个子晶格一个元素 |
| `orientation` | 三个方向 | `None` | | 沿三个盒子矢量的晶向；默认取表中的晶胞 |
| `repeat` | int32 或 (3,) int32 | (1, 1, 1) | | 沿每个盒子矢量的周期数，或三个方向共用一个数 |

| 结构 | 晶胞 | 原子数 | 子晶格 |
|---|---|---|---|
| `"sc"` | 立方 | 1 | |
| `"bcc"` | 立方 | 2 | 顶角、体心：给两种元素时为 CsCl |
| `"fcc"` | 立方 | 4 | 平面 $z = 0$ 和 $z = a/2$：给两种元素时为 L1<sub>0</sub> |
| `"diamond"` | 立方 | 8 | 两套 fcc 晶格：给两种元素时为闪锌矿 |
| `"cscl"` | 立方 | 2 | (Cs, Cl) |
| `"rocksalt"` | 立方 | 8 | (Na, Cl) |
| `"zincblende"` | 立方 | 8 | (Zn, S) |
| `"fluorite"` | 立方 | 12 | (Ca, F) |
| `"l1_2"` | 立方 | 4 | Ni<sub>3</sub>Al 的 (Ni, Al) |
| `"perovskite"` | 立方 | 5 | ABO<sub>3</sub> 的 (A, B, O)，B 在顶角 |
| `"hcp"` | 六方 | 2 | 两层 |
| `"wurtzite"` | 六方 | 4 | (Zn, O) |
| `"lonsdaleite"` | 六方 | 4 | |
| `"graphite"` | 六方 | 4 | 每层的两个位置：给两种元素时类似六方 BN |
| `"graphene"` | 六方 | 2 | 两个位置：给两种元素时为六方 BN |

立方晶胞的晶格矢量为 $a\,\mathbf x$、$a\,\mathbf y$ 和 $a\,\mathbf z$；六方晶胞为 $\mathbf a_1 = a\,\mathbf x$、$\mathbf a_2 = a(-\tfrac12\,\mathbf x + \tfrac{\sqrt3}{2}\,\mathbf y)$ 和 $\mathbf c = c\,\mathbf z$，是非正交盒子。只给一种元素时它填满所有子晶格。

`orientation` 中的方向在立方晶胞中是三个整数 $[hkl]$，在六方晶胞中是 $[uvw]$，或满足 $h + k + i = 0$ 的四个整数 $[hkil]$，其中 $[hkil]$ 为 $[uvw] = [2h + k,\; h + 2k,\; l]$。每个方向都约化为互质整数。

- 在立方晶体中三个方向必须两两正交，盒子是正交的，第一个方向沿 x，第二个沿 y，第三个沿 z。一组左手系的方向给出晶体的镜像，它是同一个晶体。
- 在六方晶体中三个方向只需线性无关：第一个沿 x，第二个在 xy 平面内，只有方向两两正交时盒子才正交。

沿每个方向，盒子取把每个原子映射到同种元素原子上的最短晶格平移，例如单质 fcc 中的 $\tfrac12[110]$ 和单质 bcc 中的 $\tfrac12[111]$，但在 CsCl 中为 $[111]$。原子按 z、然后 y、然后 x 排序：逐面排列，面内逐行排列，即使舍入使同一面或同一行原子的坐标末几位有差异，也仍视为同一面或同一行。

## 结果 { #results }

带 `element` 列的 [`System`](../system.md)，盒子在每个方向都是周期的。

## 错误 { #errors }

当结构未知、晶格常数不为正、给立方结构设了 `c`、石墨或石墨烯没有给出 `c`、元素个数与结构不符或元素未知、方向不是三个整数方向、为零、在立方晶体中不正交或在六方晶体中线性相关、或 $h + k + i \ne 0$，以及 `repeat` 不是三个正整数时，`build_crystal` 抛出 `InvalidParameter`。

## 另见 { #see-also }

- atomsk 的 [`--create`](https://atomsk.univ-lille.fr/doc/en/mode_create.html) 生成同样的晶体。对两种元素的 bcc，它把 $h$、$k$、$l$ 为奇数的 $\tfrac12[hkl]$ 当作周期，这并不保持元素；`build_crystal` 在此给出与 `"cscl"` 相同的 CsCl。
- LAMMPS 带 `orient` 的 [`lattice`](https://docs.lammps.org/lattice.html)。
- [表面与滑移系](slip-systems.md)：常见表面和滑移面的取向。

<!-- translated from d7320cef7a94 -->
