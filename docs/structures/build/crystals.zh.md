# 晶体

`build_crystal` 在周期盒子里搭建完美晶体。晶体可以只有一种元素，也可以在不同的亚晶格上放不同的元素，还可以选择让哪些晶向沿着盒子的方向。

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

下面用[渲染器](../../analysis/visualization/rendering.md)画出其中八种结构：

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

*上排：fcc 铜、bcc 铁、hcp 镁和金刚石结构的硅。下排：岩盐结构的 NaCl、钙钛矿 SrTiO<sub>3</sub>、纤锌矿结构的 ZnO 和石墨。球的半径取显示半径的四分之三，这样也能看到里面的原子。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `structure` | str | | | 下面列出的一种结构 |
| `a` | float64 | | Å | 晶格常数 |
| `c` | float64 | `None` | Å | 六方结构的晶格常数 $c$，默认取理想值 $\sqrt{8/3}\,a$。石墨和石墨烯没有默认值，必须给出 |
| `elements` | str 或 str 序列 | `"X"` | | 所有原子共用的元素，或者按下表中的顺序，每个亚晶格一种元素 |
| `orientation` | 三个方向 | `None` | | 沿三个盒子矢量的晶向。默认用下表中的晶胞作为盒子 |
| `repeat` | int32 或 (3,) int32 | (1, 1, 1) | | 沿每个盒子矢量的周期数；只给一个数时，三个方向都用它 |

可以使用下面这些结构。如果只给一种元素，它会占据所有亚晶格：

| 结构 | 晶胞 | 原子数 | 亚晶格 |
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
| `"graphite"` | 六方 | 4 | 每层的两个位置：给两种元素时类似六方 BN，层间正对的原子是不同元素 |
| `"graphene"` | 六方 | 2 | 两个位置：给两种元素时为六方 BN |

立方晶胞的晶格矢量是 $a\,\mathbf x$、$a\,\mathbf y$ 和 $a\,\mathbf z$。六方晶胞的晶格矢量是 $\mathbf a_1 = a\,\mathbf x$、$\mathbf a_2 = a(-\tfrac12\,\mathbf x + \tfrac{\sqrt3}{2}\,\mathbf y)$ 和 $\mathbf c = c\,\mathbf z$，所以它的盒子不是正交的。

### 取向 { #orientation }

`orientation` 中的方向，在立方晶体里是三个整数 $[hkl]$；在六方晶体里是三个整数 $[uvw]$，或者满足 $h + k + i = 0$ 的四个整数 $[hkil]$，其中 $[hkil]$ 表示 $[uvw] = [2h + k,\; h + 2k,\; l]$。MDAPY 会约去每个方向的公因数，所以 $[220]$ 和 $[110]$ 是一样的。

- **立方晶体。** 三个方向必须互相垂直。盒子也是正交的，第一个方向沿 x，第二个沿 y，第三个沿 z。如果三个方向构成左手系，得到的是晶体的镜像，而它和原来是同一个晶体。
- **六方晶体。** 三个方向只要线性无关就可以。第一个沿 x，第二个在 xy 平面内。只有三个方向互相垂直时，盒子才是正交的。

沿每个方向，盒子的长度都是最短的平移周期，也就是能让每个原子都移到同种元素原子上的最短平移。例如，在单一元素的 fcc 和 bcc 晶体里，它分别是 $\tfrac12[110]$ 和 $\tfrac12[111]$。在 CsCl 里则是整个 $[111]$，因为只移动一半会把 Cs 移到 Cl 上。

## 结果 { #results }

`build_crystal` 返回一个带 `element` 列的 [`System`](../system.md)，盒子在每个方向都是周期的。原子先按 z、再按 y、最后按 x 排序，也就是一个面接一个面、一行接一行。舍入误差不会打乱这个顺序：即使坐标的最后几位不同，同一个面或同一行的原子也能识别出来。

## 错误 { #errors }

遇到下面的情况，`build_crystal` 会抛出 `InvalidParameter`：

- 结构或元素不认识，或者元素的个数不适合这种结构；
- 晶格常数不是正数，给立方结构设置了 `c`，或者石墨、石墨烯没有给出 `c`；
- `orientation` 不是三个由整数组成的方向，或者其中有零矢量；
- 立方晶体的三个方向不互相垂直，或者六方晶体的三个方向线性相关；
- 用四个整数表示的六方晶向，$h + k + i \ne 0$；
- `repeat` 不是一个或三个正整数。

## 另见 { #see-also }

- atomsk 的 [`--create`](https://atomsk.univ-lille.fr/doc/en/mode_create.html) 可以搭建同样的晶体。只有一种情况两者不同：有两种元素的 bcc，方向 $[hkl]$ 的 $h$、$k$、$l$ 都是奇数。这时 atomsk 把 $\tfrac12[hkl]$ 当作周期，会把一种元素移到另一种元素上；`build_crystal` 则保持 CsCl 的有序排列，和 `"cscl"` 一样。
- LAMMPS 的 [`lattice`](https://docs.lammps.org/lattice.html) 加上 `orient`，可以在 LAMMPS 脚本里做同样的事。
- [表面与滑移系](slip-systems.md)列出了常见表面和滑移面的取向。

<!-- translated from 905fe429bed5 -->
