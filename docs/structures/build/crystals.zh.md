# 晶体

`build_crystal` 在周期盒子里搭建完美晶体。晶体可以只有一种元素，也可以在不同的亚晶格上放不同的元素，还可以选择让哪些晶向沿着盒子的方向。列表里没有的结构，可以用 [`build_from_space_group`](#space-group) 按空间群搭建。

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

另外还有八种有序结构和更复杂的结构：

```python
more = [
    build_crystal("l2_1", 5.95, elements=("Cu", "Mn", "Al"), repeat=(2, 2, 2)),
    build_crystal("a15", 4.56, elements=("Cr", "Si"), repeat=(3, 3, 3)),
    build_crystal("c15", 7.05, elements=("Mg", "Cu"), repeat=(2, 2, 2)),
    build_crystal("spinel", 8.08, elements=("Mg", "Al", "O")),
    build_crystal("d0_22", 3.85, elements=("Al", "Ti"), repeat=(3, 3, 2)),
    build_crystal("d0_19", 5.29, elements=("Ni", "Sn"), repeat=(3, 3, 3)),
    build_crystal("c14", 5.22, elements=("Mg", "Zn"), repeat=(3, 3, 2)),
    build_crystal("omega", 4.6, elements="Ti", repeat=(3, 3, 5)),
]
pictures = [
    render(
        c,
        radius=0.75 * element_radii(c["element"]),
        view=(1, 0.45, 0.25),
        zoom=0.82,
        width=400,
        height=400,
        legend=True,
    )
    for c in more
]
write_png(
    "images/crystals-more.png",
    np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])]),
)
```

![八种有序和复杂晶体结构](images/crystals-more.png)

*上排：Heusler 合金 Cu<sub>2</sub>MnAl、A15 型的 Cr<sub>3</sub>Si、Laves 相 MgCu<sub>2</sub> 和尖晶石 MgAl<sub>2</sub>O<sub>4</sub>。下排：Al<sub>3</sub>Ti、Ni<sub>3</sub>Sn、Laves 相 MgZn<sub>2</sub> 和钛的 omega 相。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `structure` | str | | | 下面列出的一种结构 |
| `a` | float64 | | Å | 晶格常数 |
| `c` | float64 | `None` | Å | 四方或六方结构的晶格常数 $c$，默认取下表中的理想值。bct、石墨和石墨烯没有默认值，必须给出 |
| `elements` | str 或 str 序列 | `"X"` | | 所有原子共用的元素，或者按下表中的顺序，每个亚晶格一种元素 |
| `orientation` | 三个方向 | `None` | | 沿三个盒子矢量的晶向。默认用下表中的晶胞作为盒子 |
| `repeat` | int32 或 (3,) int32 | (1, 1, 1) | | 沿每个盒子矢量的周期数；只给一个数时，三个方向都用它 |

可以使用下面这些结构。如果只给一种元素，它会占据所有亚晶格。括号里是一种典型化合物的元素，你给元素时按这个顺序：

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
| `"d0_3"` | 立方 | 16 | Fe<sub>3</sub>Al 的 (Fe, Al)；只给一种元素时为 bcc |
| `"l2_1"` | 立方 | 16 | Heusler 合金 Cu<sub>2</sub>MnAl 的 (Cu, Mn, Al) |
| `"a15"` | 立方 | 8 | Cr<sub>3</sub>Si 的 (Cr, Si)；只给一种元素时为 β-W |
| `"c15"` | 立方 | 24 | Laves 相 MgCu<sub>2</sub> 的 (Mg, Cu) |
| `"spinel"` | 立方 | 56 | MgAl<sub>2</sub>O<sub>4</sub> 的 (Mg, Al, O) |
| `"hcp"` | 六方 | 2 | 两层 |
| `"wurtzite"` | 六方 | 4 | (Zn, O) |
| `"lonsdaleite"` | 六方 | 4 | |
| `"graphite"` | 六方 | 4 | 每层的两个位置：给两种元素时类似六方 BN，层间正对的原子是不同元素 |
| `"graphene"` | 六方 | 2 | 两个位置：给两种元素时为六方 BN |

四方结构和其余的六方结构各有自己的默认 $c/a$：

| 结构 | 晶胞 | 原子数 | 默认 $c/a$ | 亚晶格 |
|---|---|---|---|---|
| `"l1_0"` | 四方 | 4 | 1 | CuAu 的 (Cu, Au)，沿 $z$ 分层 |
| `"d0_22"` | 四方 | 8 | 2 | Al<sub>3</sub>Ti 的 (Al, Ti) |
| `"bct"` | 四方 | 2 | 无 | 顶角、体心 |
| `"d0_19"` | 六方 | 8 | $\sqrt{2/3}$ | Ni<sub>3</sub>Sn 的 (Ni, Sn) |
| `"c14"` | 六方 | 12 | $\sqrt{8/3}$ | Laves 相 MgZn<sub>2</sub> 的 (Mg, Zn) |
| `"c36"` | 六方 | 24 | $\sqrt{32/3}$ | Laves 相 MgNi<sub>2</sub> 的 (Mg, Ni) |
| `"nias"` | 六方 | 4 | $\sqrt{8/3}$ | B8<sub>1</sub> 型 NiAs 的 (Ni, As) |
| `"omega"` | 六方 | 3 | $\sqrt{3/8}$ | 顶角上的原子、蜂窝上的两个原子 |

有些结构的内部坐标不由对称性决定，例如 Laves 相 `"c14"` 和 `"c36"`、D0<sub>19</sub>，以及尖晶石中的氧。这时结构采用理想值，使同类近邻原子的间距都相等，实际化合物与它略有差别。要用实测值，请[按空间群](#space-group)搭建晶体。

立方晶胞的晶格矢量是 $a\,\mathbf x$、$a\,\mathbf y$ 和 $a\,\mathbf z$，四方晶胞的晶格矢量是 $a\,\mathbf x$、$a\,\mathbf y$ 和 $c\,\mathbf z$。六方晶胞的晶格矢量是 $\mathbf a_1 = a\,\mathbf x$、$\mathbf a_2 = a(-\tfrac12\,\mathbf x + \tfrac{\sqrt3}{2}\,\mathbf y)$ 和 $\mathbf c = c\,\mathbf z$，所以它的盒子不是正交的。

### 取向 { #orientation }

`orientation` 中的方向，在立方晶体里是三个整数 $[hkl]$；在六方晶体里是三个整数 $[uvw]$，或者满足 $h + k + i = 0$ 的四个整数 $[hkil]$，其中 $[hkil]$ 表示 $[uvw] = [2h + k,\; h + 2k,\; l]$。MDAPY 会约去每个方向的公因数，所以 $[220]$ 和 $[110]$ 是一样的。

- **立方晶体。** 三个方向必须互相垂直。盒子也是正交的，第一个方向沿 x，第二个沿 y，第三个沿 z。如果三个方向构成左手系，得到的是晶体的镜像，而它和原来是同一个晶体。
- **四方和六方晶体。** 三个方向只要线性无关就可以。第一个沿 x，第二个在 xy 平面内。只有三个方向互相垂直时，盒子才是正交的。四方晶体的方向是以晶胞矢量为单位的三个整数 $[uvw]$，所以 $[101]$ 不是 $(101)$ 面的法向。

沿每个方向，盒子的长度都是最短的平移周期，也就是能让每个原子都移到同种元素原子上的最短平移。例如，在单一元素的 fcc 和 bcc 晶体里，它分别是 $\tfrac12[110]$ 和 $\tfrac12[111]$。在 CsCl 里则是整个 $[111]$，因为只移动一半会把 Cs 移到 Cl 上。

## 按空间群搭建 { #space-group }

任何晶体都由空间群、晶格常数和不等价原子的位置确定，这些数据在论文和数据库里都能查到。`build_from_space_group` 返回这种晶体的惯用晶胞：

```python
from mdapy.build import build_from_space_group

# 金红石 TiO2：Ti 在 2a，O 在 4f，x = 0.3048
rutile = build_from_space_group(
    "P4_2/mnm", ["Ti", "O"], [(0, 0, 0), (0.3048, 0.3048, 0)], a=4.594, c=2.959
)
assert len(rutile) == 6

# 六方轴下的刚玉 Al2O3，用空间群号指定
corundum = build_from_space_group(
    167, ["Al", "O"], [(0, 0, 0.3522), (0.3064, 0, 0.25)], a=4.759, c=12.991
)
assert len(corundum) == 30
```

原子位置用分数坐标给出，每组等价原子只给一个。MDAPY 把空间群的对称操作作用到这些原子上（操作来自 spglib 的数据库），距离小于 `tolerance` 的像算作同一个原子。所以位数不够的特殊位置，例如用 0.3333 表示 1/3，仍然只得到一个原子。需要更大的盒子时，用 [`replicate`](transform.md)。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `space_group` | int32 或 str | | | 空间群号（1 到 230）或 Hermann-Mauguin 符号，例如 `"Fm-3m"` 或 `"P6_3/mmc"` |
| `elements` | str 或 str 序列 | | | 每个位置的元素，或者所有位置共用的元素 |
| `positions` | (N, 3) float64 | | | 不等价原子的分数坐标 |
| `a`, `b`, `c` | float64 | `None` | Å | 晶格常数；`a` 总是需要给出 |
| `alpha`, `beta`, `gamma` | float64 | `None` | 度 | 晶胞的夹角 |
| `setting` | str | `None` | | 选用的 setting，见下文 |
| `tolerance` | float64 | 0.01 | Å | 距离在这个范围内的原子视为处在同一位置 |

晶系已经固定的晶格参数可以省略。立方晶系的空间群只需要 `a`，四方和六方需要 `a` 和 `c`，正交需要 `a`、`b` 和 `c`，单斜还需要唯一轴对应的夹角，默认是 `beta`。三斜需要全部六个参数。

### setting { #settings }

很多空间群有不止一种描述方式，同一组坐标在不同描述下代表不同的晶体。MDAPY 默认采用 International Tables 的标准 setting：

- 有两个原点的空间群，取**第二种原点选择**（origin choice 2），原点在对称中心上。例如在 `Fd-3m` 中，硅位于 (1/8, 1/8, 1/8)。各个数据库和程序的做法并不一致，pymatgen 对 `Fd-3m` 取第一种原点，所以要核对数据来源用的原点。
- 三方晶系中的菱方（R）空间群用**六方轴**。
- 单斜空间群以 **b 为唯一轴**。

要选用别的 setting，用 `setting` 给出 spglib 中的名称：`"1"` 表示第一种原点；`"R"` 表示菱方轴，这时给 `a` 和 `alpha`；`"c1"` 表示以 c 为唯一轴。另一种 setting 的符号，例如相对于 `"Pnma"` 的 `"Pbnm"`，也会选中那个 setting。

```python
diamond = build_from_space_group(227, "Si", (0, 0, 0), a=5.43, setting="1")
assert len(diamond) == 8
```

## 结果 { #results }

`build_crystal` 和 `build_from_space_group` 返回一个带 `element` 列的 [`System`](../system.md)，盒子在每个方向都是周期的。`build_from_space_group` 的盒子中，矢量 $a$ 沿 x，$b$ 在 xy 平面内。原子先按 z、再按 y、最后按 x 排序，也就是一个面接一个面、一行接一行。舍入误差不会打乱这个顺序：即使坐标的最后几位不同，同一个面或同一行的原子也能识别出来。

## 错误 { #errors }

遇到下面的情况，`build_crystal` 会抛出 `InvalidParameter`：

- 结构或元素不认识，或者元素的个数不适合这种结构；
- 晶格常数不是正数，给立方结构设置了 `c`，或者 bct、石墨、石墨烯没有给出 `c`；
- `orientation` 不是三个由整数组成的方向，或者其中有零矢量；
- 立方晶体的三个方向不互相垂直，或者四方、六方晶体的三个方向线性相关；
- 用四个整数表示的六方晶向，$h + k + i \ne 0$；
- `repeat` 不是一个或三个正整数。

遇到下面的情况，`build_from_space_group` 会抛出 `InvalidParameter`：

- 空间群、setting 或元素不认识；
- 缺少晶系需要的晶格参数，或者给出的参数与晶系矛盾，例如立方空间群中 `b` 不等于 `a`；
- 给出的夹角构不成晶胞；
- 两个位置重合，或者由对称性互相等价。

原子间距离小于 0.5 Å 时会发出警告，这通常说明某个特殊位置的坐标位数不够。

## 另见 { #see-also }

- atomsk 的 [`--create`](https://atomsk.univ-lille.fr/doc/en/mode_create.html) 可以搭建同样的晶体。只有一种情况两者不同：有两种元素的 bcc，方向 $[hkl]$ 的 $h$、$k$、$l$ 都是奇数。这时 atomsk 把 $\tfrac12[hkl]$ 当作周期，会把一种元素移到另一种元素上；`build_crystal` 则保持 CsCl 的有序排列，和 `"cscl"` 一样。
- LAMMPS 的 [`lattice`](https://docs.lammps.org/lattice.html) 加上 `orient`，可以在 LAMMPS 脚本里做同样的事。
- [表面与滑移系](slip-systems.md)列出了常见表面和滑移面的取向。

<!-- translated from 2046e331f286 -->
