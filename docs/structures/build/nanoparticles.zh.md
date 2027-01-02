# 纳米颗粒与纳米线

模拟纳米颗粒或纳米线，先要有一个形状合理的初始结构。`WulffShape` 由表面能算出晶体的平衡形状，并从晶体里切出这种形状的颗粒。`build_nanowire` 切出无限长的纳米线，`build_icosahedron` 构建许多金属的小团簇常见的二十面体。三者都只按几何构型摆放原子，不做弛豫。

## Wulff 形状的颗粒 { #particles-of-the-wulff-shape }

平衡时，体积一定的自由晶体取总表面能最低的形状。[Wulff (1901)](../../reference/references.md#wulff1901) 的作图法给出这个形状：每个晶面到中心的距离与它的表面能成正比，所以形状只由表面能的比值决定。

每一族晶面只需用 Miller 指数写出其中一个，MDAPY 会补上晶体点群下与它等价的所有晶面。下面的表面能是示例值。

```python
from mdapy.build import WulffShape, build_crystal

copper = build_crystal("fcc", 3.615, elements="Cu")
shape = WulffShape(copper, {(1, 1, 1): 1.0, (1, 0, 0): 1.15, (1, 1, 0): 1.3})
len(shape.miller)  # 26 个晶面：{111} 8 个，{100} 6 个，{110} 12 个
shape.family_fractions  # 各族晶面占表面积的比例，{110} 为 0

particle = shape.particle(diameter=40.0)  # Å，等体积球的直径
fixed = shape.particle(atoms=1000)  # 这个形状能取到的最接近的原子数
len(particle), len(fixed)
```

表面能高的晶面可能根本不出现在形状上，它的面积占比就是 0，这里的 {110} 就是如此。对 fcc 和 bcc 晶体的立方体、八面体及其截角形状，两个表面能的比值决定了形状。表中的原子数是 fcc 晶体的：

| $\gamma_{100}/\gamma_{111}$ | 形状 |
|---|---|
| $\le 1/\sqrt3 \approx 0.577$ | 立方体 |
| $\sqrt3/2 \approx 0.866$ | 立方八面体，原子数 13、55、147、309、… |
| $2/\sqrt3 \approx 1.155$ | 六边形面为正六边形的截角八面体，原子数 38、201、586、1289、… |
| $\ge \sqrt3 \approx 1.732$ | 八面体 |

原子组成的颗粒只能成组地长大，因为形状扩大时会同时碰到一组原子。所以指定 `atoms` 时得到的是最接近的可取原子数，实际是多少用 `len` 查看。可取的原子数还取决于形状中心的位置。中心默认在晶体的第一个原子上，用 `center`（晶胞的分数坐标）可以放到别处，例如放在 fcc 晶胞的原子之间：

```python
regular = WulffShape(copper, {(1, 1, 1): 1.0, (1, 0, 0): 1.1547})
len(regular.particle(atoms=38, center=(0.5, 0.5, 0.5)))  # 38
len(regular.particle(atoms=201))  # 201，以一个原子为中心
```

表面能的单位是 J/m² 时，由形状的表面积就能算出颗粒的总表面能：

```python
area = shape.surface_area(40.0)  # Å²
energy = shape.mean_energy * area / 16.0218  # eV
```

### 其他晶体 { #other-crystals }

指数相对于你传入的晶胞的基矢，所以要传入惯用胞，而不是扩胞后的盒子。六方晶胞里可以用四指数 (hkil)。闪锌矿这类没有反演中心的晶体，(111) 和 $(\bar1\bar1\bar1)$ 可以有不同的表面能。

```python
magnesium = build_crystal("hcp", 3.21, c=5.21, elements="Mg")
hexagonal = WulffShape(
    magnesium, {(0, 0, 0, 1): 1.0, (1, 0, -1, 0): 1.1, (1, 0, -1, 1): 1.15}
).particle(diameter=40.0)

gaas = build_crystal("zincblende", 5.65, elements=["Ga", "As"])
polar = WulffShape(gaas, {(1, 1, 1): 1.0, (-1, -1, -1): 1.3, (1, 1, 0): 1.1})
```

## 核壳颗粒 { #core-shell }

要让一种元素做核、另一种元素做壳，用 [`substitute`](defects.md) 改变外层原子的元素即可。如果壳层厚度按原子层数计，先选出近邻数少于 12 的原子（即 fcc 颗粒的表面），再逐层[扩展选区](../expand-selection.md)：

```python
import numpy as np
from mdapy.build import substitute
from mdapy.neighbor import NeighborList, expand_selection

core = regular.particle(atoms=1289)
neighbors = NeighborList.build(core, cutoff=3.0)  # Å，第一近邻
surface = np.bincount(neighbors.i, minlength=len(core)) < 12
outer = expand_selection(core, surface, cutoff=3.0)  # 两层
core_shell = substitute(core, "Pd", atoms=outer)
```

球形的核则按原子到颗粒中心的距离来选：

```python
x = core["positions"]
far = np.linalg.norm(x - x.mean(axis=0), axis=1) > 10.0  # Å
spherical = substitute(core, "Pd", atoms=far)
```

## 二十面体 { #icosahedra }

fcc 金属的小颗粒常常是二十面体，由二十个互成孪晶的四面体组成。`build_icosahedron` 构建 [Mackay (1962)](../../reference/references.md#mackay1962) 二十面体，也就是一个原子外面套上若干个完整的壳层：

```python
from mdapy.build import build_icosahedron

icosahedron = build_icosahedron(4, 2.55, element="Cu")  # 309 个原子
```

$n$ 个壳层的二十面体有 $(10n^3 + 15n^2 + 11n + 3)/3$ 个原子，即 13、55、147、309、…。`bond` 是同一壳层内相邻原子的距离。相邻壳层之间的近邻要近 4.9 %，因为二十个四面体不发生应变就无法填满空间。

## 纳米线 { #nanowires }

`build_nanowire` 返回无限长纳米线的一个周期，沿轴向是周期的。轴沿晶向 [uvw]，并放在 z 方向。截面可以是圆、正多边形，或者由包含轴向的晶面做出的二维 Wulff 形状。

```python
from mdapy.build import build_nanowire
from mdapy.transform import replicate

round_wire = build_nanowire(copper, (0, 0, 1), 30.0)  # Å
hexagonal_wire = build_nanowire(copper, (1, 1, 1), 30.0, sides=6)
faceted = build_nanowire(
    copper, (1, 1, 0), 30.0, surface_energies={(1, 1, 1): 1.0, (1, 0, 0): 1.15}
)
long_wire = replicate(faceted, (1, 1, 10))
round_wire.box.lengths[2]  # 周期，3.615 Å
```

`diameter` 是与截面面积相等的圆的直径。x 轴取晶体第一个基矢在垂直于纳米线平面上的投影；如果第一个基矢就是轴向，则用第二个基矢。多边形有一条边的法向沿 x。给出表面能时，只有包含轴向的晶面起作用，这些晶面必须能围成封闭的截面。

下面画出截角八面体、切掉一半的核壳颗粒、二十面体和带晶面的纳米线：

```python
from mdapy.transform import slice
from mdapy.visualization import render, write_png

half = slice(core_shell, "y", core_shell.box.lengths[1] / 2, invert=True)
options = dict(box=False, width=400, height=400)
oblique = (-0.8, 0.9, -0.5)
pictures = [
    render(regular.particle(atoms=1289), view=oblique, **options),
    render(half, view=(-0.35, 1.0, -0.3), **options),
    render(build_icosahedron(5, 2.55, element="Cu"), view=(-0.2, 1.0, -0.4), **options),
    render(replicate(faceted, (1, 1, 5)), view=(-1.0, 0.8, -0.35), **options),
]
write_png("images/nanoparticles.png", np.hstack(pictures))
```

![截角八面体、切开的核壳颗粒、二十面体和纳米线](images/nanoparticles.png)

*从左到右依次是：1289 个铜原子的截角八面体；同一颗粒把外面两层换成钯后切掉一半；561 个原子的二十面体；沿 [110] 的带晶面纳米线的五个周期。*

## 模拟之前 { #before-you-simulate }

原子都在晶体的格点上，表面、棱和孪晶界没有弛豫。使用结构的能量或开始模拟之前，先用势函数[弛豫](../../simulation/minimize.md)。

## 参数 { #parameters }

`mdapy.build.WulffShape(crystal, surface_energies)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 晶体的一个晶胞，三个基矢方向都是周期的 |
| `surface_energies` | 映射 | | 任意 | 各晶面的表面能，键为 (h, k, l) 或 (h, k, i, l)，单位必须一致 |

`WulffShape.particle(*, diameter=None, atoms=None, center=None, vacuum=10.0)` 的 `diameter` 和 `atoms` 必须且只能给一个。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `diameter` | float64 | `None` | Å | 与形状等体积的球的直径；颗粒包含形状内部和面上的原子 |
| `atoms` | int32 | `None` | | 想要的原子数 |
| `center` | (3,) float64 | 第一个原子 | 分数坐标 | 形状的中心 |
| `vacuum` | float64 | 10 | Å | 盒子在 x、y、z 方向比颗粒宽出的量 |

`mdapy.build.build_nanowire(crystal, direction, diameter, *, sides=None, surface_energies=None, center=None, vacuum=10.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `direction` | int32 序列 | | | 轴向 [uvw]，六方晶胞中也可用 [uvtw] |
| `diameter` | float64 | | Å | 与截面面积相等的圆的直径 |
| `sides` | int32 | `None` | | 截面改为正多边形，至少 3 条边 |
| `surface_energies` | 映射 | `None` | 任意 | 带晶面的截面，写法同 `WulffShape`；不能与 `sides` 同时给出 |
| `center` | (3,) float64 | 第一个原子 | 分数坐标 | 轴上的一点 |
| `vacuum` | float64 | 10 | Å | 盒子在 x、y 方向比纳米线宽出的量 |

`mdapy.build.build_icosahedron(shells, bond, *, element="X", vacuum=10.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `shells` | int32 | | | 中心原子外的壳层数，至少为 1 |
| `bond` | float64 | | Å | 同一壳层内近邻的距离 |
| `element` | str | `"X"` | | 所有原子的元素 |
| `vacuum` | float64 | 10 | Å | 含义同颗粒 |

## 结果 { #results }

`WulffShape` 有下列属性：

| 属性 | 类型 | 含义 |
|---|---|---|
| `miller` | (F, 3) int32 | 所有晶面，包括等价晶面 |
| `energies` | (F,) float64 | 各晶面的表面能 |
| `area_fractions` | (F,) float64 | 各晶面占表面积的比例，没有出现的晶面为 0 |
| `family_fractions` | dict | 你给出的各族晶面占表面积的比例 |
| `mean_energy` | float64 | 按面积平均的表面能 |

方法 `surface_area(diameter)` 返回形状的表面积，单位 Å²。

三个构建函数都返回 `System`。颗粒和纳米线保留晶胞的各列，原子按 z 排序。颗粒和二十面体的盒子没有周期性，纳米线的盒子只在 z 方向是周期的。

## 错误 { #errors }

参数取值无效时，三者都抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。两个等价晶面的表面能不同，或者晶面围不成封闭的形状（例如六方晶体只给 {0001}）时，`WulffShape` 也抛出该异常。颗粒或纳米线小到一个原子都没有时同样如此。

## 另见 { #see-also }

- [表面与滑移系](slip-systems.md)列出构建平整表面时晶体的取向。

<!-- translated from 0732e4f637fc -->
