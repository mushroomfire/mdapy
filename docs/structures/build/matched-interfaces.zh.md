# 界面与扭转层

晶格不同的两种晶体要放进同一个周期性盒子，一种晶体表面晶胞的某个倍数必须与另一种晶体表面晶胞的某个倍数重合。`match_lattices` 找出这样的公共晶胞，并说明用每一个晶胞时要让其中一种晶体产生多大的应变。选定晶胞以后，`build_interface` 把两种晶体叠放在里面。

石墨烯这类二维晶体的双层，其中一层转过一个角度，是同一个问题，只是没有应变。`commensurate_twists` 列出两层有公共晶胞的角度，搭建同样用 `build_interface`。

原子按两块完美晶体的位置放置。得到的结构只是起点，还需要弛豫。

## 两种晶体 { #two-crystals }

下面让钛 (0001) 长在铝 (111) 上：

```python
from mdapy.build import build_crystal, build_interface, match_lattices

aluminum = build_crystal("fcc", 4.05, elements="Al")
titanium = build_crystal("hcp", 2.95, c=4.68, elements="Ti")
matches = match_lattices(
    aluminum, titanium, surfaces=((1, 1, 1), (0, 0, 0, 1)), max_strain=0.03
)
for match in matches[:6]:
    print(match)
# LatticeMatch(area=7.10, cells=(1, 1), atoms=(1, 2), strain=(-0.0292, -0.0292, 0.0000), angle=0.00)
# LatticeMatch(area=7.10, cells=(1, 1), atoms=(1, 2), strain=(-0.0292, -0.0292, 0.0000), angle=60.00)
# LatticeMatch(area=49.72, cells=(7, 7), atoms=(7, 14), strain=(-0.0292, -0.0292, 0.0000), angle=21.79)
# LatticeMatch(area=49.72, cells=(7, 7), atoms=(7, 14), strain=(-0.0292, -0.0292, 0.0000), angle=38.21)
# LatticeMatch(area=92.33, cells=(13, 12), atoms=(13, 24), strain=(0.0104, 0.0104, 0.0000), angle=16.10)
# LatticeMatch(area=92.33, cells=(13, 12), atoms=(13, 24), strain=(0.0104, 0.0104, 0.0000), angle=43.90)

stack = build_interface(matches[4], (6, 3))  # 6 层铝的晶面，3 个钛晶胞
slab = build_interface(matches[4], (6, 3), vacuum=15.0)  # 带表面
stack.table["grain"]  # 铝为 0，钛为 1
```

最小的晶胞把钛在两个方向上都压缩 2.9 %。面积为 92 Å² 的晶胞只需要 1.0 % 的应变，因为钛转过了 16.1°，它的 12 个晶胞正好对上铝的 13 个。晶胞越大，几乎总能找到更小的应变，所以要在原子数和应变之间取舍。

`stack` 沿 z 是周期性的，因此含有两个界面。给出 `vacuum` 时，只有一个界面，另有两个自由表面。

**已知的取向关系。** 如果知道两种晶体的哪两个方向平行，就把它们传给 `directions`。角度从一个方向量到另一个方向，`angles` 只留下某个范围内的匹配。例如钛在铝的 (001) 面上，[11-20] 平行于 [110]：

```python
parallel = match_lattices(
    aluminum,
    titanium,
    surfaces=((0, 0, 1), (0, 0, 0, 1)),
    directions=((1, 1, 0), (1, 1, -2, 0)),
    angles=(-0.5, 0.5),
    max_area=150,
)
for match in parallel:
    print(match.cells, [round(x, 3) for x in match.strain], round(match.angle, 2))
# (7, 8) [-0.029, -0.019, 0.0] 0.0
# (9, 10) [-0.029, 0.009, 0.0] 0.0
# (11, 12) [-0.029, 0.028, 0.0] 0.0
# (16, 18) [-0.029, -0.004, 0.0] 0.0
```

## 扭转层 { #twisted-layers }

`commensurate_twists` 需要一层材料的晶胞。给出 `angle` 时，它在原子数不超过 `max_atoms` 的晶胞中查找，角度最接近的排在最前：

```python
from mdapy.build import commensurate_twists

graphene = build_crystal("graphene", 2.46, c=3.35, elements="C")
for twist in commensurate_twists(graphene)[:4]:
    print(round(twist.angle, 2), sum(twist.atoms))
# 21.79 28
# 27.8 52
# 13.17 76
# 17.9 124

twist = commensurate_twists(graphene, angle=5.0, max_atoms=2000)[0]
print(round(twist.angle, 3), sum(twist.atoms))  # 5.086 508
bilayer = build_interface(twist, (1, 1), vacuum=15.0)
trilayer = build_interface(twist, (1, 1, 1), vacuum=15.0)  # 第三层与第一层相同
```

`layers` 中多于两个数时，后面的数继续交替加上第一种和第二种晶体。因此 `trilayer` 的第三层正好位于第一层的正上方。

晶胞里原子更多时，做法一样。下一个例子搭建一层 MoS₂，上下都是真空。从这样的晶胞看不出两层之间该有多远，所以必须用 `gap` 给出最外层原子之间的距离。MoS₂ 只有三重轴，转 21.79° 和转 38.21° 得到不同的结构，所以两个都会列出：

```python
import numpy as np
from mdapy import Box, System

box = Box([[3.16, 0, 0], [-1.58, 1.58 * np.sqrt(3), 0], [0, 0, 20.0]])
atoms = np.array([[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.578], [2 / 3, 1 / 3, 0.422]])
disulfide = System(atoms @ box.matrix, box, elements=["Mo", "S", "S"])
twists = commensurate_twists(disulfide, max_atoms=42)
print([round(twist.angle, 2) for twist in twists])  # [21.79, 38.21]
sheets = build_interface(twists[0], (1, 1), gap=3.0, vacuum=15.0)
```

把铝和钛的堆叠从侧面画出来，石墨烯双层从上方画出来：

```python
from mdapy.transform import replicate
from mdapy.visualization import render, write_png

size = {"width": 600, "height": 600, "color": "grain", "colormap": "labels"}
from_the_side = render(replicate(stack, (2, 2, 1)), view="front", **size)
# 较大的双层中央边长 80 Å 的正方形
large = replicate(bilayer, (5, 5, 1))
from_the_middle = large["positions"] - large.box.matrix.sum(axis=0) / 2
square = np.abs(from_the_middle[:, :2]).max(axis=1) < 40
from_above = render(large, atoms=square, view="top", radius=0.5, box=False, **size)
write_png("images/matched-interfaces.png", np.hstack([from_the_side, from_above]))
```

![铝上的钛，以及扭转的石墨烯](images/matched-interfaces.png)

*左：刚搭建好的结构，沿表面方向看，下面是铝 (111)，上面是钛 (0001)，一个界面在中间，另一个在周期性边界处。右：相互转过约 5° 的两层石墨烯，从上方看。两层的原子在有些地方上下对齐，在另一些地方相互错开，于是形成莫尔条纹。*

## 参数 { #parameters }

`match_lattices(substrate, film, *, surfaces=((0, 0, 1), (0, 0, 1)), max_strain=0.03, max_area=200.0, angles=None, directions=(None, None))`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `substrate`、`film` | `System` | | | 两种晶体（衬底和薄膜）的晶胞，三个方向都是周期性的。同一种晶体取哪种晶胞，得到的匹配都一样 |
| `surfaces` | 2 × 3 或 4 个 int32 | 两者都是 (001) | | 每种晶体的晶面 (hkl)，以它的晶胞为准；六方晶胞也可以用 (hkil)。法向从衬底指向薄膜，这对极性晶体有影响 |
| `max_strain` | float64 | `0.03` | | 薄膜主应变的上限，拉伸和压缩都算 |
| `max_area` | float64 | `200.0` | Å² | 公共晶胞的最大面积，按衬底计算 |
| `angles` | 2 个 float64 | 任意 | 度 | 薄膜相对衬底的最小角度和最大角度 |
| `directions` | 2 × 3 或 4 个 int32 | 每个表面的一个最短晶格矢量 | | 每个表面内用来量角度的方向 [uvw]；六方晶胞也可以用 [hkil] |

`commensurate_twists(sheet, *, angle=None, max_atoms=1000)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `sheet` | `System` | | | 一层材料的晶胞，前两个矢量在层内，构成六方或正方晶格 |
| `angle` | float64 | `None` | 度 | 想要的角度。不给时，最小的晶胞排在最前 |
| `max_atoms` | int32 | `1000` | | 两层原子总数的上限 |

`build_interface(match, layers, *, gap=None, vacuum=None, translation=(0, 0), film_share=1.0, terminations=(0, 0))`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `match` | `LatticeMatch` | | | 公共晶胞，由上面两个函数之一得到 |
| `layers` | 2 个或更多 int32 | | | 衬底和薄膜的晶面层数。后面的数继续交替加上衬底和薄膜 |
| `gap` | float64 | 两种晶体内部间隙的平均值 | Å | 一种晶体最后的原子与下一种晶体最前的原子沿 z 的距离 |
| `vacuum` | float64 | `None` | Å | 沿 z 的真空厚度。不给时，最后一种晶体与第一种晶体的周期镜像相接 |
| `translation` | (2,) float64 | `(0, 0)` | Å | 薄膜沿 x 和 y 的平移 |
| `film_share` | float64 | `1.0` | | 薄膜承担的应变比例。取 0 时全部由衬底承担 |
| `terminations` | 2 个 int32 | `(0, 0)` | | 衬底和薄膜在哪里切开，见[下文](#terminations) |

一层晶面的厚度就是 `match.spacings`，其中可以有几层原子面：钛 (0001) 的一层是整个 c，含有两层原子面。因此每种晶体的成分始终不变。

### 终止面 { #terminations }

有些晶体可以在几个位置切开。例如钙钛矿沿 [001] 方向，SrO 面和 TiO₂ 面交替出现。`terminations` 给原子面之间的间隙编号：0 是最宽的间隙，1 是次宽的，同样宽的间隙从晶胞原点向上数。薄膜从切口的上方开始，衬底到切口的下方为止。在这个例子中，默认是 TiO₂ 与 LaO 相接，`terminations` 的四种组合就是四种可能的界面：

```python
titanate = build_crystal("perovskite", 3.905, elements=["Sr", "Ti", "O"])
aluminate = build_crystal("perovskite", 3.79, elements=["La", "Al", "O"])
match = match_lattices(titanate, aluminate, max_strain=0.04)[0]
# 衬底顶面是 SrO，薄膜底面是 AlO2
oxide = build_interface(match, (4, 4), vacuum=15.0, terminations=(1, 1))
```

## 结果 { #results }

`match_lattices` 和 `commensurate_twists` 返回由 `LatticeMatch` 组成的元组，前者先按面积、再按应变排序。如果几个匹配因两种晶体的对称性而等价，元组中只有其中一个，它的角度最小，或者最接近想要的角度。一个匹配的整数倍不再列出。

成对的值中，第一个属于衬底，第二个属于薄膜：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `area` | float64 | Å² | 晶胞在无应变衬底上的面积 |
| `cells` | 2 个 int32 | | 其中每个表面的原胞数 |
| `atoms` | 2 个 int32 | | 公共晶胞中每种晶体一层晶面的原子数 |
| `strain` | 3 个 float64 | | 应变全部由薄膜承担时，薄膜的应变 xx、yy 和 xy，x 沿晶胞的第一个矢量 |
| `max_strain` | float64 | | 两个主应变中绝对值较大的那个，取绝对值 |
| `angle` | float64 | 度 | 从衬底的方向到薄膜的方向的角度，从上方看逆时针为正 |
| `vectors` | 2 × (2, 3) float64 | | 公共晶胞的两个矢量，以每种晶体的晶胞矢量为单位 |
| `surfaces`、`directions` | 2 × 3 个 int32 | | 晶面和方向，用三个指数表示 |
| `spacings` | 2 个 float64 | Å | 每种晶体相邻晶面的间距 |

`build_interface` 返回一个 `System`，衬底在最下面。`grain` 列从下往上给各块晶体编号，从 0 开始。其他列的处理与[双晶](grain-boundaries.md#results)相同。

**盒子。** 第一个矢量沿 x，第二个在 xy 平面内。不给 `vacuum` 时，第三个矢量可能倾斜，这样晶面在周期性边界处也能接续下去。因此，一种晶体以 0° 放在自己上面，并使用默认的 `gap`，得到的就是完美晶体。

**应变。** 只有面内的矢量有应变。晶面之间的距离与给出的晶体相同，不考虑应变会在 z 方向引起的变化。

**弛豫。** 默认的 `gap` 只是估计值，最合适的 `translation` 也不知道。周期性的堆叠用 `minimize(system, calculator, cell="c")` 弛豫；如果关心能量，就比较几种平移。给出 `vacuum` 时，盒子保持不变。

## 错误 { #errors }

遇到下面的情况，这些函数会抛出 `InvalidParameter`：

- 晶体中没有原子，或者不是三个方向都有周期性；
- 表面或方向不是三个整数，或者给了四个整数，晶胞却不是前两个矢量成 120° 的六方晶胞；
- 方向不在它的表面内；
- `max_strain` 为负或不小于 0.5，`max_area` 不是正数，或者 `angles` 不是一个范围；
- 传给 `commensurate_twists` 的层既不是六方晶格也不是正方晶格。这时改用 `match_lattices`，两种晶体都取这一层，并给一个小的 `max_strain`；
- `layers` 不是两个或更多正整数，`gap` 或 `vacuum` 为负，`film_share` 不在 0 和 1 之间，或者没有这个终止面；
- 没有给 `gap`，而其中一种晶体的原子面之间有超过 5 Å 的间隙，例如真空中的单层。

如果在限制范围内没有匹配，元组是空的。

## 定义 { #definition }

2 × 2 矩阵 $\mathbf A$ 和 $\mathbf B$ 的各行是两个表面晶格的最短矢量。一个匹配是一对整数矩阵 $\mathbf M$ 和 $\mathbf N$，满足

$$
\mathbf N \mathbf B \, \mathbf U \mathbf R = \mathbf M \mathbf A
$$

其中 $\mathbf R$ 是转过 `angle` 的旋转，对称矩阵 $\mathbf U$ 是薄膜的应变加上单位矩阵。$\mathbf U$ 的本征值必须在 1 − `max_strain` 和 1 + `max_strain` 之间。

公共晶胞的概念和系统的搜索方法出自 [Zur 和 McGill (1984)](../../reference/references.md#zur1984)，他们的方法比较两边晶胞的最短矢量。MDAPY 则遍历面积不超过 `max_area` 的所有衬底晶胞，对每一个晶胞，试遍薄膜中所有能代替它那两个矢量的矢量。这样就不会漏掉限制范围内的匹配。两种晶体分担应变时，薄膜承担 $\mathbf U^{s}$，衬底承担其余部分 $\mathbf U^{1-s}$ 的逆，其中 $s$ 是 `film_share`。

两个相同的六方晶格在下面这些角度上可以无应变地重合：

$$
\cos\theta = \frac{3m^2 + 3mr + r^2/2}{3m^2 + 3mr + r^2}
$$

其中 $m$ 和 $r$ 是没有公约数的正整数（[Lopes dos Santos 等 2012](../../reference/references.md#lopesdossantos2012)）。这时石墨烯的晶胞有 $4(3m^2 + 3mr + r^2)$ 个原子；如果 $r$ 是 3 的倍数，则是它的三分之一。例如 $m = 31$、$r = 1$ 对应 1.05° 和 11908 个原子，用 `angle=1.05` 和 `max_atoms=12000` 就能得到。对于石墨烯，$\theta$ 和 60° − $\theta$ 是同一种结构，最多相差一个镜像。

## 另见 { #see-also }

- [晶界](grain-boundaries.md)构建同一种晶体两个晶粒之间的倾转晶界和其他晶界。
- [表面与滑移系](slip-systems.md)列出常见的表面。
- [合并原子体系](combine.md)把任意两个体系放进一个盒子。

<!-- translated from db0a0f508272 -->
