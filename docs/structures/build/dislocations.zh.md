# 位错

MDAPY 有四种方法构建直位错：

- **`insert_dislocation`** 按位错的弹性场移动任意体系的原子，弹性可以是各向同性的，也可以是各向异性的。
- **`edge_dislocation`** 沿一个平面拼接两块晶体，下面一块比上面一块多一个周期。
- **`dislocation_cylinder`** 围绕位错构建一个圆柱，圆柱的外壳固定不动。
- **`dislocation_quadrupole`** 构建含有两个反号位错的周期性晶体。

用原子模拟研究位错芯时，常用的两种模型就是圆柱和四极子。它们的位错可以从 bcc、fcc 和金刚石晶体的常见位错表 `DISLOCATIONS` 中选，也可以自己定义。

```python
import numpy as np
from mdapy.build import build_crystal, edge_dislocation, insert_dislocation

# 铁中沿 [111] 的螺位错
iron = build_crystal(
    "bcc",
    2.87,
    elements="Fe",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(10, 16, 2),
)
center = iron.box.matrix.diagonal() / 2 + [0.1, 0.1, 0.0]
screw = insert_dislocation(iron, [0, 0, 2.87 * np.sqrt(3) / 2], line="z", center=center)

# 铜中的刃位错：x 沿 [1-10]，y 沿位错线，z 垂直于
# (111) 滑移面；位错线方向取 +y 时，它的 Burgers 矢量是 1/2 [-110]
cell = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
)
edge = edge_dislocation(cell, (30, 2, 12))
```

用势函数弛豫后，这个刃位错分解成两个不全位错：

```python
from mdapy.calculators import EAM
from mdapy.identify import CommonNeighborAnalysis
from mdapy.simulation import minimize
from mdapy.visualization import render, write_png

relaxed = minimize(edge, EAM.zhou(["Cu"]), max_force=1e-3, max_steps=3000).system

cna = CommonNeighborAnalysis()
core = cna.compute(relaxed)
size = {"width": 600, "height": 500}
along_screw = render(screw, color=cna.compute(screw), view="top", **size, legend=True)
along_edge = render(
    relaxed, atoms=core.structure != 1, color=core, view="back", **size, legend=True
)
write_png("images/dislocations.png", np.hstack([along_screw, along_edge]))
```

![位错](images/dislocations.png)

*左：沿位错线看到的铁中的螺位错。位错芯周围的原子（白色）不是 bcc，其余的是 bcc（琥珀色）。盒子各面上的原子大多也不是 bcc，因为这些位移与周期性盒子不相容。右：沿位错线看到的铜中弛豫后的刃位错，去掉了 fcc 原子。两个 Shockley 不全位错（白色）之间夹着一条层错带（红色）。最上面和最下面的两排原子是自由表面。*

## 各向异性弹性、圆柱和四极子 { #anisotropic-elasticity-cylinders-and-quadrupoles }

如果给出晶体的弹性常数，位移就按各向异性弹性理论计算。圆柱和四极子这两种模型总是需要弹性常数，以立方晶胞的坐标轴为准。下面的例子用弛豫模型的同一个势函数来计算弹性常数。弛豫时，外壳的原子保持不动：

```python
from mdapy.build import DISLOCATIONS, dislocation_cylinder, dislocation_quadrupole
from mdapy.identify import DiamondStructure
from mdapy.properties.elastic import elastic_constants

zhou_cu, zhou_fe = EAM.zhou(["Cu"]), EAM.zhou(["Fe"])
cu = minimize(
    build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)), zhou_cu, cell="full"
).system
fe = minimize(
    build_crystal("bcc", 2.865, elements="Fe", repeat=(4, 4, 4)), zhou_fe, cell="full"
).system
a_cu, a_fe = cu.box.matrix[0, 0] / 3, fe.box.matrix[0, 0] / 4  # 3.615、2.866 Å
c_cu = elastic_constants(cu, zhou_cu).constants  # GPa：C11 168.5，C12 121.6，C44 75.4
c_fe = elastic_constants(fe, zhou_fe).constants  # GPa：229.6、135.5、116.7

# 铁的螺位错，按各向异性弹性计算，可用于任意体系
anisotropic = insert_dislocation(
    iron,
    [0, 0, 2.87 * np.sqrt(3) / 2],
    center=center,
    elastic=c_fe,
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
)

# 铜的刃位错，分解为相距 20 Å 的两个 Shockley 不全位错，
# 位于半径 50 Å、最外 6 Å 固定的圆柱中
edge = dislocation_cylinder(
    "fcc edge", a_cu, c_cu, 50.0, elements="Cu", length=2, dissociation=20.0
)
edge = minimize(edge, zhou_cu, max_force=1e-3).system  # 外壳保持不动

# 铁中螺位错的周期性四极子
quadrupole = dislocation_quadrupole("bcc screw", a_fe, c_fe, (8, 14, 1), elements="Fe")
quadrupole = minimize(quadrupole, zhou_fe, max_force=1e-3).system

# 硅的 30° 不全位错，层错向 -x 方向延伸
partial = dislocation_cylinder(
    "diamond 30 partial", 5.431, (165.6, 63.9, 79.5), 30.0, elements="Si", length=2
)

size = {"width": 500, "height": 500, "view": "top"}
fcc = cna.compute(edge)
pictures = [
    render(edge, atoms=fcc.structure != 1, color=fcc, box=False, **size, legend=True),
    render(quadrupole, color=cna.compute(quadrupole), **size, legend=True),
    render(
        partial,
        color=DiamondStructure().compute(partial),
        box=False,
        **size,
        legend=True,
    ),
]
write_png("images/dislocation-models.png", np.hstack(pictures))
```

![位错模型](images/dislocation-models.png)

*三幅图都是沿位错线看的。左：弛豫后的铜的刃位错，去掉了 fcc 原子，可以看到两个 Shockley 不全位错（白色）、它们之间的层错带（红色）和圆柱的自由表面。中：弛豫后的铁的螺位错四极子。每个位错芯由三列不是 bcc 的原子组成（白色）。右：刚构建好的硅的 30° 不全位错，位于 {111} 面的 glide 组上。它的内禀层错是六方金刚石结构（橙色）。*

## 常见位错 { #common-dislocations }

`DISLOCATIONS` 包含下表中的位错。每个位错的 x 都在滑移面内，y 垂直于滑移面，z 沿位错线。表中的 Burgers 矢量，是位错线方向取 +z 时[位错分析](../../analysis/dislocations.md)得到的矢量：

| 名称 | Burgers 矢量 | x | y | z（位错线） | 不全位错 |
|---|---|---|---|---|---|
| `"bcc screw"` | 1/2[-1-1-1] | [11-2] | [-110] | [111] | |
| `"bcc edge"` | 1/2[-1-1-1] | [111] | [-110] | [-1-12] | |
| `"bcc mixed"` | 1/2[-1-1-1]，70.5° | [-1-1-2] | [-110] | [11-1] | |
| `"bcc <100> edge"` | [-100] | [100] | [010] | [001] | |
| `"bcc <100>{110} edge"` | [-100] | [100] | [011] | [0-11] | |
| `"fcc screw"` | 1/2[-110] | [11-2] | [111] | [1-10] | 1/6[-211] + 1/6[-12-1] |
| `"fcc edge"` | 1/2[-110] | [1-10] | [111] | [-1-12] | 1/6[-211] + 1/6[-12-1] |
| `"diamond screw"` | 1/2[-110] | [11-2] | [111] | [1-10] | 两个 30° 不全位错 |
| `"diamond 60"` | 1/2[-101] | [11-2] | [111] | [1-10] | 1/6[-211] (30°) + 1/6[-1-12] (90°) |
| `"diamond 30 partial"` | 1/6[-12-1] | [11-2] | [111] | [1-10] | |
| `"diamond 90 partial"` | 1/6[-1-12] | [11-2] | [111] | [1-10] | |

金刚石的位错在 glide 组上，也就是在两个靠得很近的原子面之间。bcc 的螺位错取易芯。

要构建别的位错，可以定义 `Dislocation(structure, orientation, burgers, *, partial=False, core=(0.5, 0.5))`：

- `structure` 是 [`build_crystal`](crystals.md) 支持的任意一种立方结构。
- `orientation` 给出沿 x、y 和 z 的晶向。它们必须互相正交，并构成右手系。
- `burgers` 是 Burgers 矢量，以晶格常数为单位，以立方晶胞的坐标轴为准。它必须在滑移面内。
- `partial=True` 表示这是单个 Shockley 不全位错，它的 −x 一侧有层错。
- `core` 是一对数 (s, t)，用来确定位错线的位置：沿 x 方向，位错线与下方原子面中某一行原子相隔 s 个行间距；在高度上，它位于从下方原子面到上方原子面这段距离的比例 t 处。

## 参数 { #parameters }

`insert_dislocation(system, burgers, *, line=2, normal=1, center=None, poisson=1/3, elastic=None, orientation=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `burgers` | (3,) float64 | | Å | 位错线方向取 +`line` 时位错分析得到的 Burgers 矢量。它必须在切割面内。沿 `line` 的部分是螺型分量，其余是刃型分量 |
| `line` | int32 或 str | `"z"` | | 位错线所沿的笛卡尔轴 |
| `normal` | int32 或 str | `"y"` | | 垂直于切割面的笛卡尔轴，不能与 `line` 相同 |
| `center` | (3,) float64 | 盒子中心 | Å | 位错线上的一点 |
| `poisson` | float64 | 1/3 | | Poisson 比，用于各向同性弹性中的刃型部分 |
| `elastic` | (3,) 或 (6, 6) float64 | `None` | 任意 | 弹性常数 (C11, C12, C44) 或它们的 Voigt 矩阵，以立方晶胞的坐标轴为准。给出后，位移按各向异性弹性计算 |
| `orientation` | 三个方向 | 立方轴 | | 沿 x、y 和 z 的晶向，与 `elastic` 一起使用 |

`dislocation_cylinder(dislocation, a, elastic, radius, *, elements="X", length=1, fixed=6.0, dissociation=0.0, displaced=True, force_constants=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `dislocation` | str 或 `Dislocation` | | | `DISLOCATIONS` 中的名称，或自己定义的 `Dislocation` |
| `a` | float64 | | Å | 晶格常数 |
| `elastic` | (3,) 或 (6, 6) float64 | | 任意 | 弹性常数 (C11, C12, C44) 或它们的 Voigt 矩阵，以立方晶胞的坐标轴为准 |
| `radius` | float64 | | Å | 圆柱的半径 |
| `elements` | str 或序列 | `"X"` | | 与 `build_crystal` 的相同 |
| `length` | int32 | 1 | | 沿位错线的晶体周期数 |
| `fixed` | float64 | 6 | Å | 外壳的厚度，外壳中的原子固定不动。它最好不小于势函数的截断半径 |
| `dissociation` | float64 | 0 | Å | fcc 或金刚石位错的两个 Shockley 不全位错之间的距离，取整到整数个原子行。为 0 时位错不分解 |
| `displaced` | bool | `True` | | 设为 `False` 时，得到同样的原子和同样的顺序，但它们留在完美晶体中的位置。这就是[位错芯分析](../../analysis/dislocation-cores.md)所用的参考构型 |
| `force_constants` | `Phonons` 或 `ForceConstants` | `None` | | 晶体的力常数，所用晶胞的坐标轴和沿 z 的周期与圆柱相同。它会加上各子晶格在应变下的相对移动，金刚石这样的晶体使用[柔性边界](../../properties/flexible-boundary.md)时需要它 |

`dislocation_quadrupole(dislocation, a, elastic, repeat, *, elements="X", dissociation=0.0, displaced=True)`

`repeat` 给出取向后的晶体沿 x、y 和 z 的周期数，其中 x 和 y 方向至少为 2。其他参数与 `dislocation_cylinder` 的相同。位错必须是全位错，不能是不全位错。设 `displaced=False` 时，盒子也不倾斜。

`edge_dislocation(cell, repeat)`

`cell` 是正交的周期性晶胞，它沿 x 的周期就是 Burgers 矢量。`repeat` 是 (nx, ny, nz)：沿 x 方向，位错线以下有 nx + 1 个周期，以上有 nx 个；沿 y 有 ny 个周期；沿 z 有 nz 个，至少为 2。

## 结果 { #results }

**`insert_dislocation`** 返回同样的原子，它们移到了新的位置，盒子不变。如果盒子在垂直于位错线的方向上是周期性的，这些位移就与它不相容，所以晶体在这种盒子的各面上不连续。切割面也会延伸到其中一个面。

**`edge_dislocation`** 返回两块晶体的位置和元素。沿 x 方向，下面一块被压缩，上面一块被拉伸，两块都变成 nx + 1/2 个周期长。盒子沿 x 和 y 是周期性的，沿 z 不是。位错线沿 y，在两块晶体之间、x 方向的正中。用势函数弛豫之后，位错芯才会形成。在 fcc 金属中，位错这时会分解成两个 Shockley 不全位错，中间是一条层错带。

**`dislocation_cylinder`** 返回轴沿 z 的圆柱，盒子只沿 z 是周期性的。位错线在 x 和 y 的正中；如果位错已分解，正中就在两个不全位错之间。`movable` 列为 (N, 3) bool，外壳原子的值是 `False`，所以 `minimize` 会让它们保持不动。如果想让它们跟随位错芯移动，从而只用很小的圆柱，用 [`relax_dislocation`](../../properties/flexible-boundary.md)。

**`dislocation_quadrupole`** 返回完全周期性的晶体。一个位错在盒子沿 x 和 y 的四分之一处；如果它已分解，位于该处的是 −x 一侧的不全位错。反号的位错沿这两个方向各偏移半个盒子。因此，每个位错周围都有四个反号的位错。盒子按这两个位错的塑性应变倾斜。如果 Burgers 矢量有刃型部分，两个滑移面之间会移去一层原子，原因见[定义](#definition)。

## 错误 { #errors }

下面的情况都会抛出 `InvalidParameter`。

对于 `insert_dislocation`：

- `line` 和 `normal` 是同一个轴，或者轴的名称未知；
- Burgers 矢量的分量不是三个，或者不在切割面内；
- Poisson 比不在 −1 和 0.5 之间；
- 弹性常数的形状不是 (3,) 或 (6, 6)，或者不是对称正定的；
- `orientation` 不是三个互相正交的方向；
- 有原子正好在位错线上。

对于 `edge_dislocation`：晶胞不是正交的或不是周期性的，或者 `repeat` 中有的数太小。

对于 `Dislocation`：

- 结构不是立方的；
- 取向不正交，或者不是右手系；
- Burgers 矢量为零，或者不在滑移面内。

对于 `dislocation_cylinder` 和 `dislocation_quadrupole`：

- 名称未知，晶格常数不为正，或者弹性常数无效；
- `radius` 不为正，`fixed` 或 `dissociation` 为负，或者 `length` 不是正整数；
- `repeat` 不是三个正整数，或者沿 x 或 y 小于 2；
- 四极子的位错是不全位错；
- 位错不能分解，却给出了 `dissociation`。不能分解的有：不全位错，fcc 和金刚石以外的结构，{111} 以外的滑移面，以及不等于两个 Shockley 不全位错之和的 Burgers 矢量。

## 定义 { #definition }

**Burgers 矢量的正负号。** 位错线方向取 +`line` 时，Burgers 矢量 $\mathbf b$ 就是[位错分析](../../analysis/dislocations.md)得到的矢量，也与 OVITO 的相同。它与 Hirth 和 Lothe 的 Burgers 矢量（FS/RH）方向相反。因此，这里使用他们的公式时代入 $-\mathbf b$。

**各向同性弹性。** 坐标从 `center` 量起：$x_2$ 沿 `normal`，$x_3$ 沿 `line`，$x_1$ 沿剩下的那个笛卡尔轴。Burgers 矢量的螺型部分 $b_s$ 是它沿 $x_3$ 的分量，使原子沿位错线移动。刃型部分 $b_e$ 是它沿 $x_1$ 的分量，使原子在垂直于位错线的平面内移动：

$$
u_3 = -\frac{b_s}{2\pi} \operatorname{atan2}(x_2, x_1),
$$

$$
u_1 = -\frac{b_e}{2\pi}\left[\arctan\frac{x_2}{x_1} + \frac{x_1 x_2}{2(1-\nu)(x_1^2 + x_2^2)}\right],
\qquad
u_2 = \frac{b_e}{2\pi}\left[\frac{1-2\nu}{4(1-\nu)} \ln(x_1^2 + x_2^2) + \frac{x_1^2 - x_2^2}{4(1-\nu)(x_1^2+x_2^2)}\right],
$$

其中 $u_1$、$u_2$ 和 $u_3$ 是沿 $x_1$、$x_2$ 和 $x_3$ 的位移，$\nu$ 是 Poisson 比。绕位错线逆时针，从原子到原子走一个闭合回路，再在完美晶体中走同样的各步，这些步的总和就是 $\mathbf b$。

螺型部分的切割面是半平面 $x_1 < 0$，刃型部分的切割面是半平面 $x_1 > 0$。在后一个半平面处，如果 $b_e > 0$，平面以上的原子在施加位移之前先沿 $+x_1$ 移动 $|b_e|/2$，平面以下的原子在施加位移之后退回 $|b_e|/2$。如果 $b_e < 0$，上下互换。atomsk 的 `-dislocation ... edge` 也是这样做的。

本节的公式和切割面适用于 $x_1$、$x_2$ 和 $x_3$ 构成右手系的情况，默认的轴就是这样。如果它们构成左手系，例如位错线沿 z、法向沿 x，计算时 $\mathbf b$ 就取相反的符号。这样，位错线方向取 +`line` 时，Burgers 矢量仍然是 $\mathbf b$。

**各向异性弹性。** 设 $C_{ijkl}$ 是位错坐标轴 $x_1$、$x_2$、$x_3$ 下的弹性常数，位移就是 Stroh 的解：

$$
\mathbf u = -\frac{1}{\pi} \operatorname{Im} \sum_{\alpha=1}^{3}
\mathbf a_\alpha \ln(x_1 + p_\alpha x_2)\, \mathbf l_\alpha \cdot \mathbf b ,
$$

其中 $\mathbf u$ 是位移，$\operatorname{Im}$ 表示虚部。$\alpha = 1, 2, 3$ 给方程 $\det[Q + p(R + R^\mathsf T) + p^2 T] = 0$ 中虚部为正的根 $p_\alpha$ 编号，式中的 $3 \times 3$ 矩阵是 $Q_{ik} = C_{i1k1}$、$R_{ik} = C_{i1k2}$ 和 $T_{ik} = C_{i2k2}$。$(\mathbf a_\alpha, \mathbf l_\alpha)$ 是 Stroh 六阶本征问题的本征矢量，对每个根分别给出位移的部分和面力的部分。它们按 $2\, \mathbf a_\alpha \cdot \mathbf l_\alpha = 1$ 归一化。

这里螺型和刃型两部分的切割面都是半平面 $x_1 < 0$。从下往上穿过它时，位移减少 $\mathbf b$。当位错线沿 z、切割面垂直于 y 时，这些位移就是 atomsk 使用弹性张量时对 $-\mathbf b$ 给出的位移。

如果有两个根相差不到 $10^{-4}$，晶体绕位错线实际上就是各向同性的。这时改用上面的各向同性位移，Poisson 比取 Voigt 平均的值。

**不全位错。** 在圆柱和四极子中，位错在它的 {111} 滑移面上分解成 Shockley 不全位错 $\mathbf b = \mathbf b_1 + \mathbf b_2$，其中 $\mathbf b_2$ 在 +x 一侧。在两个不全位错之间，滑移面以上的晶体移动 $-\mathbf b_2$。这必须产生内禀层错，所以 $-\mathbf b_2$ 等于指向上方某个最近邻的矢量在滑移面上的投影。每条位错线都在两个原子面之间，沿 x 方向在两行原子之间。位移按原子在完美晶体中的位置计算。

**四极子。** 切割面从第一个位错出发，沿它的滑移面走到一半，再穿过中间的各原子面，然后沿第二个位错的滑移面到达第二个位错。在切割面穿过原子面的地方，刃型部分 $b_x$ 会拉开一条缝隙，或者把原子挤到一起。第二个位错放在第一个的上方还是下方，要使原子是被挤到一起的；切割面旁边宽度为 $|b_x|$ 的一层原子随后被移去。

两个位错以及它们在两个方向上各 10 个盒子周期以内的镜像，位移全部相加。这个和还差一个线性项才是周期性的。这一项的取法是：从一个周期镜像到下一个，位移改变 $\Delta_k$，盒子矢量 $\mathbf c_k$（$k = 1, 2$）则变成 $\mathbf c_k + \Delta_k$：

$$
\Delta_k = -\frac{1}{L_x L_y} \sum_{\text{cuts}} \mathbf b_s
\,(\hat{\mathbf z} \times \mathbf d_s) \cdot \mathbf c_k ,
$$

其中 $L_x$ 和 $L_y$ 是盒子沿 x 和 y 的长度，$\hat{\mathbf z}$ 是沿位错线的单位矢量，$\mathbf d_s$ 是切割面的每一段，$\mathbf b_s$ 是这一段之前各位错线的 Burgers 矢量之和的相反数。$\Delta_k$ 是这两个位错的塑性应变，在线弹性理论中，它使平均应力为零。刃位错的位错芯会留下一定的应力，它随盒子面积的增大而减小。

!!! quote "请引用"
    [Hirth 和 Lothe (1982)](../../reference/references.md#hirth1982)；使用弹性常数时，引用 [Stroh (1958)](../../reference/references.md#stroh1958)；使用四极子时，引用 [Bulatov 和 Cai (2006)](../../reference/references.md#bulatov2006)。

## 另见 { #see-also }

- [位错环](loops-and-precipitates.md)介绍怎样构建闭合的位错线，可以带间隙原子或空位，也可以都不带。
- [位错芯](../../analysis/dislocation-cores.md)计算这些模型的微分位移、Nye 张量和错排量。
- [表面与滑移系](slip-systems.md)列出这些位错的滑移系。
- [缺陷能量](../../properties/defect-energies.md)计算它们的层错能。
- 对于方向相反的 Burgers 矢量，atomsk 的 [`-dislocation`](https://atomsk.univ-lille.fr/doc/en/option_disloc.html) 给出相同的位置，只差舍入误差，因为 atomsk 遵循 Hirth 和 Lothe 的约定。这适用于各向同性的螺位错和刃位错；使用弹性张量时，适用于位错线沿 z、切割面垂直于 y 的情况。
- [matscipy](https://github.com/libAtoms/matscipy) 有一个位错模块，可以构建同样的模型。

<!-- translated from b8b4aff22189 -->
