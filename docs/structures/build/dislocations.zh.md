# 位错

`insert_dislocation` 用直位错的弹性场（各向同性或各向异性）使体系的原子发生位移；`edge_dislocation` 拼接两块晶体，线以下比线以上多一个周期。`dislocation_cylinder` 和 `dislocation_quadrupole` 围绕 bcc、fcc 和金刚石晶体中的常见位错 `DISLOCATIONS` 或你自定义的位错，构建原子模拟研究位错芯的两种模型：外壳固定的圆柱，以及周期性四极子。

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
# (111) 滑移面；沿 +y 方向的 Burgers 矢量为 1/2 [-110]
cell = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
)
edge = edge_dislocation(cell, (30, 2, 12))
```

用势函数弛豫后，刃位错分解：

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

*左：沿位错线看到的铁中螺位错：芯（白色）周围是 bcc 原子（琥珀色）；切割面终止处的盒子面上的原子也不是 bcc。右：沿位错线看到的铜中弛豫后的刃位错，不含 fcc 原子：两个 Shockley 分位错（白色）围着一条层错带（红色），位于上下两个自由表面之间。*

## 各向异性弹性、圆柱和四极子 { #anisotropic-elasticity-cylinders-and-quadrupoles }

给出晶体的弹性常数时，位移为各向异性弹性理论的位移。两种模型接受立方晶胞的弹性常数（这里取自势函数），弛豫时外壳原子固定：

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

# 各向异性弹性下铁的螺位错，可用于任意体系
anisotropic = insert_dislocation(
    iron,
    [0, 0, 2.87 * np.sqrt(3) / 2],
    center=center,
    elastic=c_fe,
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
)

# 铜的刃位错，分解为相距 20 Å 的两个 Shockley 分位错，
# 位于半径 50 Å、最外 6 Å 固定的圆柱中
edge = dislocation_cylinder(
    "fcc edge", a_cu, c_cu, 50.0, elements="Cu", length=2, dissociation=20.0
)
edge = minimize(edge, zhou_cu, max_force=1e-3).system  # 外壳保持不动

# 铁中螺位错的周期性四极子
quadrupole = dislocation_quadrupole("bcc screw", a_fe, c_fe, (8, 14, 1), elements="Fe")
quadrupole = minimize(quadrupole, zhou_fe, max_force=1e-3).system

# 硅的 30° 分位错，层错向 -x 方向延伸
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

*沿位错线看。左：弛豫后铜的刃位错，不含 fcc 原子：层错带（红色）周围的两个 Shockley 分位错（白色），以及圆柱的自由表面。中：弛豫后铁的螺位错四极子，每个芯是三列非 bcc 的原子（白色）。右：硅在 {111} 面 glide 组上的 30° 分位错，其本征层错呈六方金刚石（橙色）。*

`DISLOCATIONS` 包含下列位错，每个都取 x 在其滑移面内、y 垂直于滑移面、z 沿位错线，Burgers 矢量为[位错分析](../../analysis/dislocations.md)沿 +z 方向所得：

| 名称 | Burgers 矢量 | x | y | z（位错线） | 分位错 |
|---|---|---|---|---|---|
| `"bcc screw"` | 1/2[-1-1-1] | [11-2] | [-110] | [111] | |
| `"bcc edge"` | 1/2[-1-1-1] | [111] | [-110] | [-1-12] | |
| `"bcc mixed"` | 1/2[-1-1-1]，70.5° | [-1-1-2] | [-110] | [11-1] | |
| `"bcc <100> edge"` | [-100] | [100] | [010] | [001] | |
| `"bcc <100>{110} edge"` | [-100] | [100] | [011] | [0-11] | |
| `"fcc screw"` | 1/2[-110] | [11-2] | [111] | [1-10] | 1/6[-211] + 1/6[-12-1] |
| `"fcc edge"` | 1/2[-110] | [1-10] | [111] | [-1-12] | 1/6[-211] + 1/6[-12-1] |
| `"diamond screw"` | 1/2[-110] | [11-2] | [111] | [1-10] | 两个 30° 分位错 |
| `"diamond 60"` | 1/2[-101] | [11-2] | [111] | [1-10] | 1/6[-211] (30°) + 1/6[-1-12] (90°) |
| `"diamond 30 partial"` | 1/6[-12-1] | [11-2] | [111] | [1-10] | |
| `"diamond 90 partial"` | 1/6[-1-12] | [11-2] | [111] | [1-10] | |

金刚石的位错位于 glide 组上，即成对原子面之间；bcc 螺位错取其易芯（easy core）。你自定义的 `Dislocation(structure, orientation, burgers, *, partial=False, core=(0.5, 0.5))` 接受任意立方结构、取向和滑移面内的 Burgers 矢量（以晶格常数为单位，在立方晶胞坐标轴下）；`core` 把位错线放在从下方原子面某一行起沿 x 方向 s 个行间距处、向上方原子面走 t 比例处。

## 参数 { #parameters }

`insert_dislocation(system, burgers, *, line=2, normal=1, center=None, poisson=1/3, elastic=None, orientation=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `burgers` | (3,) float64 | | Å | 位错分析沿 +`line` 方向所得的 Burgers 矢量，位于切割面内：沿 `line` 的部分为螺型分量，其余为刃型分量 |
| `line` | int32 或 str | `"z"` | | 沿位错线的笛卡尔轴 |
| `normal` | int32 或 str | `"y"` | | 垂直于切割面的笛卡尔轴，须不同于 `line` |
| `center` | (3,) float64 | 盒子中心 | Å | 位错线上的一点 |
| `poisson` | float64 | 1/3 | | Poisson 比，用于各向同性弹性中的刃型部分 |
| `elastic` | (3,) 或 (6, 6) float64 | `None` | 任意 | (C11, C12, C44) 或弹性常数的 Voigt 矩阵，在立方晶胞坐标轴下：各向异性弹性 |
| `orientation` | 三个方向 | 立方轴 | | 沿 x、y、z 的晶向，与 `elastic` 配合使用 |

`dislocation_cylinder(dislocation, a, elastic, radius, *, elements="X", length=1, fixed=6.0, dissociation=0.0, displaced=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `dislocation` | str 或 `Dislocation` | | | `DISLOCATIONS` 中的名称或自定义位错 |
| `a` | float64 | | Å | 晶格常数 |
| `elastic` | (3,) 或 (6, 6) float64 | | 任意 | (C11, C12, C44) 或 Voigt 矩阵，在立方晶胞坐标轴下 |
| `radius` | float64 | | Å | 圆柱半径 |
| `elements` | str 或序列 | `"X"` | | 同 `build_crystal` |
| `length` | int32 | 1 | | 沿位错线的晶体周期数 |
| `fixed` | float64 | 6 | Å | 保持静止的外壳厚度，最好不小于势函数截断半径 |
| `dissociation` | float64 | 0 | Å | fcc 或金刚石位错的 Shockley 分位错间距，取整到整数个原子行；0 表示全位错 |
| `displaced` | bool | `True` | | `False` 时原子相同、顺序相同，但位于完美晶体中的位置：即[位错芯分析](../../analysis/dislocation-cores.md)的参考构型 |

`dislocation_quadrupole(dislocation, a, elastic, repeat, *, elements="X", dissociation=0.0, displaced=True)` 接受相同的 `dislocation`、`a`、`elastic`、`elements`、`dissociation` 和 `displaced`（`False` 时其盒子也不倾斜），以及 `repeat`，即取向晶体沿 x、y、z 的周期数，x 和 y 方向至少为 2；只支持全位错，不支持分位错。

`edge_dislocation(cell, repeat)` 接受一个沿 x 的周期等于 Burgers 矢量的正交周期 `cell`，以及 `repeat` = (nx, ny, nz)：沿 x 在线以下 nx + 1 个周期、线以上 nx 个，沿 y 为 ny、沿 z 为 nz，且至少为 2。

## 结果 { #results }

`insert_dislocation` 返回盒子不变、发生了位移的同一批原子。若盒子在垂直于位错线的方向上是周期的，这些位移与周期性不相容：切割面延伸到盒子的一个面，晶体在那里不再连续。

`dislocation_cylinder` 返回沿 z 方向的圆柱，位错线位于 x 和 y 的中间，盒子只沿 z 周期，带有 `movable` 列 (N, 3)，固定外壳的原子为 False，`minimize` 使它们保持不动。`dislocation_quadrupole` 返回一个完全周期的晶体，在 x、y 各四分之一处有一个位错，在沿两个方向各偏移半个盒子处有一个反号位错，因此每个位错周围有四个异号位错；其盒子按偶极子的塑性应变倾斜，有刃型分量时还要移去两滑移面之间的一片原子，见下面的定义。

`edge_dislocation` 返回下方晶体压缩、上方晶体拉伸，沿 x 变为 nx + 1/2 个周期，盒子沿 x 和 y 周期、沿 z 非周期；位错线位于两者之间、x 的中间。用势函数弛豫后位错形成其芯；在 fcc 金属中分解为层错带两侧的两个 Shockley 分位错。

## 错误 { #errors }

`insert_dislocation` 在下列情况下抛出 `InvalidParameter`：位错线与法向取同一轴；Burgers 矢量不在切割面内或分量数不是三个；Poisson 比超出 (−1, 0.5)；弹性常数的形状不是 (3,) 或 (6, 6)，或不是对称正定的；取向不是三个正交方向；轴未知；或有原子位于位错线上。`edge_dislocation` 在晶胞非正交、非周期，或 `repeat` 过小时抛出。`Dislocation` 在结构不是立方、取向不是正交右手系，以及 Burgers 矢量为零或不在滑移面内时抛出；`dislocation_cylinder` 和 `dislocation_quadrupole` 在名称未知、半径不为正、`fixed` 或 `dissociation` 为负、`length` 不是正整数、`repeat` 沿 x 或 y 小于 2、在四极子中放分位错，以及对分位错、对非 fcc 和金刚石的位错、对不在 {111} 面上或不由两个 Shockley 分位错组成的位错给出分解时抛出。

## 定义 { #definition }

沿 +`line` 的位错的 Burgers 矢量 $\mathbf b$ 是[位错分析](../../analysis/dislocations.md)所得的那个，与 OVITO 的相同：它与 Hirth 和 Lothe（FS/RH）约定的矢量方向相反，后者的位移对应这里的 $-\mathbf b$。取 $x_1$ 沿 Burgers 矢量的刃型部分 $b_e$、$x_2$ 沿 `normal`、$x_3$ 沿 `line`，自 `center` 量起，螺型部分 $b_s$ 使原子沿位错线位移，刃型部分使原子在垂直于线的方向位移，与各向同性弹性中一样：

$$
u_3 = -\frac{b_s}{2\pi} \operatorname{atan2}(x_2, x_1),
$$

$$
u_1 = -\frac{b_e}{2\pi}\left[\arctan\frac{x_2}{x_1} + \frac{x_1 x_2}{2(1-\nu)(x_1^2 + x_2^2)}\right],
\qquad
u_2 = \frac{b_e}{2\pi}\left[\frac{1-2\nu}{4(1-\nu)} \ln(x_1^2 + x_2^2) + \frac{x_1^2 - x_2^2}{4(1-\nu)(x_1^2+x_2^2)}\right],
$$

其中 $u_1$、$u_2$、$u_3$ 是沿 $x_1$、$x_2$、$x_3$ 的位移，$\nu$ 为 Poisson 比：绕位错线逆时针沿原子走一个回路，把各步按完美晶体中的对应矢量相加，得到 $\mathbf b$。螺型部分的切割面是半平面 $x_1 < 0$；刃型部分的切割面是半平面 $x_1 > 0$，在那里平面以下的原子先沿 $x_1$ 移动 $|b_e|/2$，平面以上的原子在位移之后回移 $|b_e|/2$，做法同 atomsk 的 `-dislocation ... edge`。

在各向异性弹性中，以 $C_{ijkl}$ 表示位错坐标轴 $x_1$、$x_2$、$x_3$ 下的弹性常数，位移为 Stroh 的解：

$$
\mathbf u = -\frac{1}{\pi} \operatorname{Im} \sum_{\alpha=1}^{3}
\mathbf a_\alpha \ln(x_1 + p_\alpha x_2)\, \mathbf l_\alpha \cdot \mathbf b ,
$$

其中 $\mathbf u$ 是位移，$\operatorname{Im}$ 为虚部，$\alpha = 1, 2, 3$ 编号 $\det[Q + p(R + R^\mathsf T) + p^2 T] = 0$ 的虚部为正的根 $p_\alpha$，$3 \times 3$ 矩阵为 $Q_{ik} = C_{i1k1}$、$R_{ik} = C_{i1k2}$、$T_{ik} = C_{i2k2}$，$(\mathbf a_\alpha, \mathbf l_\alpha)$ 是 Stroh 六阶本征问题的本征矢量，即每个根的位移部分和面力部分，归一化为 $2\, \mathbf a_\alpha \cdot \mathbf l_\alpha = 1$。螺型和刃型各部分的切割面都是半平面 $x_1 < 0$；自下而上穿过它时，位移减少 $\mathbf b$。当位错线沿 z、切割面法向为 y 时，这些就是 atomsk 带弹性张量时对 $-\mathbf b$ 给出的位移。当这些根彼此接近到 $10^{-4}$ 以内时，就实际效果而言晶体关于位错线是各向同性的，改用上面的各向同性位移，Poisson 比取 Voigt 平均值。

在上述模型中，位错在其 {111} 滑移面上分解为 Shockley 分位错 $\mathbf b = \mathbf b_1 + \mathbf b_2$，$\mathbf b_2$ 在 +x 一侧；它们的切割使二者之间面以上的晶体移动 $-\mathbf b_2$，该位移必须形成本征层错，即等于指向上方某个最近邻的矢量在该面上的投影。每条位错线位于两个原子面之间、沿 x 的原子行之间，位移按完美晶体中的位置取值。

在四极子中，切割面从第一个位错沿其滑移面延伸到一半处，再穿过两滑移面之间的原子面，然后沿第二个位错的滑移面到达它。穿过原子面时，刃型分量 $b_x$ 会打开间隙或使原子拥挤；第二个位错取在第一个的上方或下方，使该刃型分量造成原子拥挤（而不是张开缝隙），并移去切割面旁宽度为 $|b_x|$ 的一片原子。偶极子及其两个方向上各 10 个周期以内的镜像的位移相加；该和只在相差一个线性项的意义上是周期的，这一项这样确定：位移从一个周期镜像到下一个改变 $\Delta_k$，盒子矢量 $\mathbf c_k$（$k = 1, 2$）变为 $\mathbf c_k + \Delta_k$：

$$
\Delta_k = -\frac{1}{L_x L_y} \sum_{\text{cuts}} \mathbf b_s
\,(\hat{\mathbf z} \times \mathbf d_s) \cdot \mathbf c_k ,
$$

其中 $L_x$ 和 $L_y$ 是盒子沿 x 和 y 的长度，$\hat{\mathbf z}$ 是沿位错线的单位矢量，$\mathbf d_s$ 是切割面的每一段，$\mathbf b_s$ 是它之前各位错线 Burgers 矢量之和的相反数：即偶极子的塑性应变，它使晶体中不留平均应力。

!!! quote "请引用"
    [Hirth and Lothe (1982)](../../reference/references.md#hirth1982)；使用弹性常数时引用 [Stroh (1958)](../../reference/references.md#stroh1958)；四极子引用 [Bulatov and Cai (2006)](../../reference/references.md#bulatov2006)。

## 另见 { #see-also }

- [位错芯](../../analysis/dislocation-cores.md)：这些模型的差分位移、Nye 张量和错排量。
- atomsk 的 [`-dislocation`](https://atomsk.univ-lille.fr/doc/en/option_disloc.html)，对于相反的 Burgers 矢量，它的各向同性螺位错和刃位错，以及位错线沿 z、切割面法向为 y 且给弹性张量的位错，`insert_dislocation` 在舍入误差内给出相同结果：atomsk 遵循 Hirth 和 Lothe 的约定。
- [matscipy](https://github.com/libAtoms/matscipy)，其位错模块构建同样的模型。
- [表面与滑移系](slip-systems.md)给出这些位错的滑移系，[缺陷能量](../../properties/defect-energies.md)给出它们的层错。

<!-- translated from e7fd80925f65 -->
