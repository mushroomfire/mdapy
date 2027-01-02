# 位错环、空洞与析出相

金属受到辐照或经过时效以后，内部会出现许多小缺陷：位错环、空洞、气泡、层错四面体和析出相。MDAPY 用三个函数把它们放进晶体：

- **`insert_dislocation_loop`** 构建平面位错环，Burgers 矢量和形状都可以任选。它添加或删去环内的原子，并按位错环的弹性场移动其余原子。
- **`insert_stacking_fault_tetrahedron`** 在 fcc 晶体中构建层错四面体。
- **`insert_particle`** 把另一种晶体的一块放进来，取代原处的原子。

空洞和共格析出相[不需要专门的函数](#voids-bubbles-and-precipitates)。

这些函数只搭建几何构型，不用势函数。开始模拟之前，先做能量最小化。

```python
import numpy as np
from mdapy.build import (
    build_crystal,
    insert_dislocation_loop,
    insert_stacking_fault_tetrahedron,
)

a_fe, a_cu = 2.866, 3.615
iron = build_crystal("bcc", a_fe, elements="Fe", repeat=(24, 24, 24))
copper = build_crystal("fcc", a_cu, elements="Cu", repeat=(18, 18, 18))

# 铁中的间隙原子环 1/2 [111]，半径 20 Å
b = a_fe / 2 * np.array([1, 1, 1])
loop = insert_dislocation_loop(iron, b, [1, 1, 1], 20.0)
len(loop) - len(iron)  # 261 个间隙原子

# Burgers 矢量反号时删去原子，得到空位环
vacancies = insert_dislocation_loop(iron, -b, [1, 1, 1], 20.0)
len(vacancies) - len(iron)  # -261

# 铜中的六边形 Frank 环，各边沿 <110>
frank = insert_dislocation_loop(
    copper, a_cu / 3 * np.array([1, 1, 1]), [1, 1, 1], 20.0, sides=6, edge=[1, -1, 0]
)

# 由三角形空位片形成的四面体，三角形每边 14 个原子
tetrahedron = insert_stacking_fault_tetrahedron(copper, 14)
len(copper) - len(tetrahedron)  # 105 个空位
```

用[位错分析](../../analysis/dislocations.md)可以找出这些晶体中的位错线：

```python
from mdapy.analysis import DislocationAnalysis
from mdapy.visualization import render, write_png

pictures = []
for system, crystal in ((loop, "bcc"), (frank, "fcc"), (tetrahedron, "fcc")):
    found = DislocationAnalysis(crystal).compute(system)
    defect = found.structure != found.names.index(crystal)
    legend = {
        found.names[k]: found.colors[k] for k in np.unique(found.structure[defect])
    }
    for family in {line.family for line in found.lines}:
        legend[family] = DislocationAnalysis.FAMILY_COLORS[crystal][family]
    pictures.append(
        render(
            system,
            atoms=defect,
            color=found,
            radius=0.6,
            dislocations=found,
            legend=legend,
            box=False,
            width=500,
            height=500,
        )
    )
write_png("images/loops.png", np.hstack(pictures))
```

![两个位错环和一个层错四面体](images/loops.png)

*刚构建好的晶体，沿 [111] 方向看，没有画出完美晶体的原子。左：铁中的间隙原子环，是一条闭合的位错线（蓝色），Burgers 矢量为 1/2⟨111⟩。中：铜中的 Frank 环（浅蓝色线），多出的一层原子夹在两层 hcp 原子（红色）之间。右：层错四面体，四个面都是层错（红色），六条棱上各有一条压杆位错（stair-rod，品红色）。*

周期性盒子的大小和形状保持不变，所以晶体内有应力，要连盒子一起弛豫才能消除：

```python
from mdapy.calculators import EAM
from mdapy.simulation import minimize

relaxed = minimize(loop, EAM.zhou(["Fe"]), cell="full", max_force=0.01).system
```

较小的空位环在能量最小化时可能改变形状。例如，铜中的空位型 Frank 环会变成层错四面体。

## 常见的位错环 { #common-loops }

Burgers 矢量以 Å 为单位。两个矢量都用盒子的坐标轴表示，因此下表适用于晶轴与盒子坐标轴一致的晶体。表中的符号对应间隙原子环。

| 晶体 | 位错环 | `burgers` | `normal` | 多边形各边的方向和边数 |
|---|---|---|---|---|
| bcc | 1/2⟨111⟩ | `a / 2 * [1, 1, 1]` | `[1, 1, 1]` | ⟨112⟩，六边 |
| bcc | ⟨100⟩ | `a * [1, 0, 0]` | `[1, 0, 0]` | ⟨100⟩ 或 ⟨110⟩，四边 |
| fcc | Frank 环，1/3⟨111⟩ | `a / 3 * [1, 1, 1]` | `[1, 1, 1]` | ⟨110⟩，六边 |
| fcc | 全位错环，1/2⟨110⟩ | `a / 2 * [1, 1, 0]` | `[1, 1, 0]` 或 `[1, 1, 1]` | |
| hcp | 基面，1/2⟨0001⟩ | `[0, 0, c / 2]` | `[0, 0, 1]` | |
| hcp | 基面，1/6⟨20-23⟩ | `[a / 3**0.5, 0, c / 2]` | `[0, 0, 1]` | |
| hcp | 基面，⟨0001⟩ | `[0, 0, c]` | `[0, 0, 1]` | |
| hcp | 棱柱面，1/3⟨11-20⟩ | `[0, a, 0]` | `[0, 1, 0]` | |

hcp 各行所用的晶体，x 沿 [10-10]，y 沿 [-12-10]，z 沿 [0001]，也就是在 [`build_crystal`](crystals.md) 中取 `orientation=[(1, 0, -1, 0), (-1, 2, -1, 0), (0, 0, 0, 1)]`。

对于基面上的 1/2⟨0001⟩ 环，hcp 多出或缺少一层原子后，会有两层同类原子面直接相对。因此 MDAPY 把环内的一层原子移到第三种位置上，间隙原子环和空位环的堆垛都变成 ABAB**C**ABAB。1/6⟨20-23⟩ 环不需要移动这一层，因为它的剪切已经把两层同类原子面错开了。

## 空洞、气泡与析出相 { #voids-bubbles-and-precipitates }

空洞用一个掩码就能得到。共格析出相只改变元素，同样用掩码。要构建气泡，就从氦晶体的中间取出所需数目的原子，放进空洞。析出相的晶格或取向与基体不同时，也用 `insert_particle` 放进去：

```python
from mdapy.build import insert_particle, substitute

middle = iron.box.matrix.sum(axis=0) / 2
distance = np.linalg.norm(iron["positions"] - middle, axis=1)
void = iron.filter(distance > 12)
coherent = substitute(iron, "Cr", atoms=distance < 12)

# 氦泡，每个空位对应一个氦原子
helium = build_crystal("fcc", 3.3, elements="He", repeat=(10, 10, 10))
away = np.linalg.norm(helium["positions"] - helium.box.matrix.sum(axis=0) / 2, axis=1)
count = len(iron) - len(void)  # 609
gas = helium.gather(np.argsort(away)[:count])
bubble = insert_particle(void, gas, min_distance=1.5)

# 铁中的 fcc 铜，(111) 平行于 (110)，[1-10] 平行于 [1-11]
matrix = build_crystal(
    "bcc",
    a_fe,
    elements="Fe",
    orientation=[(1, -1, 1), (1, -1, -2), (1, 1, 0)],
    repeat=(24, 9, 15),
)
block = build_crystal(
    "fcc",
    a_cu,
    elements="Cu",
    orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    repeat=(16, 10, 7),
)
away = np.linalg.norm(block["positions"] - block.box.matrix.sum(axis=0) / 2, axis=1)
precipitate = insert_particle(matrix, block.filter(away < 18))
```

氦的晶格常数决定它的密度。选取晶格常数时，要让气体填满空洞，又不碰到空洞的壁。这个例子中，氦原子和铁原子最近相距 1.6 Å。

```python
from mdapy.identify import CommonNeighborAnalysis

cna = CommonNeighborAnalysis()
pictures = []
for system, color in ((void, cna), (bubble, None), (precipitate, cna)):
    back = system["positions.y"] > system.box.matrix[1, 1] / 2
    pictures.append(
        render(
            system,
            atoms=back,
            color=None if color is None else color.compute(system),
            view="front",
            legend=True,
            width=500,
            height=500,
        )
    )
write_png("images/particles.png", np.hstack(pictures))
```

![铁中的空洞、氦泡和铜析出相](images/particles.png)

*三块铁晶体，从中间剖开。左：半径 12 Å 的空洞。中：同一个空洞，填满了氦。右：bcc 铁（琥珀色）中的 fcc 铜颗粒（蓝色）。空洞壁上和界面上的原子（白色）不属于两种晶体中的任何一种。*

带小平面的空洞或颗粒，每个小平面对应一个条件，例如 `(x @ facets.T < 15).all(axis=1)`，其中 `x` 是相对中心的位置，`facets` 是各个小平面的单位法向，形状为 (M, 3)。

## 参数 { #parameters }

`insert_dislocation_loop(system, burgers, normal, radius=None, *, sides=None, edge=None, corners=None, center=None, poisson=1/3)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体 |
| `burgers` | (3,) float64 | | Å | Burgers 矢量：`normal` 所指一侧的晶体相对另一侧移动的矢量 |
| `normal` | (3,) float64 | | | 环面的法向，长度任意 |
| `radius` | float64 | | Å | 圆的半径，或多边形中心到顶点的距离 |
| `sides` | int32 | `None` | | 正多边形的边数；默认为圆 |
| `edge` | (3,) float64 | `None` | | 其中一条边的方向；给出 `sides` 时必须给出 |
| `corners` | (M, 3) float64 | `None` | Å | 任意平面多边形的顶点，按顺序排列，用来代替 `radius` 和 `center` |
| `center` | (3,) float64 | 盒子中心 | Å | 位错环的中心 |
| `poisson` | float64 | 1/3 | | 泊松比 |

`burgers` 沿 `normal` 的分量，其符号决定位错环的类型。分量为正时，环把晶体撑开，需要添加原子（间隙原子环）。分量为负时，删去原子（空位环）。`burgers` 在环面内时，原子数不变（滑移位错环）。

`insert_stacking_fault_tetrahedron(system, size, *, normal=None, center=None, poisson=1/3)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 任意取向的 fcc 晶体，中心附近必须完美 |
| `size` | int32 | | | 三角形空位片每边的原子数，至少为 2；共删去 `size * (size + 1) / 2` 个原子 |
| `normal` | (3,) float64 | 最接近 z 的 ⟨111⟩ 方向 | | 从底面指向顶点的方向，必须是晶体的 ⟨111⟩ 方向 |
| `center` | (3,) float64 | 盒子中心 | Å | 四面体的中心，会移到晶格允许的最近位置 |
| `poisson` | float64 | 1/3 | | 泊松比 |

`insert_particle(system, particle, center=None, *, min_distance=2.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 颗粒周围的晶体 |
| `particle` | `System` | | | 颗粒的原子，要完整的一块，并已转到所需的取向；它的盒子不起作用 |
| `center` | (3,) float64 | 盒子中心 | Å | 颗粒原子的平均位置所放的点 |
| `min_distance` | float64 | 2 | Å | `system` 中与颗粒任一原子的距离小于此值的原子会被删去 |

## 结果 { #results }

每个函数都返回一个新的 [`System`](../system.md)，盒子不变。

- **位错环。** 原有原子的顺序不变，添加的原子排在最后。添加的原子是环旁边原子的副本，元素和其他列与之相同，`id` 是新的。添加或删去的原子数等于轮廓内的格点数。环的面积为 $A$、每个原子的体积为 $\Omega$ 时，原子数约为 $A\,|\mathbf b \cdot \mathbf n| / \Omega$。环面会移到最近的宽间隙的正中，也就是两层原子面之间。
- **四面体。** 剩下的原子顺序不变。棱长约为最近邻距离的 `size` 倍。
- **颗粒。** 先是 `system` 中剩下的原子，然后是颗粒的原子，按 [`combine`](combine.md) 的方式合并。两种晶体的原子都不移动。`system` 中位于颗粒表面以内的原子全部删去。即使颗粒自身的原子之间还容得下它们，例如金刚石结构，也会删去。

弹性理论在位错线附近不成立，可能让一些原子靠得很近。MDAPY 把这里的原子推开，使间距至少达到最近邻距离的 0.8 倍。

一百万个原子在笔记本电脑上约需一秒。

## 错误 { #errors }

遇到下面的情况，这些函数会抛出 `InvalidParameter`：

- 缺陷比周期性盒子还大，会碰到自己的周期镜像；
- Burgers 矢量使这个晶体的原子彼此重叠，例如符号、单位或取向有误；
- 环内没有可添加或删去的原子，或者环的中心处没有晶体；
- 同时给出了 `corners` 和半径（或中心），或者给出了 `sides` 却没有给出 `edge`；
- `edge` 或 `corners` 不在环面内；
- 四面体中心处的晶体不是 fcc，或者四面体超出了晶体的范围；
- 颗粒没有原子，或者某个数值超出了允许范围。

## 定义 { #definition }

**弹性场。** 无限大各向同性晶体中，闭合位错环的位移由 Burgers 公式描述。对于多边形，它有解析形式，是对各顶点 $\mathbf x_k$ 的求和（[Barnett 1985](../../reference/references.md#barnett1985)；[Barnett 和 Balluffi 2007](../../reference/references.md#barnett2007)）：

$$
\mathbf u = \frac{\mathbf b\,\omega}{4\pi} + \frac{1}{8\pi(1-\nu)} \sum_k \left[
(1-2\nu)\,(\mathbf b \times \mathbf t_k) \ln\frac{R_k + R_{k+1} + L_k}{R_k + R_{k+1} - L_k}
- \frac{\mathbf b \cdot (\boldsymbol\lambda_k \times \boldsymbol\lambda_{k+1})}
{1 + \boldsymbol\lambda_k \cdot \boldsymbol\lambda_{k+1}}
(\boldsymbol\lambda_k + \boldsymbol\lambda_{k+1}) \right]
$$

其中 $R_k$ 和 $\boldsymbol\lambda_k$ 是从原子到顶点 $k$ 的距离和方向，$\mathbf t_k$ 和 $L_k$ 是从顶点 $k$ 到下一个顶点的边的方向和长度，各顶点绕法向逆时针排列。$\omega$ 是从原子处看多边形所张的立体角，在法向所指的一侧为正（[Van Oosterom 和 Strackee 1983](../../reference/references.md#vanoosterom1983)）。$\nu$ 是泊松比。穿过环面时，$\omega$ 跃变 $4\pi$，$\mathbf u$ 跃变 $\mathbf b$。圆用面积相等的 64 边形代替。

**周期性盒子。** MDAPY 把各周期镜像的场相加，沿每个周期方向至少加到盒子最长周期的两倍处。距离超过四倍环半径的镜像按无穷小的位错环计算。这样求和后还差一个线性项才是周期性的。MDAPY 在盒子相对的面之间测出这个线性项，再把它减去。因此盒子保持不变，晶体带有平均弹性应变

$$
\bar\varepsilon_{ij} = -\frac{A}{2V}\,(b_i n_j + b_j n_i) ,
$$

其中 $V$ 是盒子的体积。弛豫盒子可以消除这个应变。没有周期边界时，位移就是无限大晶体中的位移，不含表面的镜像力。

**Burgers 矢量的符号。** 位错线绕 `normal` 逆时针时，位错分析得到的矢量就是 `burgers`；顺时针时，得到相反的矢量。

**四面体。** [Silcox 和 Hirsch (1959)](../../reference/references.md#silcox1959) 这样解释层错四面体：三角形的空位型 Frank 环分解出不全位错，这些不全位错沿另外三个 {111} 面向上滑移。MDAPY 把四个面的场相加：底面是 1/3⟨111⟩ 环，其余三个面各是一个 1/6⟨112⟩ 环。两个面相交处，它们的 Burgers 矢量合成压杆位错 1/6⟨110⟩。

## 另见 { #see-also }

- 晶体中的其他缺陷见[点缺陷、层错与表面](defects.md)和[位错](dislocations.md)。
- [衍射衬度](../../analysis/diffraction-contrast.md)介绍位错环在电子显微镜下是什么样子。
- [团簇动力学](../../simulation/cluster-dynamics.md)计算辐照过程中有多少位错环和空洞生长。
- 对于正方形的滑移位错环，atomsk 的 [`-dislocation loop`](https://atomsk.univ-lille.fr/doc/en/option_disloc.html) 得到的位移与这里相同，只差舍入误差。

<!-- translated from 7e70370d51db -->
