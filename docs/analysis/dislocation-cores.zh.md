# 位错芯 { #dislocation-cores }

`DifferentialDisplacement`、`NyeTensor` 和 `disregistry` 显示直位错的芯：它周围的原子列彼此如何相对移动，Burgers 矢量位于何处，滑移在滑移面上如何展开。体系中的位错位于何处，由[位错分析](dislocations.md)给出。

```python
import numpy as np
from mdapy.analysis import DifferentialDisplacement, NyeTensor, disregistry
from mdapy.build import build_crystal, dislocation_cylinder
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import plot, render


def screw(element, a, elastic):
    """The relaxed core of a 1/2<111> screw dislocation, and its map."""
    model = ("bcc screw", a, elastic, 35.0)
    core = dislocation_cylinder(*model, elements=element)
    perfect = dislocation_cylinder(*model, elements=element, displaced=False)
    # 随机轻微移动原子，否则高对称的位错芯会保持构建时的样子
    kick = np.random.default_rng(1).normal(0, 0.05, (len(core), 3)) * core["movable"]
    core = core.with_columns(positions=core["positions"] + kick)
    core = minimize(core, EAM.zhou([element]), max_force=1e-3).system
    burgers = [0, 0, -a * np.sqrt(3) / 2]
    result = DifferentialDisplacement(perfect, burgers, cutoff=1.2 * a).compute(core)
    return perfect, result


iron = screw("Fe", 2.866, (229.6, 135.5, 116.7))
tungsten = screw("W", 3.165, (522.0, 204.0, 161.0))
iron[1].screw  # Å，每对原子列一个值
np.abs(iron[1].screw).max() / (2.866 * np.sqrt(3) / 2)  # 0.333，b 的三分之一

with plot.style():
    fig, axes = plot.figure("double", ncols=2)
    for ax, (perfect, result), title in zip(axes, (iron, tungsten), ("Fe", "W")):
        plot.differential_displacement(result, ax=ax)
        x, y, _ = perfect.box.origin + perfect.box.matrix.sum(axis=0) / 2
        ax.set(xlim=(x - 9, x + 9), ylim=(y - 7, y + 7), title=title)
    plot.save(fig, "images/differential-displacements", formats=("png",))
```

![螺位错的微分位移](images/differential-displacements.png)

*1/2⟨111⟩ 螺位错的芯，沿位错线方向观察，使用 Zhou 等人的势函数。每个箭头是两列原子之间沿位错线的位移，当它等于 Burgers 矢量的三分之一时正好连接两列；任一闭合路径上的箭头之和为 0，若路径包含位错线则为 Burgers 矢量。左：铁的紧凑芯，六个方向相同。右：该势函数给出钨的简并芯，向三个分支展开，与 [Cereceda et al. (2013)](../reference/references.md#cereceda2013) 的发现一致；他们的密度泛函理论参照给出紧凑芯。*

镍的刃位错（它分解为两个不全位错）的 Nye 张量和错排量：

```python
a, elastic = 3.5197, (243.9, 145.8, 123.9)
model = ("fcc edge", a, elastic, 50.0)
options = {"elements": "Ni", "dissociation": 24.0}
core = dislocation_cylinder(*model, **options)
perfect = dislocation_cylinder(*model, **options, displaced=False)
core = minimize(core, EAM.zhou(["Ni"]), max_force=1e-3).system
burgers = np.array([-a / np.sqrt(2), 0, 0])

# 取向与晶体一致的一个单胞就足以作为完美晶体
cell = build_crystal("fcc", a, orientation=[(1, -1, 0), (1, 1, 1), (-1, -1, 2)])
nye = NyeTensor(cell, cutoff=0.85 * a).compute(core)
nye.tensor[:, 0, 2]  # 1/Å，位错线沿 z、Burgers 矢量沿 x 的分量
center = core.box.origin + core.box.matrix.sum(axis=0) / 2
nye.burgers(center, 30.0)  # Å，约 (-2.49, 0, 0)：整个位错
nye.burgers(center + [12.5, 0, 0], 8.0)  # Å，约 (-1.19, 0, -0.71)：一个不全位错

slip = disregistry(core, perfect, burgers)
slip.width  # Å，约 25：两个不全位错之间的距离

near = np.linalg.norm((core["positions"] - center)[:, :2] / [1, 0.6], axis=1) < 26
render(core, "images/nye-tensor.png", atoms=near, color=nye.tensor[:, 0, 2],
       colormap="coolwarm", value_range=(-0.06, 0.06), view="top", box=False,
       width=780, height=460, legend="Nye tensor, xz (1/Å)")  # fmt: skip
with plot.style():
    fig, ax = plot.figure("single")
    plot.disregistry(slip, ax=ax)
    plot.save(fig, "images/disregistry", formats=("png",))
```

![分解刃位错的 Nye 张量](images/nye-tensor.png)

*Burgers 矢量沿 x、位错线沿 z 的 Nye 张量分量：两个不全位错（蓝色）携带它，两者之间的层错几乎没有。*

![分解刃位错的错排量](images/disregistry.png)

*跨过滑移面的滑移除以 Burgers 矢量：它在每个不全位错处增加一半，沿层错保持在一半附近。*

## 参数 { #parameters }

`DifferentialDisplacement(reference, burgers, cutoff, *, line="z")`，`compute(system)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `reference` | `System` | | | 与各体系原子相同的完美晶体，两者都有 `id` 时按它匹配，否则按相同顺序匹配；[`dislocation_cylinder` 和 `dislocation_quadrupole`](../structures/build/dislocations.md) 在 `displaced=False` 时给出它，对 `insert_dislocation` 则是传给它的体系 |
| `burgers` | (3,) float64 | | Å | Burgers 矢量；位移会减去它的整数倍 |
| `cutoff` | float64 | | Å | 参考结构中比它近的原子互为近邻 |
| `line` | int32 or str | `"z"` | | 沿位错线的笛卡尔轴 |

`NyeTensor(perfect, cutoff)`，`compute(system, *, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `perfect` | `System` | | | 完美晶体，取向与各体系的晶体一致、晶格常数相同；一个单胞就够了，其原子不必与各体系的原子匹配 |
| `cutoff` | float64 | | Å | 此半径内的近邻与完美晶体匹配；取在完美晶体的两个近邻壳层之间 |

| 晶体 | `cutoff` | 近邻数 |
|---|---|---|
| fcc | 0.85 a | 12 |
| bcc | 1.2 a | 8 + 6 |
| hcp | 1.2 a | 12 |
| diamond | 0.77 a | 4 + 12 |
| hexagonal diamond | 1.09 a | 4 + 12 + 1 |

其他任何晶体，只要截断半径取在两个壳层之间即可。壳层不要比上表更多：更远的近邻跨过层错后匹配不好，会给层错带来虚假应变。

`disregistry(system, reference, burgers, *, line="z", normal="y", height=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 一个位错周围的原子，未卷回盒内：`minimize` 保持它们如此 |
| `reference`, `burgers`, `line` | | | | 同 `DifferentialDisplacement`；Burgers 矢量是位错分析沿 +`line` 找到的那个 |
| `normal` | int32 or str | `"y"` | | 垂直于滑移面的笛卡尔轴 |
| `height` | float64 | 盒子中部 | Å | 取参考结构中沿 `normal` 在此位置上下最近的原子面；它用来在金刚石的 glide 组与 shuffle 组之间选择 |

## 结果 { #results }

返回 `DifferentialDisplacementResult`，每对相邻原子列一行：

| 属性 | 类型 | 含义 |
|---|---|---|
| `start`, `end` | (P, 3) float64 | 参考结构中每列上一个原子的位置（Å） |
| `displacement` | (P, 3) float64 | `end` 处的原子列相对 `start` 处的原子列移动了多少（Å），对同一位置的原子对取平均 |
| `screw` | (P,) float64 | 其沿位错线的分量（Å） |
| `edge` | (P,) float64 | 其沿 Burgers 矢量刃分量的分量（Å）；纯螺位错时沿垂直于位错线的第一个轴（位错线沿 z 时为 x） |
| `burgers`, `line` | (3,) float64, int32 | 给定的 Burgers 矢量和位错线的轴 |
| `spacing` | float64 | 一列中原子之间的距离（Å） |

返回 `NyeTensorResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `tensor` | (N, 3, 3) float64 | 每个原子的 Nye 张量（1/Å），分量 [i, j] 是位错线沿 j、Burgers 矢量沿 i；近邻无法确定时（如孤立原子）为 NaN；对应的列为 `nye_tensor` |
| `correspondence` | (N, 3, 3) float64 | 把指向近邻的矢量变为完美晶体对应矢量的矩阵，即弹性变形梯度的逆 |
| `matched` | (N,) int32 | 匹配上的近邻数；对应的列为 `nye_matched` |
| `burgers(center, radius, *, line="z")` | (3,) float64 | 穿过以 `center` 为圆心、垂直于 `line` 的圆的位错的 Burgers 矢量（Å），符号与位错分析一致 |

Burgers 矢量要用 `burgers` 取得，不要对原子上的张量求和：张量描绘的是位错芯，那里的晶体逐个原子地变化，对它求和与 Burgers 矢量之差在上述模型的芯中可达 16 %。这个圆只需要它所经过的晶体。在 `DISLOCATIONS` 的弹性场中，它在距位错线 12 Å 处给出的 Burgers 矢量误差在 1.5 % 以内；它可以穿过层错，但不能穿过位错芯。

热运动在张量中几乎不显现：300 K 下铜和钨晶体中其分量的离散为 0.001 和 0.0002 1/Å，最大 0.01，而位错芯中为 0.05 到 0.2；在这些晶体中半径 8 到 16 Å 的圆，即使没有位错也会给出至多 2 % 的 Burgers 矢量。

返回 `DisregistryResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `x` | (M,) float64 | 位错线横向各原子行的位置（Å），沿 `normal` × `line` |
| `disregistry` | (M, 3) float64 | 上方原子面相对下方原子面的位移（Å），从约 0 到约一个 Burgers 矢量 |
| `burgers` | (3,) float64 | 给定的 Burgers 矢量 |
| `width` | float64 | 达到 Burgers 矢量四分之一和四分之三处之间的距离（Å）：紧凑芯时为半宽的两倍，分解芯时为两个不全位错的间距 |

[`plot.differential_displacement` 和 `plot.disregistry`](visualization/plots.md) 可绘制它们。

## 错误 { #errors }

Burgers 矢量为零或不是三个数、轴未知、原子数与参考结构不同时，`DifferentialDisplacement` 和 `disregistry` 抛出 `InvalidParameter`；截断半径连接不上任何两列时前者抛出该异常，`normal` 沿位错线、`height` 某一侧没有原子面，以及错排量跨过晶体的增量小于半个或大于一个半 Burgers 矢量时后者抛出该异常：没有位错、Burgers 矢量符号错误，或同两个原子面之间另有一个符号相反的位错（如偶极子或四极子中）。后者还拒绝卷回盒内的原子，依据是同一面内相邻原子行相对移开超过四分之三个 Burgers 矢量。参考结构中没有某原子的 `id` 时抛出 `MissingProperty`。

截断半径不为正或不含近邻、`perfect` 的原子有超过 64 种不同的局部环境时，`NyeTensor` 抛出 `InvalidParameter`；当圆超出晶体或超出周期盒子的一半，或经过没有对应矩阵的原子时，`burgers` 抛出该异常。

## 定义 { #definition }

**微分位移。** 参考结构中位于 $\mathbf X$、体系中位于 $\mathbf x$ 的两个近邻 $i$、$j$，

$$
\mathbf d_{ij} = (\mathbf x_j - \mathbf x_i) - (\mathbf X_j - \mathbf X_i) - n \mathbf b ,
$$

每一项都用各自盒子中该原子对的周期镜像，$\mathbf b$ 为 Burgers 矢量，$n$ 是减去之前最接近 $\mathbf d_{ij} \cdot \mathbf b / b^2$ 的整数。

**Nye 张量。** 原子位于矢量 $\mathbf q$ 处的近邻，与完美晶体中某个位点方向相同的矢量 $\mathbf p$ 相匹配，夹角须在两个 $\mathbf p$ 之间最小夹角的 0.45 倍以内（fcc 中为 27°）。在自身拥有近邻集合的位点中（hcp 和金刚石中有两个），原子取匹配近邻最多、其次最接近的那个。对应矩阵 $H$ 使 $\sum |\mathbf p - H \mathbf q|^2$ 最小，其导数 $\partial_k H$ 以同样方式由该原子与各近邻的 $H$ 之差求得。Nye 张量是其各行的旋度，

$$
\alpha_{ij} = \sum_{kl} \epsilon_{jkl}\, \partial_k H_{il} ,
$$

其中 $\epsilon$ 为置换符号：在完美或均匀应变的晶体中为零。由 Stokes 定理，它在垂直于 $j$ 的面积上的积分等于 $H$ 沿其边界的积分，

$$
b_i = \oint \sum_l H_{il}\, dx_l ,
$$

`burgers` 绕 +`line` 逆时针取此积分，每个点处的 $H$ 由最近的原子及其导数给出，并对沿位错线的八个高度取平均。用表中的近邻（六方金刚石不含最后一层）时，在所有近邻都匹配之处，$\tfrac12(I - H^T H)$ 即[弹性应变](elastic-strain.md)，两者之差为应变平方量级。

**错排量。** 滑移面上方原子面各原子行的平均位移减去下方原子面的，每一面在其原子行之间线性插值，再减去第一行处的整数个 Burgers 矢量。宽度从两端计起：Burgers 矢量落在有限晶体之外的尾部的部分，由两端平分。

## 另见 { #see-also }

- [位错](../structures/build/dislocations.md)：构建这些位错芯。
- [Peierls–Nabarro 模型](../properties/peierls-nabarro.md)：由广义层错能面和弹性常数给出错排量。
- [层错能](../properties/defect-energies.md)：决定不全位错的间距。
- [atomman](https://www.ctcms.nist.gov/potentials/atomman/)：它的 Nye 张量是这里的负转置：Burgers 矢量的符号不同，且以位错线作第一个指标。

!!! quote "请引用"
    微分位移引 [Vitek, Perrin and Bowen (1970)](../reference/references.md#vitek1970)，原子的 Nye 张量引 [Hartley and Mishin (2005)](../reference/references.md#hartley2005)。

<!-- translated from 45ef70fbc0f1 -->
