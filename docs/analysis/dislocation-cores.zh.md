# 位错芯 { #dislocation-cores }

本页介绍观察直位错的芯的三种方法：

- `DifferentialDisplacement` 显示位错线周围的原子列彼此错动了多少。
- `NyeTensor` 显示 Burgers 矢量分布在哪里。
- `disregistry` 显示滑移怎样在滑移面上展开。

如果要先找出体系中的位错，请使用[位错分析](dislocations.md)。

第一个例子弛豫铁和钨中的螺位错，并画出它们的微分位移：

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

*1/2⟨111⟩ 螺位错的芯，沿位错线观察，使用 Zhou 等人的势函数。每个箭头表示相邻的两列原子沿位错线彼此错动了多少。这个位移等于 Burgers 矢量的三分之一时，箭头正好从一列到达另一列。沿任一闭合路径，箭头之和为 0；如果路径包围位错线，则等于 Burgers 矢量。左：铁的紧凑芯，在六个方向上看起来相同。右：这个势函数给出的钨的简并芯，向三个方向伸展，与 [Cereceda 等 (2013)](../reference/references.md#cereceda2013) 的结果一致。他们用密度泛函理论所做的参考计算给出的是紧凑芯。*

第二个例子计算镍中一个刃位错的 Nye 张量和错排量，这个位错分解为两个不全位错：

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

![分解的刃位错的 Nye 张量](images/nye-tensor.png)

*Nye 张量中 Burgers 矢量沿 x、位错线沿 z 的分量。它集中在两个不全位错处（蓝色），它们之间的层错上几乎为零。*

![分解的刃位错的错排量](images/disregistry.png)

*滑移面两侧的滑移量除以 Burgers 矢量。它在每个不全位错处增加一半，沿层错保持在一半附近。*

## 参数 { #parameters }

### DifferentialDisplacement { #differentialdisplacement }

`DifferentialDisplacement(reference, burgers, cutoff, *, line="z")`，`compute(system)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `reference` | `System` | | | 完美晶体，与要分析的体系有相同的原子；两者都有 `id` 时按它对应，否则原子的顺序必须相同 |
| `burgers` | (3,) float64 | | Å | Burgers 矢量；位移中要减去它的整数倍 |
| `cutoff` | float64 | | Å | 在参考构型中距离小于该值的原子是近邻 |
| `line` | int32 或 str | `"z"` | | 位错线所沿的直角坐标轴 |

[`dislocation_cylinder` 和 `dislocation_quadrupole`](../structures/build/dislocations.md) 在使用 `displaced=False` 时返回参考构型。对于 `insert_dislocation`，参考构型就是传给它的体系。

### NyeTensor { #nyetensor }

`NyeTensor(perfect, cutoff)`，`compute(system, *, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `perfect` | `System` | | | 完美晶体，取向和晶格常数与体系中的晶体相同；一个晶胞就够，它的原子不必与体系的原子对应 |
| `cutoff` | float64 | | Å | 把距离小于该值的近邻与完美晶体的近邻对应；请取它的两个近邻壳层之间的距离 |

常见晶体可以使用下面的截断半径：

| 晶体 | `cutoff` | 近邻数 |
|---|---|---|
| fcc | 0.85 a | 12 |
| bcc | 1.2 a | 8 + 6 |
| hcp | 1.2 a | 12 |
| 金刚石 | 0.77 a | 4 + 12 |
| 六方金刚石 | 1.09 a | 4 + 12 + 1 |

其他晶体也可以分析，截断半径取在它的两个近邻壳层之间即可。包含的壳层不要比表中更多。更远的近邻在层错两侧对应得不好，这样层错上会出现实际并不存在的应变。

### disregistry { #disregistry }

`disregistry(system, reference, burgers, *, line="z", normal="y", height=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 一个位错周围的原子，不要卷回盒内；`minimize` 返回的就是这样的体系 |
| `reference`、`burgers`、`line` | | | | 与 `DifferentialDisplacement` 相同；Burgers 矢量是位错分析沿 +`line` 得到的那个 |
| `normal` | int32 或 str | `"y"` | | 垂直于滑移面的直角坐标轴 |
| `height` | float64 | 盒子的中间 | Å | 参考构型中沿 `normal` 的位置：比较它上方和下方最近的原子面；在金刚石中，用它选择 glide 组或 shuffle 组 |

## 结果 { #results }

`DifferentialDisplacement.compute` 返回 `DifferentialDisplacementResult`，每一对相邻的原子列占一行：

| 属性 | 类型 | 含义 |
|---|---|---|
| `start`、`end` | (P, 3) float64 | 两列中各一个原子在参考构型中的位置（Å） |
| `displacement` | (P, 3) float64 | `end` 处的原子列相对 `start` 处的原子列移动了多少（Å），是对等价原子对的平均 |
| `screw` | (P,) float64 | 它沿位错线的分量（Å） |
| `edge` | (P,) float64 | 它沿 Burgers 矢量刃型部分的分量（Å）；对于纯螺位错，是沿垂直于位错线的第一个轴的分量，位错线沿 z 时即 x 轴 |
| `burgers`、`line` | (3,) float64，int32 | 你给出的 Burgers 矢量和位错线的轴 |
| `spacing` | float64 | 同一列中原子的间距（Å） |

`NyeTensor.compute` 返回 `NyeTensorResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `tensor` | (N, 3, 3) float64 | 每个原子的 Nye 张量（1/Å）。分量 [i, j] 是沿 j 的位错线的 Burgers 矢量在 i 方向的分量。近邻不足以确定它时为 NaN，例如孤立的原子；写入 `nye_tensor` 列 |
| `correspondence` | (N, 3, 3) float64 | 把指向近邻的矢量映射到完美晶体中相应矢量的矩阵，是弹性变形梯度的逆 |
| `matched` | (N,) int32 | 对应上的近邻数；写入 `nye_matched` 列 |
| `burgers(center, radius, *, line="z")` | (3,) float64 | 穿过一个圆的位错的 Burgers 矢量（Å），圆以 `center` 为圆心、垂直于 `line`；符号与位错分析一致 |

**测量 Burgers 矢量。** 请使用 `burgers`，不要把张量对原子求和。在位错芯中，相邻原子之间晶体就有变化，所以那里的张量只表明 Burgers 矢量分布在哪里。对于各模型的位错芯，张量之和与 Burgers 矢量最多相差 16 %。`burgers` 只使用圆周上的晶体。在 `DISLOCATIONS` 的弹性场中，在距位错线 12 Å 处，它得到的 Burgers 矢量误差在 1.5 % 以内。圆可以穿过层错，但不能穿过位错芯。

**热噪声。** 温度对这个张量影响很小。在 300 K 的铜和钨晶体中，它的分量的涨落约为 0.001 和 0.0002 1/Å，最大不超过 0.01 1/Å。在位错芯中，它们是 0.05 到 0.2 1/Å。这些晶体中没有位错，而半径 8 到 16 Å 的圆最多给出 Burgers 矢量的 2 %。

`disregistry` 返回 `DisregistryResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `x` | (M,) float64 | 各原子行在垂直于位错线方向上的位置（Å），沿 `normal` × `line` |
| `disregistry` | (M, 3) float64 | 上方原子面相对下方原子面的位移（Å），从约 0 增加到约等于 Burgers 矢量 |
| `burgers` | (3,) float64 | 你给出的 Burgers 矢量 |
| `width` | float64 | 错排量达到 Burgers 矢量的四分之一处与四分之三处之间的距离（Å）：对于紧凑芯，是半宽的两倍；对于分解的芯，是两个不全位错之间的距离 |

要画出这些结果，请使用 [`plot.differential_displacement` 和 `plot.disregistry`](visualization/plots.md)。

## 错误 { #errors }

遇到下面的情况，`DifferentialDisplacement` 和 `disregistry` 会抛出 `InvalidParameter`：

- Burgers 矢量为零，或者不是三个数；
- 坐标轴未知；
- 体系与参考构型的原子数不同；
- 其中一个有重复的 id。

如果参考构型中没有某个原子的 `id`，它们会抛出 `MissingProperty`。

如果截断半径不是正数，或者小得没有把任何两列原子连接起来，`DifferentialDisplacement` 也会抛出 `InvalidParameter`。

遇到下面的情况，`disregistry` 也会抛出该异常：

- `normal` 就是位错线的轴；
- `height` 的某一侧没有原子面，或者原子面中的原子行少于两行；
- 错排量在整个晶体中的增量小于半个 Burgers 矢量，或大于一个半。这可能是因为两个原子面之间没有位错，可能是因为 Burgers 矢量的符号不对，也可能是因为同样的两个面之间还有一个符号相反的位错，例如在位错偶极子或四极子中；
- 原子已卷回盒内。如果同一个面中相邻的原子行彼此移开超过四分之三个 Burgers 矢量，就判断为这种情况。

如果截断半径不是正数，或者其中没有近邻，`NyeTensor` 会抛出 `InvalidParameter`；`perfect` 中的原子有超过 64 种不同的近邻环境时也是如此。遇到下面的情况，结果的方法 `burgers` 会抛出该异常：

- 半径不是正数；
- 盒子沿位错线方向是周期性的，但这个方向的盒子矢量与 `line` 不平行；
- 圆超出了晶体。在周期性的盒子中，请使半径小于盒子的一半；
- 圆经过没有对应关系的原子。

## 定义 { #definition }

**微分位移。** 设两个近邻 $i$ 和 $j$ 在参考构型中位于 $\mathbf X$，在体系中位于 $\mathbf x$，则

$$
\mathbf d_{ij} = (\mathbf x_j - \mathbf x_i) - (\mathbf X_j - \mathbf X_i) - n \mathbf b ,
$$

其中每一对都在各自的盒子中取最近的周期镜像。$\mathbf b$ 是 Burgers 矢量，$n$ 是相减之前最接近 $\mathbf d_{ij} \cdot \mathbf b / b^2$ 的整数。

**Nye 张量。** 一个原子的近邻位于矢量 $\mathbf q$ 处，完美晶体中一个格点的近邻位于矢量 $\mathbf p$ 处。MDAPY 把每个 $\mathbf q$ 与方向相同的 $\mathbf p$ 对应，允许的夹角是两个 $\mathbf p$ 之间最小夹角的 0.45 倍（在 fcc 中为 27°）。晶体中可以有几种近邻不同的格点，例如 hcp 和金刚石中有两种。这时，原子取能对应上最多近邻的那种格点；对应的近邻数相同时，取最接近的一种。

对应矩阵 $H$ 使 $\sum |\mathbf p - H \mathbf q|^2$ 最小。它的导数 $\partial_k H$ 由这个原子与各近邻的 $H$ 之差用同样的方法得到。Nye 张量是 $H$ 各行的旋度，

$$
\alpha_{ij} = \sum_{kl} \epsilon_{jkl}\, \partial_k H_{il} ,
$$

其中 $\epsilon$ 是置换符号。在完美晶体或均匀应变的晶体中，它为零。

根据 Stokes 定理，这个张量在垂直于 $j$ 的面上的积分，等于 $H$ 沿这个面的边界的积分：

$$
b_i = \oint \sum_l H_{il}\, dx_l .
$$

`burgers` 绕 +`line` 沿逆时针方向计算这个积分。在圆周的每一点，它取最近的原子的 $H$，并用其导数外推到该点，再对沿位错线的八个高度取平均。

使用表中的近邻时（六方金刚石不包括最后一个），在所有近邻都对应上的地方，$\tfrac12(I - H^T H)$ 就是[弹性应变](elastic-strain.md)，误差为应变的平方量级。

**错排量。** 它是滑移面上方那个原子面中各原子行的平均位移，减去下方那个原子面的平均位移。在每个面的原子行之间，位移用线性插值得到。减去 Burgers 矢量的整数倍，使它在第一行处从接近零开始。

由于晶体是有限的，Burgers 矢量有一部分落在晶体两端以外的尾部。计算宽度时，这一部分平均分给两端。

## 另见 { #see-also }

- [位错](../structures/build/dislocations.md)说明怎样构建这些位错芯。
- [Peierls–Nabarro 模型](../properties/peierls-nabarro.md)由 γ 面和弹性常数计算错排量。
- [层错能](../properties/defect-energies.md)决定不全位错之间的距离。
- [atomman](https://www.ctcms.nist.gov/potentials/atomman/) 也计算 Nye 张量。它的张量是这里的张量转置后取负号，因为它的 Burgers 矢量符号相反，并且以位错线作为第一个指标。

!!! quote "请引用"
    微分位移引用 [Vitek、Perrin 和 Bowen (1970)](../reference/references.md#vitek1970)，由原子计算的 Nye 张量引用 [Hartley 和 Mishin (2005)](../reference/references.md#hartley2005)。

<!-- translated from f66d5a3d7199 -->
