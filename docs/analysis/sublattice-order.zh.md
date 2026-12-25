# 亚晶格有序

`SublatticeOrder` 度量 bcc 晶体在其两个简单立方亚晶格（立方晶胞的顶角和体心）上的长程化学有序：即 B2（CsCl）结构的有序。给定两组元素。当第一组全在顶角、第二组全在体心时有序度为 +1，反过来为 −1（即该结构的两种变体），无序合金中接近 0。在每个格点周围的立方体内取平均后，同一有序度可以描出两种变体的反相畴。

```python
from mdapy.analysis import SublatticeOrder
from mdapy.build import build_crystal

# CsCl 型有序的 MoTa：Mo 在顶角，Ta 在体心
b2 = build_crystal("cscl", 3.24, elements=["Mo", "Ta"], repeat=(6, 6, 6))
result = SublatticeOrder("Mo", "Ta", 3.24).compute(b2)
result.order  # 1.0
result.excess  # [1.0, -1.0]：Mo 和 Ta 各自位于顶角的原子数减去位于体心的
SublatticeOrder("Ta", "Mo", 3.24).compute(b2).order  # -1.0，另一种变体
```

一个等原子比的 NbMoTaW 晶体，由两种变体的 B2 畴组成，Mo 和 W 对 Nb 和 Ta，另有十分之一的原子随机分布。两种畴在整体有序度中部分抵消；在半边长 5 Å 的立方体内的局部有序度能找出它们，而通过[`SpatialCorrelation`](spatial-correlation.md)得到的自旋关联给出其尺寸：

```python
import numpy as np
from mdapy.analysis import SpatialCorrelation
from mdapy.visualization import plot, render

a = 3.24
crystal = build_crystal("bcc", a, repeat=20)
x = np.asarray(crystal["positions"])
rng = np.random.default_rng(0)
# 每个原子取八个随机中心中最近者的变体
centers = rng.random((8, 3)) * crystal.box.lengths
step = x[:, None, :] - centers
step -= np.round(step / crystal.box.lengths) * crystal.box.lengths
variant = np.argmin((step**2).sum(axis=-1), axis=1) % 2 == 0
corner = np.rint(x[:, 0] / (a / 2)).astype(int) % 2 == 0
element = np.where(
    variant == corner,
    rng.choice(["Mo", "W"], len(x)),
    rng.choice(["Nb", "Ta"], len(x)),
)
noise = rng.random(len(x)) < 0.1
element[noise] = rng.choice(["Nb", "Mo", "Ta", "W"], noise.sum())
alloy = crystal.with_columns(element=element)

result = SublatticeOrder(("Mo", "W"), ("Nb", "Ta"), a, radius=5.0).compute(alloy)
result.order  # 两种变体部分抵消
result.fractions  # 原子处于畴 +1、-1 和两者之间的比例
result.compositions  # 行为 +1、-1 和之间；列为 result.elements

marked = alloy.with_columns(result)  # sublattice, sublattice_spin, ...
render(
    marked,
    "images/sublattice-order.png",
    color="sublattice_order",
    colormap="coolwarm",
    value_range=(-1, 1),
    width=600,
    height=600,
)

# 这里每个原子都有自旋，因此 correlation / rdf 是相距 r 的两个原子
# 自旋乘积的平均值；它在畴尺寸的范围内降到其最近邻处值的
# 1/e
spins = SpatialCorrelation("sublattice_spin", grid_spacing=a / 2).compute(marked)
paired = spins.rdf > 0
r = spins.r[paired]
correlation = spins.correlation[paired] / spins.rdf[paired]
below = np.flatnonzero(correlation < correlation[0] / np.e)[0]
size = np.interp(
    correlation[0] / np.e,
    correlation[[below, below - 1]],
    r[[below, below - 1]],
)
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(r, correlation, "o-")
    ax.axhline(correlation[0] / np.e, color="0.6", lw=0.8)
    ax.axvline(size, color="0.6", lw=0.8)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("correlation of the spins")
    plot.save(fig, "images/sublattice-order-correlation", formats=("png",))
```

![NbMoTaW 中的反相 B2 畴](images/sublattice-order.png){ width="49%" }
![亚晶格自旋的关联](images/sublattice-order-correlation.png){ width="49%" }

*左：每个原子的局部有序度，Mo 和 W 在顶角的畴为红色，另一种变体的畴为蓝色，反相畴界处为白色。右：自旋关联降到其最近邻处值的 1/e（灰色线）时约为 18 Å。*

## 参数 { #parameters }

`SublatticeOrder(plus, minus, a, *, lattice="bcc", origin=None, radius=None, threshold=0.5)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `plus` | str or sequence of str | | | 有序度为正时位于立方晶胞顶角的元素 |
| `minus` | str or sequence of str | | | 有序度为正时位于体心的元素 |
| `a` | float64 | | Å | 近似的晶格常数：沿每个轴，盒子容纳最接近其长度除以 `a` 的整数个立方晶胞，格点间距由盒子除以晶胞数得到 |
| `lattice` | str | `"bcc"` | | 晶格，`LATTICES` 之一，其中只有 bcc |
| `origin` | (3,) float64 | 盒子原点 | Å | 第一个亚晶格上的一个格点，即顶角 |
| `radius` | float64 | `None` | Å | 每个格点周围立方体的半边长，局部有序度是其中自旋的平均值；不给时不计算局部有序度 |
| `threshold` | float64 | 0.5 | | 局部有序度高于它的原子处于第一种变体（+1）的畴中，低于它的相反数则处于第二种（−1）的畴中；从 0 到小于 1 |

`compute(system)` 接收带 `element` 列的原子，盒子在 x、y、z 方向周期，棱沿立方轴。每个原子沿每个轴离其格点必须不超过半个晶格常数的 0.45 倍，且没有两个原子在同一格点上；格点可以是空的。中等温度下的热振动不会超出；对移动更远的原子（如弛豫原子的蒙特卡洛运行中的原子），请给理想格点的位置（即起始晶体的位置）并配上快照的元素。

## 结果 { #results }

返回 `SublatticeOrderResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `elements` | tuple of str | 元素，按原子序数排列 |
| `cells` | (3,) int64 | 沿 x、y、z 的立方晶胞数 |
| `sublattice` | (N,) int8 | 立方晶胞顶角上的原子为 +1，体心上的为 −1 |
| `spin` | (N,) int8 | plus 元素的原子取其亚晶格值，minus 元素的取其相反数，其他元素为 0 |
| `order` | float64 | plus 和 minus 元素原子的平均自旋 |
| `excess` | (elements,) float64 | 每种元素位于顶角的原子数减去位于体心的，再除以该元素的全部原子数 |
| `local_order` | (N,) float64 or `None` | 每个原子格点周围立方体内 plus 和 minus 元素原子的平均自旋，其中没有这类原子时为 0；给 `radius` 时有 |
| `domain` | (N,) int8 or `None` | 局部有序度高于阈值处为 +1，低于其相反数处为 −1，两者之间为 0；给 `radius` 时有 |
| `fractions` | (3,) float64 or `None` | 处于畴 +1、−1 和 0 的原子比例；给 `radius` 时有 |
| `compositions` | (3, elements) float64 or `None` | 畴 +1、−1 和 0 的原子中每种元素的比例，没有原子的畴为全零行；给 `radius` 时有 |

`system.with_columns(result)` 添加列 `sublattice` 和 `sublattice_spin`，给半径时还有 `sublattice_order` 和 `sublattice_domain`。当有些原子不属于任何一组时，相距 r 的两个原子自旋乘积的平均值是 `"sublattice_spin"` 的关联除以 `"abs(sublattice_spin)"` 的关联。

## 错误 { #errors }

`plus` 或 `minus` 没有元素、含未知元素或两者有共同元素、`a` 或 `radius` 不是正的有限数、晶格不在 `LATTICES` 中、原点不是三个有限数，以及阈值不在 0 到小于 1 之间时，构造函数抛出 `InvalidParameter`。体系没有原子或没有 plus、minus 元素的原子，盒子在 x、y、z 方向不是周期的、棱不沿这些方向或短于半个立方晶胞，原子离其格点超过半个晶格常数的 0.45 倍、不在 bcc 晶格的格点上或位于另一原子的格点上时，`compute` 抛出该异常；没有 `element` 列时抛出 `MissingProperty`。

## 定义 { #definition }

沿每个轴 $e$，长度为 $L_e$ 的盒子容纳 $n_e = \operatorname{round}(L_e / a)$ 个立方晶胞，格点位于从原点 $\mathbf o$ 起间距为 $h_e = L_e / 2n_e$ 的网格点上。位于 $\mathbf x_i$ 的原子 $i$ 的格点指标为

$$
g_{ie} = \operatorname{round}\!\left(\frac{x_{ie} - o_e}{h_e}\right) \bmod 2n_e,
$$

顶角上三个指标全为偶数，体心上全为奇数。记顶角处 $p_i = +1$、体心处 $-1$，plus 元素 $\sigma_i = +1$、minus 元素 $-1$、其他元素 0，则原子 $i$ 的自旋为 $s_i = \sigma_i p_i$，且

$$
\eta = \frac{\sum_i s_i}{\sum_i |s_i|},
\qquad
d_X = \frac{N_X^{c} - N_X^{b}}{N_X},
$$

分别是有序度和元素 $X$ 的过剩量，该元素的 $N_X$ 个原子中有 $N_X^c$ 个在顶角、$N_X^b$ 个在体心。对等原子比合金 AB（A 为 plus、B 为 minus），$\eta$ 即 Bragg 和 Williams 的长程序参量。原子 $i$ 的局部有序度是在格点位于沿每个轴满足 $|g_{je} - g_{ie}| \le m_e$ 的立方体内的原子 $j$ 上的 $\eta$，其中 $m_e = \operatorname{round}(R / h_e)$，$R$ 为半径，原子按其在立方体内的每个周期镜像各计一次；立方体内没有 plus 或 minus 元素的原子时为 0。

!!! quote "请引用"
    [Bragg and Williams (1934)](../reference/references.md#bragg1934)。

## 另见 { #see-also }

- [Warren–Cowley 参数](warren-cowley.md)：短程有序。
- [空间关联函数](spatial-correlation.md)。

<!-- translated from 5c4bf7b938b5 -->
