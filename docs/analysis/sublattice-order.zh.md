# 亚晶格有序

bcc 晶体由两个简单立方亚晶格组成，即立方晶胞的顶角和体心。在 B2（CsCl）有序的合金中，一组元素倾向于占据顶角，另一组倾向于占据体心。亚晶格有序度衡量这种长程有序有多完全。

在 MDAPY 中它是 `SublatticeOrder` 类，由你指定这两组元素。第一组全部在顶角、第二组全部在体心时，有序度为 +1；反过来时为 −1；在随机合金中接近 0。这两种排列就是 B2 结构的两种变体：

```python
from mdapy.analysis import SublatticeOrder
from mdapy.build import build_crystal

# CsCl 型有序的 MoTa：Mo 在顶角，Ta 在体心
b2 = build_crystal("cscl", 3.24, elements=["Mo", "Ta"], repeat=(6, 6, 6))
result = SublatticeOrder("Mo", "Ta", 3.24).compute(b2)
result.order  # 1.0
result.excess  # [1.0, -1.0]：Mo 和 Ta 各自在顶角的比例减去在体心的比例
SublatticeOrder("Ta", "Mo", 3.24).compute(b2).order  # -1.0，另一种变体
```

真实的合金中常常同时有两种变体的畴，它们在反相畴界处相遇。它们对整体有序度的贡献会抵消一部分。要找出这些畴，请给出 `radius`。这时 MDAPY 还会计算局部有序度，它是在每个格点周围的立方体内取平均的值。

这个例子是等原子比的 NbMoTaW 晶体，其中有两种变体的畴。Mo 和 W 为一组，Nb 和 Ta 为另一组，有十分之一的原子随机选取元素。用半边长为 5 Å 的立方体计算的局部有序度可以找出这些畴。畴的大小由自旋的关联得到：原子符合第一种变体时，自旋为 +1，符合第二种时为 −1；关联用 [`SpatialCorrelation`](spatial-correlation.md) 计算：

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
result.compositions  # 各行依次为 +1、-1 和两者之间，各列为 result.elements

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

*左：每个原子的局部有序度。Mo 和 W 在顶角的畴为红色，另一种变体的畴为蓝色，两者之间的反相畴界为白色。右：自旋的关联随距离的变化。灰色线标出它降到最近邻处的值的 1/e 的位置，约为 18 Å。*

## 参数 { #parameters }

`SublatticeOrder(plus, minus, a, *, lattice="bcc", origin=None, radius=None, threshold=0.5)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `plus` | str 或 str 序列 | | | 有序度为正时，位于立方晶胞顶角的元素 |
| `minus` | str 或 str 序列 | | | 有序度为正时，位于体心的元素 |
| `a` | float64 | | Å | 近似的晶格常数；沿每个轴，MDAPY 把盒子分成整数个立方晶胞，这个整数最接近盒子的长度除以 `a` |
| `lattice` | str | `"bcc"` | | 晶格，`LATTICES` 之一，其中只有 bcc |
| `origin` | (3,) float64 | 盒子的原点 | Å | 第一个亚晶格的一个格点的位置，也就是立方晶胞的一个顶角 |
| `radius` | float64 | `None` | Å | 每个格点周围用来对局部有序度取平均的立方体的半边长；不给出时，不计算局部有序度 |
| `threshold` | float64 | 0.5 | | 原子的局部有序度高于这个值时，它在第一种变体（+1）的畴中；低于这个值的相反数时，它在第二种变体（−1）的畴中；从 0 到小于 1 |

`compute(system)` 接受有 `element` 列的原子。盒子沿 x、y 和 z 必须是周期性的，它的各边要沿着这些轴，这些轴也就是晶体的立方轴。有些格点可以是空的，但两个原子不能在同一个格点上。

**原子的位移。** 每个原子都必须靠近它的格点：沿每个轴，它到格点的距离不能超过半个晶格常数的 0.45 倍。温度不太高时，热振动不会超出这个范围。如果原子移动得更远，例如在让原子弛豫的蒙特卡洛模拟中，请改用理想格点的位置。也就是说，用起始晶体的位置，配上这个快照的元素。

## 结果 { #results }

`compute` 返回 `SublatticeOrderResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `elements` | str 元组 | 各种元素，按原子序数排列 |
| `cells` | (3,) int64 | 沿 x、y 和 z 的立方晶胞数 |
| `sublattice` | (N,) int8 | 原子在立方晶胞的顶角时为 +1，在体心时为 −1 |
| `spin` | (N,) int8 | plus 组的元素的原子为 `sublattice`，minus 组的元素的原子为 −`sublattice`，其他原子为 0 |
| `order` | float64 | plus 组和 minus 组的元素的原子的平均自旋 |
| `excess` | (elements,) float64 | 每种元素在顶角的原子数减去在体心的原子数，再除以这种元素的原子总数 |
| `local_order` | (N,) float64 或 `None` | 每个原子的格点周围的立方体内，plus 组和 minus 组的元素的原子的平均自旋，立方体内没有这样的原子时为 0；使用 `radius` 时才有 |
| `domain` | (N,) int8 或 `None` | 局部有序度高于阈值时为 +1，低于阈值的相反数时为 −1，介于两者之间时为 0；使用 `radius` 时才有 |
| `fractions` | (3,) float64 或 `None` | 在 +1、−1 和 0 的畴中的原子各占多少比例；使用 `radius` 时才有 |
| `compositions` | (3, elements) float64 或 `None` | 在 +1、−1 和 0 的畴的原子中，每种元素所占的比例，没有原子的畴一行全为零；使用 `radius` 时才有 |

`system.with_columns(result)` 添加 `sublattice` 和 `sublattice_spin` 两列。使用 `radius` 时，还会添加 `sublattice_order` 和 `sublattice_domain`。

例子中用 `correlation / rdf` 计算相距 r 的两个原子的自旋之积的平均值，因为每个原子的自旋都是 +1 或 −1。如果有些原子不属于任何一组，请改用 `"sublattice_spin"` 的关联除以 `"abs(sublattice_spin)"` 的关联。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `plus` 或 `minus` 中没有元素，或者有未知的元素，或者两者中有相同的元素；
- `a` 或 `radius` 不是正的有限数；
- `lattice` 不在 `LATTICES` 中；
- `origin` 不是三个有限的数；
- `threshold` 小于 0，或者不小于 1。

如果体系没有 `element` 列，`compute` 会抛出 `MissingProperty`。遇到下面的情况，它会抛出 `InvalidParameter`：

- 体系没有原子，或者没有 plus 组或 minus 组的元素的原子；
- 盒子沿 x、y 和 z 不都是周期性的，或者它的各边不沿这些轴；
- 盒子沿某个轴太短，它的长度除以 `a` 后四舍五入得到零；
- 某个原子沿某个轴到最近格点的距离超过半个晶格常数的 0.45 倍；
- 某个原子不在 bcc 晶格的格点上，或者两个原子在同一个格点上。

## 定义 { #definition }

**格点。** 沿每个轴 $e$，长度为 $L_e$ 的盒子包含 $n_e = \operatorname{round}(L_e / a)$ 个立方晶胞。格点位于一个网格的点上，网格从原点 $\mathbf o$ 开始，间距为 $h_e = L_e / 2n_e$。原子 $i$ 位于 $\mathbf x_i$，它的格点的指标为

$$
g_{ie} = \operatorname{round}\!\left(\frac{x_{ie} - o_e}{h_e}\right) \bmod 2n_e,
$$

在顶角处，三个指标都是偶数；在体心处，三个都是奇数。

**有序度。** 设 $p_i$ 在顶角处为 $+1$，在体心处为 $-1$。设 $\sigma_i$ 对 plus 组的元素为 $+1$，对 minus 组的元素为 $-1$，对其他元素为 0。原子 $i$ 的自旋是 $s_i = \sigma_i p_i$。有序度 $\eta$ 和元素 $X$ 在顶角的过剩量 $d_X$ 为

$$
\eta = \frac{\sum_i s_i}{\sum_i |s_i|},
\qquad
d_X = \frac{N_X^{c} - N_X^{b}}{N_X},
$$

这里 $N_X$ 是元素 $X$ 的原子数，其中 $N_X^c$ 个在顶角，$N_X^b$ 个在体心。对于等原子比的合金 AB，取 A 为 plus、B 为 minus 时，$\eta$ 就是 Bragg 和 Williams 的长程序参量。

**局部有序度。** 原子 $i$ 的局部有序度，是只对格点在立方体 $|g_{je} - g_{ie}| \le m_e$（沿每个轴）内的原子 $j$ 计算的 $\eta$。这里 $m_e = \operatorname{round}(R / h_e)$，$R$ 是半径。如果立方体比盒子大，一个原子在立方体内有几个周期镜像，就计入几次。立方体内没有 plus 组或 minus 组的元素的原子时，局部有序度为 0。

!!! quote "请引用"
    [Bragg and Williams (1934)](../reference/references.md#bragg1934)。

## 另见 { #see-also }

- [Warren–Cowley 参数](warren-cowley.md)衡量短程有序。
- [空间关联函数](spatial-correlation.md)给出畴的大小，如例子所示。

<!-- translated from a8a7fba1f20e -->
