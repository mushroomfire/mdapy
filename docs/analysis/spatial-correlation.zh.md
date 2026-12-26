# 空间关联函数

空间关联函数表示一个地方的原子性质，与距离它 r 处的性质有怎样的联系。它可以回答这样的问题：合金中的析出相有多大？原子的速度在多远的距离内是一致的？这两个性质可以相同，例如此处和彼处的铜含量，也可以不同。

在 MDAPY 中它是 `SpatialCorrelation` 类。它用网格上的快速傅里叶变换，计算两个性质 P₁ 和 P₂ 的函数 ⟨P₁(0) P₂(r)⟩，直到盒子的一半。网格分辨不出近邻壳层，所以还可以要求在短距离上对原子对直接求和：

```python
import numpy as np
from mdapy.analysis import SpatialCorrelation
from mdapy.build import build_crystal
from mdapy.visualization import plot

# 含十二个半径 8 Å 球形铜析出相的镍
nickel = build_crystal("fcc", 3.55, elements="Ni", repeat=(16, 16, 16))
box = nickel.box
centers = np.random.default_rng(3).random((12, 3))
step = box.to_fractional(nickel["positions"])[:, None, :] - centers
step -= np.round(step)
inside = (np.linalg.norm(step @ box.matrix, axis=-1) < 8).any(axis=1)
alloy = nickel.with_columns(
    element=np.where(inside, "Cu", "Ni"), copper=inside.astype(float)
)

result = SpatialCorrelation("copper", direct=True, cutoff=10.0, bins=40).compute(alloy)
result.r, result.correlation  # 网格结果，到盒子的一半
result.neighbor_r, result.neighbor_correlation  # 距离小于 10 Å 的原子对

# 按 OVITO 的绘图提供的方式归一化：除以径向分布函数，减去
# 均值的平方，再除以方差
mean = result.means[0]
variance = result.mean_squares[0] - mean**2
grid = (result.correlation / result.rdf - mean**2) / variance
shells = result.neighbor_rdf > 0  # 晶体的近邻壳层所在的区间
pairs = result.neighbor_correlation[shells] / result.neighbor_rdf[shells]
pairs = (pairs - mean**2) / variance
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.r, grid, "o-", label="grid of 3 Å")
    ax.plot(result.neighbor_r[shells], pairs, "s", label="neighbor shells")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("normalized correlation")
    ax.legend()
    plot.save(fig, "images/spatial-correlation", formats=("png",))
```

![镍中铜的关联](images/spatial-correlation.png)

*镍中有直径 16 Å 的铜析出相时，铜与铜的关联。它在最近邻处为 0.75。它不等于 1，因为析出相表面的原子也有镍近邻。关联在 14 Å 处降到 0.05，在 17 Å 处降到 0.03，这个距离刚好超过析出相的直径。网格的单元宽约 3 Å，最短的距离因此变得模糊，而对近邻壳层直接求和可以分辨它们。*

## 参数 { #parameters }

`SpatialCorrelation(first, second=None, *, grid_spacing=3.0, window=True, direct=False, cutoff=5.0, bins=50)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `first` | str | | | 每个原子一个值的列、某个分量（例如 `"velocities.x"`），或者由各列组成的表达式 |
| `second` | str | `first` | | 另一个性质；默认计算第一个性质的自关联 |
| `grid_spacing` | float64 | 3.0 | Å | 网格单元的大致尺寸：每个盒子矢量分成尽可能多的单元，每个单元的长度不小于它 |
| `window` | bool | `True` | | 沿非周期的盒子矢量，用 Hann 窗给原子加权，从而消除盒子边缘引起的波纹 |
| `direct` | bool | `False` | | 同时对距离小于 `cutoff` 的原子对直接求和 |
| `cutoff` | float64 | 5.0 | Å | 直接求和的范围 |
| `bins` | int32 | 50 | | 直接求和的区间数 |

`compute(system)` 接受盒子中的原子。沿周期的盒子矢量，盒子外的原子折回盒子内，计入它落在的单元，因此无论给出原子的哪个周期镜像，这些函数都相同。沿其他盒子矢量，盒子外的原子不计入。在 OVITO 中，盒子外的原子可能与它在盒子内的镜像计入不同的单元。比较两者之前，请先用 [`mdapy.transform.wrap`](../structures/build/transform.md) 把原子移回盒子内。

## 结果 { #results }

`compute` 返回 `SpatialCorrelationResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `r` | (bins,) float64 | Å | 网格的各距离区间的中心；每个区间的宽度，是盒子相对两面之间最短距离的一半除以区间数 |
| `correlation` | (bins,) float64 | | 由网格得到的关联函数；没有网格点的区间为 0 |
| `rdf` | (bins,) float64 | | 同一个网格的径向分布函数；没有网格点的区间为 0 |
| `q` | (wavevectors,) float64 | 1/Å | 各波矢区间的中心 |
| `reciprocal` | (wavevectors,) float64 | | 倒易空间中的关联函数，单位是两个性质的单位乘以 Å³；两个性质都等于 1 时，它是结构因子除以数密度 |
| `means` | (2,) float64 | | 每个性质对所有原子的平均值 |
| `mean_squares` | (2,) float64 | | 每个性质的平方的平均值 |
| `mean_product` | float64 | | 两个性质的乘积对所有原子的平均值 |
| `neighbor_r` | (bins,) float64 或 `None` | Å | 直接求和的各区间的中心，使用 `direct` 时才有 |
| `neighbor_correlation` | (bins,) float64 或 `None` | | 对近邻原子对求和得到的关联函数，使用 `direct` 时才有 |
| `neighbor_rdf` | (bins,) float64 或 `None` | | 近邻原子对的径向分布函数，使用 `direct` 时才有 |

**归一化。** 关联函数中还包含径向分布函数和两个性质的平均值。请先除以径向分布函数：`mean = correlation / rdf` 是相距 r 的两个原子的性质之积的平均值。没有网格点的区间得到 NaN。由 `mean` 还可以得到两个函数：

- 归一化的关联 `(mean - means.prod()) / (mean_product - means.prod())`，在没有关联的地方为 0；
- 差值关联 `mean_squares.sum() / 2 - mean`，等于两个性质之差的平方的平均值的一半。

OVITO 的绘图提供除以径向分布函数、除以协方差和差值关联这几种选择。

上面的例子计算的是归一化的关联。对于同一个性质的自关联，如果两处的性质总是相同，它就是 1。

**OVITO 中的名称。** 这些数组对应 OVITO 的表 `correlation-real-space`、`correlation-real-space-rdf`、`correlation-reciprocal-space`、`correlation-neighbor` 和 `correlation-neighbor-rdf`。平均值、平方的平均值和乘积的平均值，对应它的属性 `mean1`、`mean2`、`variance1`、`variance2` 和 `covariance`。

**缺失的值。** 值为 NaN 的原子不计入网格上的关联，但仍计入 `rdf`。平均值会变成 NaN，直接求和中包含这种原子的区间也是如此。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `grid_spacing` 或 `cutoff` 不为正；
- `bins` 不是正整数。

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- 体系没有原子；
- 某个性质不是每个原子一个数；
- `grid_spacing` 大于盒子相对两面之间最短距离的一半；
- `grid_spacing` 太小，使网格的单元超过 10<sup>12</sup> 个。

## 定义 { #definition }

**网格。** 盒子沿各盒子矢量分成 $n_a \times n_b \times n_c$ 个单元，其中 $n_a$ 是 $\mathbf a$ 的长度除以网格间距，再向下取整。每个性质的值，对每个单元中的原子求和。原子所在的单元，由它的分数坐标乘以 $n$ 再向下取整得到。沿周期的盒子矢量，盒子外的原子先折回盒子内。沿其他盒子矢量，它不计入。

设 $\hat P_1$、$\hat P_2$ 和 $\hat\rho$ 分别是两个性质的网格和原子数的网格的离散傅里叶变换。关联函数为

$$
C(\mathbf q) = \frac{V}{N^2}\,\operatorname{Re}\,\hat P_1(\mathbf q)\,\hat P_2^*(\mathbf q),
\qquad
C(\mathbf r) = \frac{1}{N^2}\sum_{\mathbf q} \hat P_1(\mathbf q)\,\hat P_2^*(\mathbf q)\,e^{i\mathbf q\cdot\mathbf r},
$$

这里 $\mathbf q$ 是网格的波矢，$\mathbf r$ 是网格点之间的矢量，$V$ 是盒子的体积，$N$ 是原子数，$i$ 是虚数单位，$^*$ 表示复共轭，$\operatorname{Re}$ 表示实部。在第二个公式中使用 $|\hat\rho|^2$，就得到网格的径向分布函数。两个函数都在 $|\mathbf q|$ 或 $|\mathbf r|$ 的球壳内对网格点取平均，不包括原点。

**直接求和。** MDAPY 对距离小于截断半径的有序原子对，把 $P_1(i)\,P_2(j)$，即原子 $i$ 的第一个性质乘以原子 $j$ 的第二个性质，按距离累加到各区间中。然后把每个区间除以 $N^2 / V$ 与它的球壳体积之积，与径向分布函数相同。

## 另见 { #see-also }

- [径向分布函数](rdf.md)和[结构因子](structure-factor.md)只描述原子的位置。
- [键取向关联](bond-orientational-correlation.md)比较两个原子周围环境的取向。
- OVITO 中同样的分析是 [Spatial correlation function](https://docs.ovito.org/reference/pipelines/modifiers/correlation_function.html)。

<!-- translated from ad7ef3e5e35b -->
