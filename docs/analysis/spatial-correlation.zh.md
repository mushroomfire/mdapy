# 空间关联函数

`SpatialCorrelation` 给出某处原子的一个性质与距离 r 处的某个性质（相同或不同）如何相关：关联函数 ⟨P₁(0) P₂(r)⟩，由网格上的快速傅里叶变换算到盒子的一半，需要时在短程上对近邻原子对直接求和，与 OVITO 的空间关联函数相同。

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

# 按 OVITO 绘图中提供的方式归一化：除以对分布函数，减去
# 均值的平方，再除以方差
mean = result.means[0]
variance = result.mean_squares[0] - mean**2
grid = (result.correlation / result.rdf - mean**2) / variance
shells = result.neighbor_rdf > 0  # 晶体近邻壳层所在的分箱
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

*在析出相尺寸范围内，铜原子与铜原子相伴：铜比例的关联从最近邻处的 0.75（析出相表面原子的最近邻中有一部分是镍）降到约 16 Å（即析出相直径）处的零。网格单元宽约 3 Å，模糊了最短距离，而直接求和的近邻壳层能分辨它们。*

## 参数 { #parameters }

`SpatialCorrelation(first, second=None, *, grid_spacing=3.0, window=True, direct=False, cutoff=5.0, bins=50)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `first` | str | | | 每个原子一个值的列、某个分量（如 `"velocities.x"`），或对各列的表达式 |
| `second` | str | `first` | | 另一个性质；默认为第一个性质的自关联 |
| `grid_spacing` | float64 | 3.0 | Å | 网格单元的大致尺寸：每个盒子矢量切成尽可能多的长度不小于它的单元 |
| `window` | bool | `True` | | 沿非周期的盒子矢量用 Hann 窗给原子加权，从而消除盒子边缘引起的振荡 |
| `direct` | bool | `False` | | 同时对距离小于 `cutoff` 的近邻原子对直接求和 |
| `cutoff` | float64 | 5.0 | Å | 直接求和的范围 |
| `bins` | int32 | 50 | | 直接求和的分箱数 |

`compute(system)` 接收盒子中的原子；沿周期盒子矢量方向，盒外原子计入它们折回的单元，沿其他方向则被排除。

## 结果 { #results }

返回 `SpatialCorrelationResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `r` | (bins,) float64 | Å | 网格的距离分箱中心，每个分箱宽度为盒子相对面之间最短距离的一半除以分箱数 |
| `correlation` | (bins,) float64 | | 由网格得到的关联函数 |
| `rdf` | (bins,) float64 | | 同一网格的径向分布函数 |
| `q` | (wavevectors,) float64 | 1/Å | 波矢分箱的中心 |
| `reciprocal` | (wavevectors,) float64 | | 倒空间中的关联函数；两个性质都恒为 1 时即结构因子 |
| `means` | (2,) float64 | | 每个性质对原子的均值 |
| `mean_squares` | (2,) float64 | | 每个性质平方的均值 |
| `mean_product` | float64 | | 两个性质乘积对原子的均值 |
| `neighbor_r` | (bins,) float64 or `None` | Å | 直接求和的分箱中心，给 `direct` 时有 |
| `neighbor_correlation` | (bins,) float64 or `None` | | 对近邻原子对求和的关联函数，给 `direct` 时有 |
| `neighbor_rdf` | (bins,) float64 or `None` | | 近邻原子对的径向分布函数，给 `direct` 时有 |

它们是 OVITO 的表 `correlation-real-space`、`correlation-real-space-rdf`、`correlation-reciprocal-space`、`correlation-neighbor` 和 `correlation-neighbor-rdf`，以及它的属性 `mean1`、`mean2`、`variance1`、`variance2` 和 `covariance`，即均值、均方值和乘积均值。OVITO 的绘图提供三种归一化，每种都是如上的一行 NumPy：除以径向分布函数 `correlation / rdf`；按协方差 `(correlation - means.prod()) / (mean_product - means.prod())`；以及差值关联 `(mean_squares.sum() / 2) - correlation`。值为 NaN 的原子不计入网格，并使均值为 NaN。

无论给出原子的哪个周期镜像，这些函数都相同。在 OVITO 中，盒外的原子可能计入与其盒内镜像不同的单元，因此比较两者之前请先把原子折回盒内（[`mdapy.transform.wrap`](../structures/build/transform.md)）。

## 错误 { #errors }

网格间距或截断半径不为正、分箱数不是正整数时，`SpatialCorrelation` 抛出 `InvalidParameter`；性质不是每个原子一个数、体系没有原子，或网格间距大于盒子相对面之间最短距离的一半时，`compute` 抛出该异常。

## 定义 { #definition }

每个性质在沿盒子矢量的 $n_a \times n_b \times n_c$ 个网格单元中对原子求和，$n_a$ 为 $\mathbf a$ 的长度除以网格间距后向下取整；原子落在其分数坐标乘以 $n$ 后向下取整给出的单元中。记 $\hat P_1$、$\hat P_2$ 和 $\hat\rho$ 为两个性质网格及原子数网格的离散傅里叶变换，则

$$
C(\mathbf q) = \frac{V}{N^2}\,\operatorname{Re}\,\hat P_1(\mathbf q)\,\hat P_2^*(\mathbf q),
\qquad
C(\mathbf r) = \frac{1}{N^2}\sum_{\mathbf q} \hat P_1(\mathbf q)\,\hat P_2^*(\mathbf q)\,e^{i\mathbf q\cdot\mathbf r},
$$

其中 $\mathbf q$ 为网格的波矢，$\mathbf r$ 为网格点之间的矢量，$V$ 为盒子体积，$N$ 为原子数，$i$ 为虚数单位，$^*$ 表示复共轭，$\operatorname{Re}$ 表示实部。第二式代入 $|\hat\rho|^2$ 给出网格的径向分布函数。两者都在 $|\mathbf q|$ 或 $|\mathbf r|$ 的球壳内对网格点取平均，不含原点。直接求和把 $P_1(i)\,P_2(j)$（原子 $i$ 的第一个性质乘以原子 $j$ 的第二个性质）按距离分箱对距离小于截断半径的有序原子对累加，再除以 $N^2 / V$ 与各分箱球壳体积之积，与径向分布函数相同。

## 另见 { #see-also }

- OVITO [Spatial correlation function](https://docs.ovito.org/reference/pipelines/modifiers/correlation_function.html)。
- [径向分布函数](rdf.md)和[结构因子](structure-factor.md)。

<!-- translated from 672031d7d9e1 -->
