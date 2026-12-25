# 径向分布函数

径向分布函数 g(r) 表示，在距离某个原子 r 处，原子的数量是同样密度下均匀分布时的多少倍。它的峰就是各个近邻壳层，由峰的位置、高度和宽度可以区分晶体、玻璃和液体。在 MDAPY 中它是 `RadialDistributionFunction` 类，这个类还计算每对元素的偏径向分布函数：

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal, random_alloy

# 随机的 Cu-Ni 合金，fcc 晶格，5 x 5 x 5 个立方晶胞
crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(5, 5, 5))
system = random_alloy(crystal, {"Cu": 0.5, "Ni": 0.5}, seed=0)

rdf = RadialDistributionFunction(cutoff=8.0, bins=160).compute(system)
rdf.r, rdf.g  # 区间中心（Å）和 g(r)
rdf.pair("Cu", "Ni")  # 一个偏分布函数
rdf.coordination[-1]  # 距离小于 8 Å 的近邻平均数
```

下一个例子用更大的合金，它的原子沿每个轴随机偏移 0.12 Å（标准差），就像在振动一样。图用 [`mdapy.visualization.plot`](visualization/plots.md) 绘制：

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.visualization import plot

alloy = random_alloy(
    build_crystal("fcc", 3.6, repeat=(6, 6, 6)), {"Cu": 1, "Ni": 1}, seed=1
)
shake = np.random.default_rng(0).normal(0, 0.12, (len(alloy), 3))
hot = alloy.with_columns(positions=alloy["positions"] + shake)
partials = RadialDistributionFunction(cutoff=8.0, bins=160).compute(hot)
with plot.style():
    fig, ax = plot.figure("single")
    plot.rdf(partials, ax=ax, partial=True)
    plot.save(fig, "images/rdf", formats=("png",))
```

![偏径向分布函数](images/rdf.png)

*随机合金的三个偏径向分布函数。它们几乎重合，因为 Cu 和 Ni 随机地占据格点。前几个峰是 fcc 的近邻壳层，距离为 a/√2、a、a√(3/2) 和 a√2，其中晶格常数 a = 3.6 Å。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 最大距离；可以超过盒子的一半，周期镜像也计算在内 |
| `bins` | int32 | 200 | | 从 0 到 `cutoff` 等分成多少个区间 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它的截断半径不能小于 `cutoff`。偏径向分布函数需要 `element` 列。

## 结果 { #results }

`compute` 返回 `RadialDistributionResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `r` | (bins,) float64 | 各区间的中心（Å） |
| `edges` | (bins + 1,) float64 | 各区间的边界（Å） |
| `g` | (bins,) float64 | g(r) |
| `coordination` | (bins,) float64 | 距离小于各区间上边界的近邻平均有多少个 |
| `partial` | dict，从 (str, str) 到 (bins,) float64 | 每对元素 `(a, b)` 的 g_ab(r)，`a` 的原子序数不大于 `b` 的 |
| `pair(a, b)` | (bins,) float64 | g_ab(r)，`a` 和 `b` 的顺序任意 |

## 错误 { #errors }

如果 `cutoff` 不为正，或者 `bins` 小于 1，构造函数会抛出 `InvalidParameter`。如果近邻列表不合适，`compute` 会抛出该异常。如果结果中没有这两种元素的函数，`pair` 也会抛出该异常。

## 定义 { #definition }

第 $k$ 个区间包含从 $r_k$ 到 $r_{k+1}$ 的距离。设 $n_k$ 是距离落在这个区间内的有序原子对 $(i, j)$ 有多少个，其中 $j$ 是除 $i$ 本身以外的任意原子或周期镜像。设 $n^{ab}_k$ 是其中 $i$ 为元素 $a$、$j$ 为元素 $b$ 的原子对有多少个。于是

$$
g(r_k) = \frac{V}{N^2}\, \frac{n_k}{\tfrac{4}{3}\pi\,(r_{k+1}^3 - r_k^3)},
\qquad
g_{ab}(r_k) = \frac{V}{N_a N_b}\, \frac{n^{ab}_k}{\tfrac{4}{3}\pi\,(r_{k+1}^3 - r_k^3)},
$$

其中 $V$ 是盒子的体积，$N$ 是原子数，$N_a$ 是元素 $a$ 的原子数。所有区间的宽度都是 $\Delta r = r_{k+1} - r_k$，等于 `cutoff` 除以 `bins`。距离为 $r$ 的原子对落在区间 $\lfloor r / \Delta r \rfloor$ 中。

各偏函数按比例 $x_a = N_a / N$ 相加就得到总的函数：$g = \sum_{a,b} x_a x_b\, g_{ab}$。

**非周期性盒子。** $V$ 总是盒子的体积。如果盒子有非周期方向，边界附近的原子近邻较少，$g$ 在距离很大时不趋于 1。

**其他程序。** OVITO 的归一化方法相同。LAMMPS 的 `compute rdf` 除以 $N(N - 1)$，而不是 $N^2$；对于同种元素的原子对，除以 $N_a(N_a - 1)$。因此它的值要大一些，是这里的 $N / (N - 1)$ 倍，对同种元素的原子对则是 $N_a / (N_a - 1)$ 倍。

## 另见 { #see-also }

- OVITO 的 [Coordination analysis](https://docs.ovito.org/reference/pipelines/modifiers/coordination_analysis.html) 中有同样的函数。
- LAMMPS 中是 [`compute rdf`](https://docs.lammps.org/compute_rdf.html)。

<!-- translated from 646c59a40bae -->
