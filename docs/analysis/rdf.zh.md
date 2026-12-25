# 径向分布函数

`RadialDistributionFunction` 给出体系的径向分布函数 g(r) 以及每对元素的偏径向分布函数。

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal, random_alloy

# 由 5 x 5 x 5 个立方晶胞构成的 fcc 晶格上的无序 Cu-Ni 合金
crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(5, 5, 5))
system = random_alloy(crystal, {"Cu": 0.5, "Ni": 0.5}, seed=0)

rdf = RadialDistributionFunction(cutoff=8.0, bins=160).compute(system)
rdf.r, rdf.g  # 区间中心（Å）和 g(r)
rdf.pair("Cu", "Ni")  # 一个偏分布函数
rdf.coordination[-1]  # 距离小于 8 Å 的近邻平均数
```

用 [`mdapy.visualization.plot`](visualization/plots.md) 绘制一个较大的合金，其原子扰动 0.12 Å，如同处于有限温度：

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

*无序合金的三个偏分布函数一致：Cu 和 Ni 随机占据格点。峰位于 fcc 的各近邻壳层 a/√2、a、a√(3/2)、a√2 及更远处。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 最大距离；可以超过盒子的一半，周期镜像计入 |
| `bins` | int32 | 200 | | 0 到 `cutoff` 之间等宽区间的个数 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到 `cutoff`；不给时，原子对在找到的同时即被计数，不保存。偏分布函数需要 `element` 列。

## 结果 { #results }

返回 `RadialDistributionResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `r` | (bins,) float64 | 区间中心（Å） |
| `edges` | (bins + 1,) float64 | 区间边界（Å） |
| `g` | (bins,) float64 | g(r) |
| `coordination` | (bins,) float64 | 距离小于各区间上边界的近邻平均数 |
| `partial` | dict of (str, str) to (bins,) float64 | 每对元素 `(a, b)` 的 g_ab(r)，按原子序数 `a` 不排在 `b` 之后 |
| `pair(a, b)` | (bins,) float64 | g_ab(r)，`a` 和 `b` 顺序任意 |

## 错误 { #errors }

`cutoff` 不为正或区间少于一个时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常，元素对没有对应函数时 `pair` 抛出该异常。

## 定义 { #definition }

记 $n_k$ 为距离落在从 $r_k$ 到 $r_{k+1}$ 的第 $k$ 个区间内的有序对 $(i, j)$ 数（$j$ 是除 $i$ 本身以外的任意原子或周期镜像），$n^{ab}_k$ 为其中 $i$ 是元素 $a$、$j$ 是元素 $b$ 的对数，则

$$
g(r_k) = \frac{V}{N^2}\, \frac{n_k}{\tfrac{4}{3}\pi\,(r_{k+1}^3 - r_k^3)},
\qquad
g_{ab}(r_k) = \frac{V}{N_a N_b}\, \frac{n^{ab}_k}{\tfrac{4}{3}\pi\,(r_{k+1}^3 - r_k^3)},
$$

其中 $V$ 为盒子体积，$N$ 为原子数，$N_a$ 为元素 $a$ 的原子数；距离为 $r$ 的原子对落在区间 $\lfloor r / \Delta r \rfloor$ 内，$\Delta r = r_{k+1} - r_k$ 为区间宽度，即 `cutoff` 除以 `bins`。偏分布函数按比例 $x_a = N_a / N$ 相加：$g = \sum_{a,b} x_a x_b\, g_{ab}$。体积即盒子体积，沿非周期方向也是如此，此时 $g$ 不趋于 1。

这是 OVITO 的归一化。LAMMPS `compute rdf` 除以 $N(N - 1)$ 而非 $N^2$，同类对除以 $N_a(N_a - 1)$，因此它的值大约大 $N / (N - 1)$ 倍。

## 另见 { #see-also }

- OVITO [Coordination analysis](https://docs.ovito.org/reference/pipelines/modifiers/coordination_analysis.html)。
- LAMMPS [`compute rdf`](https://docs.lammps.org/compute_rdf.html)。

<!-- translated from b0fbe5df78ac -->
