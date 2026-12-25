# 键取向关联

`BondOrientationalCorrelation` 按两个原子之间的距离给出它们的局部环境彼此转过多少：环境相同且取向一致时（如在同一晶体中）为 1，彼此毫无关系时为 0。它显示多晶中晶体有序能延伸多远，或者玻璃、液体中是否存在这种有序，这是单个原子的 [Steinhardt 参数](steinhardt.md)无法告诉你的。对于数值型性质的关联，用[空间关联函数](spatial-correlation.md)。

```python
import numpy as np
from mdapy.analysis import BondOrientationalCorrelation, SteinhardtParameters
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import plot

# 两种晶粒尺寸的铜，原子位移约 0.1 Å
copper = build_crystal("fcc", 3.615, elements="Cu")
rng = np.random.default_rng(0)
order = BondOrientationalCorrelation(
    SteinhardtParameters((6,), num_neighbors=12), cutoff=30.0, bins=60
)
results = {}
for grains in (8, 64):
    solid = build_polycrystal(copper, 70.0, grains, seed=1)
    shake = rng.normal(scale=0.1, size=(len(solid), 3))
    solid = solid.with_columns(positions=solid["positions"] + shake)
    results[grains] = order.compute(solid)

result = results[8]
result.r  # Å，各区间的中心
result[6]  # 6 阶的关联；也可用 result.correlation[0]
result.pairs  # 每个区间内的原子对数

with plot.style():
    fig, ax = plot.figure("single")
    for grains, found in results.items():
        ax.plot(found.r, found[6], label=f"{grains} grains")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("$G_6(r)$")
    ax.legend()
    plot.save(fig, "images/bond-orientational-correlation", formats=("png",))
```

![多晶中键取向的关联](images/bond-orientational-correlation.png)

*边长 70 Å 盒子中的铜，分为 8 个晶粒和 64 个晶粒，晶粒宽约 35 Å 和 18 Å。随着两个原子越来越少处于同一晶粒，关联下降：64 个晶粒时在约 20 Å 处降到零，8 个晶粒时要到 30 Å 以外。曲线上的凹坑是位于晶体近邻壳层之间的区间，其中的原子对大多有一个原子在晶界上。*

## 参数 { #parameters }

`BondOrientationalCorrelation(parameters=None, *, cutoff=15.0, bins=75)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `parameters` | `SteinhardtParameters` | 6 阶，`voronoi=True, weighted=True` | | 阶数，以及原子的哪些近邻构成它的环境：见 [Steinhardt 参数](steinhardt.md#parameters)；不带 `average` 和 `solid` |
| `cutoff` | float64 | 15 | Å | 两个原子间的最大距离；可以超过盒子 |
| `bins` | int32 | 75 | | 等宽区间的个数 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。`neighbors` 是构成环境所用的近邻，与 `SteinhardtParameters` 接收的相同；`cutoff` 以内的原子对在找到的同时即求和，不保存。

以 Voronoi 面确定近邻适合玻璃或液体，那里没有某个距离或数目能区分近邻与非近邻；对于密排晶体，取 12 个最近邻同样好，而且更快。

## 结果 { #results }

返回 `BondOrientationalCorrelationResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `r` | (bins,) float64 | 区间中心（Å） |
| `edges` | (bins + 1,) float64 | 区间边界（Å） |
| `correlation` | (degrees, bins) float64 | 每个阶数的关联 $G_l(r)$；没有原子对的区间为 NaN，对所有原子都为零的阶数（如 fcc 中的奇数阶）也为 NaN |
| `pairs` | (bins,) int64 | 每个区间内的原子对数，每对只计一次 |
| `degrees` | tuple of int32 | 每一行对应的阶数；`result[6]` 是 6 阶那一行 |

**噪声。** 对于取向随机的环境，当一个区间内有 $n$ 个原子对时，$G_l$ 在 0 附近的涨落约为 $1/\sqrt{(2l+1)\,n}$；相邻原子协同运动时涨落更大。

**不给出关联长度。** 关联长度取决于拟合从哪里开始、拟合什么曲线，在玻璃中可相差两倍或更多；引用它时须同时给出这两项。

## 错误 { #errors }

当 `parameters` 不是 `SteinhardtParameters`、或带有 `average` 或 `solid`，以及 `cutoff` 或 `bins` 不为正时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常；访问未计算的阶数时 `result[l]` 抛出 `KeyError`。

## 定义 { #definition }

记 $q_{lm}(i)$ 为原子 $i$ 各键的球谐函数对其近邻取平均的值，与 [Steinhardt 参数](steinhardt.md#definition)相同，则

$$
G_l(r) = \frac{\left\langle \sum_{m=-l}^{l} q_{lm}(i)\, q_{lm}(j)^* \right\rangle_{r_{ij} \in \text{bin}}}
{\left\langle \sum_{m=-l}^{l} \lvert q_{lm}(i) \rvert^2 \right\rangle_i} ,
$$

分子是对距离落在该区间内的原子对（含周期镜像）取平均，分母是对所有原子取平均。对 $m$ 的求和在整个体系旋转时不变。在只有 $q_l$ 大的原子才有的距离处，$G_l$ 可以大于 1；环境彼此反向转动时它为负。

这就是 [Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012) 的函数，以其在 $r = 0$ 处的值归一化；他们先把每个原子的球谐函数与其近邻的取平均，并指出不做这一步平均的原始值（此处所用）给出相近的结果。

!!! quote "请引用"
    [Steinhardt et al. (1983)](../reference/references.md#steinhardt1983) 和 [Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012)。

## 另见 { #see-also }

- [Steinhardt 参数](steinhardt.md)，含近邻之间的类固体键。
- freud [`CorrelationFunction`](https://freud.readthedocs.io/en/latest/modules/density.html#freud.density.CorrelationFunction)，一次处理一个分量。

<!-- translated from 87f173733ef7 -->
