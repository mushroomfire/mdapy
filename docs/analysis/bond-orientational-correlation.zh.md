# 键取向关联

键取向关联表示晶体的有序延伸多远。它比较两个原子周围的键的方向，给出这种一致程度随两者距离的变化。如果两个原子周围的环境相同，取向也相同，例如在同一个晶体中，它就是 1；如果两者没有联系，它就是 0。单个原子的 [Steinhardt 参数](steinhardt.md)给不出这一点，因为它们与取向无关。

可以用它来衡量多晶中的有序延伸多远，或者判断玻璃和液体中有没有这种有序。如果要计算的性质是一个数，请使用[空间关联函数](spatial-correlation.md)。

在 MDAPY 中它是 `BondOrientationalCorrelation` 类：

```python
import numpy as np
from mdapy.analysis import BondOrientationalCorrelation, SteinhardtParameters
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import plot

# 晶粒有两种尺寸的铜，原子偏移约 0.1 Å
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

*边长 70 Å 的盒子中铜多晶的关联，一种有 8 个晶粒，宽约 35 Å，另一种有 64 个晶粒，宽约 18 Å。它随距离下降，因为相距较远的两个原子较少在同一个晶粒中。有 64 个晶粒时，它在约 20 Å 处降到零。有 8 个晶粒时，在 30 Å 处仍约为 0.1。曲线凹下去的地方，是完美晶体中近邻很少或没有近邻的距离，所以那里的原子对大多有一个原子在晶界上。*

## 参数 { #parameters }

`BondOrientationalCorrelation(parameters=None, *, cutoff=15.0, bins=75)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `parameters` | `SteinhardtParameters` | 6 阶，`voronoi=True, weighted=True` | | 阶数，以及用哪些近邻来定义原子周围的环境，见 [Steinhardt 参数](steinhardt.md#parameters)；不能使用 `average` 和 `solid` |
| `cutoff` | float64 | 15 | Å | 两个原子之间的最大距离；可以大于盒子 |
| `bins` | int32 | 75 | | 从 0 到 `cutoff` 等分成多少个区间 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。传入的近邻列表只用来确定原子周围的环境，必须与 `SteinhardtParameters` 相符。`cutoff` 以内的原子对总是由 MDAPY 自己搜索，而且不保存。

**选用哪些近邻。** 在玻璃或液体中，没有哪个距离或个数能把近邻与其他原子分开。默认使用隔着 Voronoi 胞的面相对的近邻，适合这类体系。在密堆积晶体中，12 个最近邻同样好用，而且更快。

## 结果 { #results }

`compute` 返回 `BondOrientationalCorrelationResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `r` | (bins,) float64 | 各区间的中心（Å） |
| `edges` | (bins + 1,) float64 | 各区间的边界（Å） |
| `correlation` | (degrees, bins) float64 | 每个阶数的关联 $G_l(r)$；没有原子对的区间为 NaN；如果某个阶数对所有原子都为零，例如 fcc 中的奇数阶，也为 NaN |
| `pairs` | (bins,) int64 | 每个区间中有多少个原子对，每对只计一次 |
| `degrees` | int32 元组 | 每一行的阶数；`result[6]` 是 6 阶的那一行 |

**噪声。** 如果各处环境的取向是随机的，$G_l$ 就在 0 附近涨落，幅度约为 $1/\sqrt{(2l+1)\,n}$，其中 $n$ 是一个区间中的原子对数。如果相邻的原子一起运动，涨落更大。

**不给出关联长度。** 结果中没有关联长度。这个长度取决于用什么曲线拟合，以及从多大的距离开始拟合，在玻璃中可以相差两倍或更多。如果要发表关联长度，请把这两点都写明。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `parameters` 不是 `SteinhardtParameters`，或者使用了 `average` 或 `solid`；
- `cutoff` 不是正的有限数；
- `bins` 不是正整数。

如果近邻列表不合适，`compute` 会抛出该异常。如果没有计算过阶数 $l$，`result[l]` 会抛出 `KeyError`。

## 定义 { #definition }

设 $q_{lm}(i)$ 是原子 $i$ 的各个键的球谐函数对它的近邻取的平均，与 [Steinhardt 参数](steinhardt.md#definition)相同。关联为

$$
G_l(r) = \frac{\left\langle \sum_{m=-l}^{l} q_{lm}(i)\, q_{lm}(j)^* \right\rangle_{r_{ij} \in \text{bin}}}
{\left\langle \sum_{m=-l}^{l} \lvert q_{lm}(i) \rvert^2 \right\rangle_i} ,
$$

分子对距离 $r_{ij}$ 落在这个区间中的原子对取平均，包括周期镜像。分母对所有原子取平均。

整个体系旋转时，对 $m$ 的求和不变。如果在某个距离处，只有 $q_l$ 较大的原子才有近邻，$G_l$ 就可能大于 1。如果两个原子周围的键在方向上彼此错开，它就是负的。

这就是 [Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012) 的函数，用它在 $r = 0$ 处的值归一化。他们先把每个原子的球谐函数与各近邻的球谐函数一起取平均。MDAPY 使用没有这样平均的球谐函数，据他们说，结果相近。

!!! quote "请引用"
    [Steinhardt et al. (1983)](../reference/references.md#steinhardt1983) 和 [Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012)。

## 另见 { #see-also }

- [Steinhardt 参数](steinhardt.md)还统计近邻之间的类固体键。
- freud 用 [`CorrelationFunction`](https://freud.readthedocs.io/en/latest/modules/density.html#freud.density.CorrelationFunction) 每次计算一个分量。

<!-- translated from 4f48955bd10c -->
