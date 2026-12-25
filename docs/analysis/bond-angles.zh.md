# 键角分布

键角分布表示一个原子的各个键之间成多大的角度。在晶体中，键角集中在几个确定的值上，这些值取决于晶体结构，例如在 fcc 中是 60°、90°、120° 和 180°。在分子或网络玻璃中，键角反映成键单元的形状。

在 MDAPY 中它是 `BondAngleDistribution` 类。它给出所有键角的分布，也分别给出每种三元素组合的分布：

```python
import numpy as np
from mdapy.analysis import BondAngleDistribution
from mdapy.build import build_crystal

# 由 3 x 3 x 3 个立方晶胞构成的 fcc 铜
system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))

angles = BondAngleDistribution(cutoff=3.0, bins=180).compute(system)
# 每个原子在 60、90、120 和 180 度处分别有 24、12、24 和 6 个夹角
angles.angle, angles.counts
angles.triplet("Cu", "Cu", "Cu")  # 以 Cu 为顶点、两个 Cu 近邻之间的夹角
```

下一个例子画出 fcc、hcp 和 bcc 晶体的键角分布，其中的原子偏移约 0.05 Å：

```python
from mdapy.build import build_crystal
from mdapy.visualization import plot

rng = np.random.default_rng(0)
crystals = {
    "fcc": (build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5)), 3.0),
    "bcc": (build_crystal("bcc", 2.87, elements="Fe", repeat=(6, 6, 6)), 2.7),
    "hcp": (build_crystal("hcp", 3.21, elements="Mg", repeat=(6, 6, 4)), 3.6),
}
with plot.style():
    fig, ax = plot.figure("single")
    for name, (crystal, cutoff) in crystals.items():
        shaken = crystal.with_columns(
            positions=crystal["positions"] + rng.normal(0, 0.05, (len(crystal), 3))
        )
        result = BondAngleDistribution(cutoff=cutoff, bins=180).compute(shaken)
        ax.plot(result.angle, result.density, label=name)
    ax.set_xlabel("Bond angle (°)")
    ax.set_ylabel("Density (1/°)")
    ax.legend(frameon=False)
    plot.save(fig, "images/bond-angles", formats=("png",))
```

![fcc、bcc 和 hcp 的键角](images/bond-angles.png)

*略微无序的 fcc、bcc 和 hcp 晶体中的键角。fcc 和 hcp 都有 60°、90°、120° 和 180° 的键角，而只有 hcp 还有 109° 和 146° 附近的键角。bcc 的每个原子有 8 个最近邻，键角为 70.5°、109.5° 和 180°。*

如果只想统计某些元素之间的键，就为每对元素分别指定截断半径。对于水，`BondAngleDistribution(cutoffs={("O", "H"): 1.2})` 只使用 O–H 键，结果的 `triplet("O", "H", "H")` 就是 H–O–H 键角。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 两个原子的距离小于它时成键 |
| `bins` | int32 | 180 | | 从 0 到 180 度等分成多少个区间 |
| `cutoffs` | dict，从 (str, str) 到 float64 | `None` | Å | 代替 `cutoff`，为每对元素 `(a, b)` 指定一个键长，顺序任意；没有给出的元素对永远不成键 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它的截断半径不能小于分析中最大的截断半径。`cutoffs` 和每种三元素组合的计数都需要 `element` 列。

## 结果 { #results }

`compute` 返回 `BondAngleResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `angle` | (bins,) float64 | 各区间的中心（度） |
| `edges` | (bins + 1,) float64 | 各区间的边界（度） |
| `counts` | (bins,) int64 | 每个区间中有多少个键角 |
| `density` | (bins,) float64 | 归一化后的计数，对角度（以度为单位）的积分为 1 |
| `partial` | dict，从 (str, str, str) 到 (bins,) int64 | 每种组合 `(a, b, c)` 的计数：顶点是元素 `a` 的原子，两个近邻是元素 `b` 和 `c`，`b` 的原子序数不大于 `c` 的；它们相加等于 `counts`；没有 `element` 列时为空 |
| `triplet(a, b, c)` | (bins,) int64 | 这种组合的计数，`b` 和 `c` 的顺序任意 |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `cutoff` 和 `cutoffs` 都没有给出，或者两个都给出了；
- 某个截断半径不为正；
- `cutoffs` 为空，或者其中有未知的元素；
- `bins` 小于 1。

如果近邻列表不合适，`compute` 会抛出 `InvalidParameter`。如果使用了 `cutoffs`，而体系没有 `element` 列，则抛出 `MissingProperty`。如果结果中没有这三种元素的计数，`triplet` 会抛出 `InvalidParameter`。

## 定义 { #definition }

两个原子的距离小于它们这对元素的截断半径时成键，跨过周期边界也算。原子 $i$ 的每两个键 $ij$ 和 $ik$ 构成一个角 $\theta_{jik}$，即由 $i$ 指向 $j$ 和 $k$ 的两个矢量之间的夹角。因此，有 $n$ 个键的原子有 $n(n - 1)/2$ 个键角。

角度 $\theta$ 计入区间 $\lfloor \theta / \Delta\theta \rfloor$，其中 $\Delta\theta$ 是区间的宽度，等于 180 度除以 `bins`。180° 的角计入最后一个区间。

## 另见 { #see-also }

- [键长分布](bond-lengths.md)统计键的长度。
- OVITO 中同样的分析是 [Bond angle distribution](https://docs.ovito.org/reference/pipelines/modifiers/bond_angle_distribution.html)。
- LAMMPS 中是 [`compute adf`](https://docs.lammps.org/compute_adf.html)。

<!-- translated from c5efe3dc5858 -->
