# 键角分布

`BondAngleDistribution` 统计每个原子的化学键之间的夹角，给出总分布以及每种元素三元组的分布。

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

fcc、bcc 和 hcp 三种晶格，各自加 0.05 Å 的随机扰动：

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

*fcc 和 hcp 在 60°、90°、120° 和 180° 处的夹角相同，区别在于只有 hcp 才有的约 109° 和 146° 处的夹角；bcc 有 8 个最近邻，其夹角为 70.5°、109.5° 和 180°。*

对于水，`BondAngleDistribution(cutoffs={("O", "H"): 1.2})` 只保留 O–H 键，`triplet("O", "H", "H")` 给出 H–O–H 键角。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 化学键短于它 |
| `bins` | int32 | 180 | | 0 到 180 度之间等宽区间的个数 |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | 代替 `cutoff`：每对元素 `(a, b)` 一个键长上限，顺序任意；未给出的元素对不成键 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到最大的截断半径；不给时，化学键在找到的同时即被使用，不保存。分项计数和 `cutoffs` 需要 `element` 列。

## 结果 { #results }

返回 `BondAngleResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `angle` | (bins,) float64 | 区间中心（度） |
| `edges` | (bins + 1,) float64 | 区间边界（度） |
| `counts` | (bins,) int64 | 每个区间内的夹角数 |
| `density` | (bins,) float64 | 归一化的计数，对角度（度）积分为 1 |
| `partial` | dict of (str, str, str) to (bins,) int64 | 每个三元组 `(a, b, c)` 的计数：顶点是元素 `a` 的原子，近邻为元素 `b` 和 `c`，按原子序数 `b` 不排在 `c` 之后；各项相加等于 `counts` |
| `triplet(a, b, c)` | (bins,) int64 | 该三元组的计数，`b` 和 `c` 顺序任意 |

## 错误 { #errors }

`cutoff` 和 `cutoffs` 没有恰好给出一个、截断半径不为正、元素未知、`cutoffs` 为空或区间少于一个时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常，给 `cutoffs` 而没有 `element` 列时抛出 `MissingProperty`；三元组没有计数时 `triplet` 抛出 `InvalidParameter`。

## 定义 { #definition }

原子 $i$ 的每两根键 $ij$ 和 $ik$ 给出指向 $j$ 和 $k$ 的矢量之间的夹角 $\theta_{jik}$，计入区间 $\lfloor \theta / \Delta\theta \rfloor$，其中 $\Delta\theta$ 是区间宽度，即 180 度除以 `bins`；有 $n$ 根键的原子给出 $n(n - 1)/2$ 个夹角。化学键连接距离小于其元素对截断半径的原子，包括跨周期边界。

## 另见 { #see-also }

- OVITO [Bond angle distribution](https://docs.ovito.org/reference/pipelines/modifiers/bond_angle_distribution.html)。
- LAMMPS [`compute adf`](https://docs.lammps.org/compute_adf.html)。

<!-- translated from 86a5c591c601 -->
