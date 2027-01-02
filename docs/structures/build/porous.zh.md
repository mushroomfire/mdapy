# 纳米多孔结构 { #nanoporous-structures }

金银合金脱去银之类的脱合金处理会得到纳米多孔金属，其中由细韧带构成的固体和韧带之间的孔隙都贯穿整个样品。`build_porous` 从任意固体构建这样的双连续结构：保留周期场取值最低处的原子，删除其余原子。固体可以是晶体、[多晶](polycrystals.md)或玻璃。

```python
import numpy as np
from mdapy.analysis import ClusterAnalysis, SurfaceMesh
from mdapy.build import build_crystal, build_porous

gold = build_crystal(
    "fcc", 4.08, elements="Au", repeat=(40, 40, 40)
)  # 边长 163 Å 的立方体
porous = build_porous(gold, 0.3, 50.0, seed=1)  # 30 % 的原子，波长 50 Å
len(porous) / len(gold)  # 0.3

mesh = SurfaceMesh(radius=4.0).compute(porous)
mesh.area / porous.box.volume  # 1/Å，单位体积的表面积
```

原子只会被删除，不会移动。计算结构的性质之前，要先弛豫结构或做分子动力学模拟。

固体分数较低时（约 0.2 及以下），固体的小块部分可能与其余部分脱开。[团簇分析](../../analysis/clusters.md)能找出它们，之后保留最大的一块：

```python
sparse = build_porous(gold, 0.15, 50.0, seed=3)
cluster = ClusterAnalysis(cutoff=3.2).compute(sparse).cluster
sparse = sparse.filter(cluster == 0)  # 只保留最大的一块
```

## 随机场与周期曲面 { #random-field-and-periodic-surfaces }

默认的场是若干平面波之和，这些平面波适配周期盒子，波长接近 `wavelength`，相位随机。这就是 Cahn 的调幅分解（spinodal）结构模型，所得结构没有长程有序。设 `surface="gyroid"`、`"schwarz_p"` 或 `"schwarz_d"` 时，场改为周期极小曲面的三角函数近似，`wavelength` 则是其立方晶胞的边长：

```python
from mdapy.visualization import render, write_png

pictures = [
    render(porous, width=500, height=500),
    render(build_porous(gold, 0.5, 50.0, seed=1), width=500, height=500),
    render(build_porous(gold, 0.3, 80.0, surface="gyroid"), width=500, height=500),
]
write_png("images/porous.png", np.hstack(pictures))
```

![纳米多孔金与 gyroid 结构](images/porous.png)

*左：由随机场得到的固体分数为 0.3 的纳米多孔金。中：同一个场，固体分数为 0.5，固体和孔隙看起来相似。右：固体分数为 0.3 的 gyroid 结构。*

## 参数 { #parameters }

`build_porous(system, solid_fraction, wavelength, *, surface="random", seed=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 固体，盒子三个方向都是周期的，可以是三斜盒子 |
| `solid_fraction` | float64 | | | 保留的原子比例，在 0 和 1 之间 |
| `wavelength` | float64 | | Å | 随机场的波长，或周期曲面立方晶胞的边长；韧带和孔隙随它增大 |
| `surface` | str | `"random"` | | `"random"`、`"gyroid"`、`"schwarz_p"` 或 `"schwarz_d"` |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 随机场的种子；周期曲面没有随机性 |

**盒子。** 随机场要求周期盒子在该波长附近至少有 12 个波矢。各边长都不小于 3 个波长的盒子满足这一要求。较小的体系先用 [`replicate`](transform.md) 扩胞。盒子越大，结构越有代表性。周期曲面在每个盒子矢量方向上使用整数个晶胞，个数是最接近“边长除以 `wavelength`”的整数，至少为 1。

**分子。** 有 `molecule` 列时，每个分子按其中心处的场值整体保留或删除，保留的原子数与要求的数目最多相差半个分子。分子的长度必须小于盒子的一半。

## 结果 { #results }

`build_porous` 返回一个 `System`，包含保留下来的原子及它们的列，原子顺序和盒子不变。[拓扑](../topology.md)中原子全部保留的项继续存在。没有分子时，原子数等于 `solid_fraction` 乘以 `system` 的原子数，四舍五入到整数。

## 错误 { #errors }

遇到下面几种情况，`build_porous` 抛出 `InvalidParameter`：

- 盒子不是三个方向都周期，或体系中没有原子；
- `solid_fraction` 不在 0 和 1 之间；
- `wavelength` 不大于原子间平均距离的两倍；
- 盒子中可供随机场使用的波矢太少；
- `surface` 不是上述四个名称之一。

## 定义 { #definition }

**随机场。** 设周期盒子的波矢为 $\mathbf k_1, \dots, \mathbf k_M$，随机相位为 $\varphi_i$，位置 $\mathbf r$ 处的场为

$$
f(\mathbf r) = \sqrt{\frac{2}{M}} \sum_{i=1}^{M}
\cos(\mathbf k_i \cdot \mathbf r + \varphi_i) .
$$

所取波矢的长度与 $q_0 = 2\pi / \lambda$ 最多相差 10 %，其中 $\lambda$ 即 `wavelength`；每对 $\mathbf k$ 和 $-\mathbf k$ 只取一个。超过 256 个时，从中随机抽取 256 个。场在盒子内的均值为 0、方差为 1；波的数目很多时，场值服从高斯分布。

**水平值。** 保留 $f(\mathbf r) < \ell$ 的原子，水平值 $\ell$ 的选取使保留原子的比例等于 `solid_fraction`（记作 $\phi$）。对高斯场，这个水平值接近 $\sqrt 2\, \operatorname{erf}^{-1}(2\phi - 1)$。它由原子处的场值确定，因此原子比例是精确的。

**表面积。** 对波矢长度为 $q_0$ 的高斯场，曲面 $f = \ell$ 单位体积的面积为

$$
\frac{S}{V} = \frac{2 q_0}{\pi \sqrt 3} \exp\left(-\frac{\ell^2}{2}\right) ,
$$

固体分数为一半时约为 $2.3 / \lambda$。经过最外层原子中心的表面网格，面积略小。

**周期曲面。** 令 $x$、$y$、$z$ 等于 $2\pi$ 乘以晶胞个数再乘以分数坐标，各场为

| `surface` | 场 |
|---|---|
| `"gyroid"` | $\sin x \cos y + \sin y \cos z + \sin z \cos x$ |
| `"schwarz_p"` | $\cos x + \cos y + \cos z$ |
| `"schwarz_d"` | $\sin x \sin y \sin z + \sin x \cos y \cos z + \cos x \sin y \cos z + \cos x \cos y \sin z$ |

固体分数为一半时水平值为 0，即近似的极小曲面。盒子不是立方时，曲面随盒子一起被拉伸或剪切。

!!! quote "请引用"
    随机场请引用 [Cahn (1965)](../../reference/references.md#cahn1965) 和 [Soyarslan 等 (2018)](../../reference/references.md#soyarslan2018)。

## 另见 { #see-also }

- [表面网格](../../analysis/surface-mesh.md)测量固体的表面积和体积，并找出孔隙。
- [多晶与孪晶](polycrystals.md)构建由晶粒组成的固体，供挖孔使用。

<!-- translated from afbbc76af233 -->
