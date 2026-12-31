# 电子衍射 { #electron-diffraction }

透射电子显微镜的选区电子衍射（SAED）显示薄样品沿电子束方向的结构。晶体给出由斑点组成的花样，每一组几乎平行于电子束的晶面对应一个斑点。液体和玻璃给出圆环。缺陷、孪晶、应变和新相会产生各自的斑点和条纹。

在 MDAPY 中，`ElectronDiffraction` 类对周期性体系计算这种花样。它取盒子的倒格矢中位于电子束的 Ewald 球上的那些，并以电子散射因子作为每个原子的权重。

下面的例子计算 300 K 的铜沿 [001] 和 [111] 的花样，以及 2000 K 的液态铜的花样：

```python
import numpy as np
from mdapy.analysis import ElectronDiffraction
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, ensemble="npt", temperature=300, pressure=0.0)
    solid = md.system
with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
    md.velocities(4000, seed=1)
    md.run(3000, ensemble="npt", temperature=2000, pressure=0.0)
    md.run(1000, ensemble="nvt", temperature=2000, save_every=100)
    liquid = md.frames[1:]

# 一个足够厚的壳层，以纳入因球面弯曲而偏离的斑点
along_001 = ElectronDiffraction((0, 0, 1), thickness=0.08)
along_111 = ElectronDiffraction((1, 1, 1), thickness=0.08)
first, second = along_001.compute(solid), along_111.compute(solid)
# 同一盒子的各帧有相同的矢量：它们的强度可取平均
frames = [along_001.compute(frame) for frame in liquid]
mean = np.mean([frame.intensity for frame in frames], axis=0)
shown = [(first, first.intensity), (second, second.intensity), (frames[0], mean)]
titles = ("[001]", "[111]", "liquid")

with plot.style():
    fig, axes = plot.figure("double", 60, ncols=3)
    for ax, (pattern, intensity), title in zip(axes, shown, titles):
        keep = pattern.hkl.any(axis=1)  # 除透射束外的全部
        x, y = pattern.plane[keep].T
        level = np.sqrt(intensity[keep] / intensity[keep].max())
        order = np.argsort(level)
        ax.set_facecolor("black")
        ax.scatter(x[order], y[order], s=2 + 30 * level[order], c=level[order],
                   cmap="gray", vmin=0, vmax=1, linewidths=0)  # fmt: skip
        ax.set(xlim=(-1.7, 1.7), ylim=(-1.7, 1.7), xticks=[], yticks=[], title=title)
        ax.set_aspect("equal")
    plot.save(fig, "images/electron-diffraction", formats=("png",))
```

![铜沿两个晶带轴的电子衍射花样和液态铜的花样](images/electron-diffraction.png)

*200 kV 下的花样，范围到 1/d = 1.7 1/Å。每个斑点的大小和亮度表示相应矢量的强度的平方根。左：300 K 的铜，沿 [001]。{200} 晶面的斑点位于 1/d = 0.55 1/Å，{220} 的斑点位于 0.78 1/Å。中：铜，沿 [111]。{220} 的斑点构成内层的六边形，{422} 的斑点位于 1.34 1/Å，构成外层的六边形。右：液体，对十帧取平均，散射成一个圆环。*

圆环的强度在 0.45 1/Å 处最大。散射因子随 K 增大而减小。如果把强度除以它的平方，峰就在 0.47 1/Å 处，即 q = 2.95 1/Å，这是液体结构因子的第一个峰。

**选择厚度。** 200 kV 电子的波长是 0.0251 Å，所以 Ewald 球的半径 1/λ = 40 1/Å，球面几乎是平的。但它仍会弯离完美晶体的斑点所在的平面，在 K = 1.7 1/Å 处偏离 λK²/2 = 0.036 1/Å。`thickness` 取默认值 0.01 1/Å 时，只有距中心约 0.6 1/Å 以内的斑点位于球面附近的壳层中。较厚的壳层，例如例子中的 0.08 1/Å，也包括更远的斑点。在实际的实验中，样品厚度有限会产生同样的效果。

## 参数 { #parameters }

`ElectronDiffraction(zone_axis=(0, 0, 1), voltage=200.0, k_max=1.7, thickness=0.01)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `zone_axis` | float64 的元组 | (0, 0, 1) | | 从样品指向电子源的方向，用直角坐标表示；电子束沿相反方向传播 |
| `voltage` | float64 | 200.0 | kV | 电子的加速电压，它决定波长 |
| `k_max` | float64 | 1.7 | 1/Å | 矢量的最大长度，对最小的面间距 d 即 1/d；最大为 4，散射因子的数据到此为止 |
| `thickness` | float64 | 0.01 | 1/Å | Ewald 球面附近的壳层的厚度；位于壳层中的矢量算作在球面上 |

`compute(system, *, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[其他分析](index.md#parameters)相同。体系需要有 `element` 列。盒子可以是任何形状，但在每个方向上都必须是周期性的。

**用时。** 用时与原子数和壳层中的矢量数之积成正比。对于体积为 $V$（Å³）的盒子，矢量数约为 $\pi k_\text{max}^2 \times$ `thickness` $\times V$。

## 结果 { #results }

`compute` 返回 `ElectronDiffractionResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `k` | (M, 3) float64 | 壳层中的矢量，用直角坐标表示（1/Å），不含因子 2π，所以面间距为 d 的斑点位于 1/d 处；原点处的透射束也包括在内 |
| `hkl` | (M, 3) int32 | 每个矢量在盒子的倒易点阵中的指数 |
| `intensity` | (M,) float64 | 每个矢量的强度，按每个原子计（Å²） |
| `plane` | (M, 2) float64 | 每个矢量沿花样的两个轴的分量（1/Å） |
| `axes` | (2, 3) float64 | 花样平面的两个单位矢量。第一个取第一个不沿晶带轴的盒子矢量，并使它垂直于晶带轴。第二个是晶带轴与第一个的叉积 |
| `zone_axis` | (3,) float64 | 晶带轴的单位矢量 |
| `wavelength` | float64 | 电子的波长（Å） |

`hkl` 是对盒子而言的，不是对晶体的晶胞而言的。如果盒子由 $n_1 \times n_2 \times n_3$ 个晶胞组成，`hkl / (n1, n2, n3)` 就是斑点相对晶胞的指数。

[`mdapy.elements`](../reference/api/utilities.md) 中有这些散射因子，即 `electron_form_factors(elements, q)`。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- 晶带轴不是三个有限的数，或者为零；
- `voltage` 或 `thickness` 不是正数；
- `k_max` 不是正数，或者大于 4 1/Å。

如果体系没有 `element` 列，`compute` 会抛出 `MissingProperty`。如果盒子不是在每个方向上都有周期性，或者某种元素没有散射因子，它会抛出 `InvalidParameter`。

## 定义 { #definition }

盒子的倒格矢是 $\mathbf K = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$，其中 $h$、$k$ 和 $l$ 是整数，$\mathbf b_i$ 是盒子的倒易矢量（$\mathbf a_i \cdot \mathbf b_j = \delta_{ij}$）。满足 $|\mathbf K| < k_\text{max}$ 和下式的矢量属于花样：

$$
\Big|\, \big|\mathbf K - \hat{\mathbf z} / \lambda\big| - 1/\lambda \,\Big| <
t / 2,
$$

其中 $\hat{\mathbf z}$ 是晶带轴，$t$ 是厚度。它的散射强度为

$$
I(\mathbf K) = \frac{1}{N} \Big| \sum_j f_j(s)\, e^{2\pi i \mathbf K \cdot
\mathbf r_j} \Big|^2, \qquad s = \frac{|\mathbf K|}{2} = \frac{\sin\theta}{\lambda},
$$

其中 $f_j$ 是原子 $j$ 的电子散射因子（[Peng 等 1996](../reference/references.md#peng1996)）。这是运动学强度，即每个电子只散射一次。[透射电子显微术](electron-microscopy.md)则包含多次散射。电子经电压 $U$ 加速后，波长由相对论公式 $\lambda = h / \sqrt{2 m_e e U (1 + eU / 2 m_e c^2)}$ 给出。

所用的方法见 [Coleman、Spearot 和 Capolungo (2013)](../reference/references.md#coleman2013)。LAMMPS 的 `compute saed` 使用相同的散射因子；对于正交盒子，它使用的矢量也相同，它的 `dR_Ewald` 相当于这里厚度的一半。两者的结果在舍入误差内一致。

!!! quote "请引用"
    散射因子引用 [Peng 等 (1996)](../reference/references.md#peng1996)，方法引用 [Coleman、Spearot 和 Capolungo (2013)](../reference/references.md#coleman2013)。

## 另见 { #see-also }

- [透射电子显微术](electron-microscopy.md)计算随厚度变化的花样、会聚束花样和像。
- [粉末衍射](powder-diffraction.md)计算粉末的 X 射线或中子衍射图。

<!-- translated from f80e02bd01fd -->
