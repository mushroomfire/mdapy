# 电子衍射 { #electron-diffraction }

`mdapy.analysis.ElectronDiffraction(zone_axis=(0, 0, 1), voltage=200.0,
k_max=1.7, thickness=0.01)` 给出周期体系的选区电子衍射（SAED）图样：盒子的倒易点阵矢量中落在沿晶带轴入射束的 Ewald 球上的那些所产生的散射，每个原子按其电子散射因子加权。晶体显示平行于电子束的晶面的斑点，液体或玻璃显示环，缺陷、孪晶、应变和新相则有各自的斑点和条纹，与透射电子显微镜中一样。

300 K 的铜沿 [001] 和 [111]，以及 2000 K 的液态铜：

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

![铜沿两个晶带轴的电子衍射图样和液态铜的图样](images/electron-diffraction.png)

*300 K、200 kV 下的铜，每个矢量强度的平方根表示为其斑点的大小和亮度，范围到 1/d = 1.7 1/Å。沿 [001]，{200} 晶面的斑点位于 1/d = 0.55 1/Å，{220} 的位于 0.78；沿 [111]，{220} 斑点构成内层六边形，位于 1.34 的 {422} 斑点构成外层。液体（十帧平均）散射成一个环，强度在 0.45 1/Å 处最高；除以随 K 下降的散射因子平方后，峰在 0.47 1/Å 处，即 q = 2.95 1/Å，为该液体结构因子的第一峰。*

200 kV 电子束的波长为 0.0251 Å，因此半径 1/λ = 40 1/Å 的 Ewald 球几乎是平的；但它仍偏离完美晶体斑点所在的平面，在 K = 1.7 1/Å 处偏离 λK²/2 = 0.036 1/Å。用默认的 `thickness` 0.01 1/Å 时，只有距中心约 0.6 1/Å 以内的斑点落在壳层上；更厚的壳层（如上面的 0.08）能纳入更外侧的斑点，这与实际样品有限厚度的作用相同。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `zone_axis` | tuple of float64 | (0, 0, 1) | | 从样品指向电子源的笛卡尔方向；电子束沿反方向 |
| `voltage` | float64 | 200.0 | kV | 电子的加速电压，决定其波长 |
| `k_max` | float64 | 1.7 | 1/Å | 矢量的最大长度，即最细面间距 d 的 1/d；至多为 4（散射因子的适用范围） |
| `thickness` | float64 | 0.01 | 1/Å | Ewald 球周围壳层的厚度，矢量落在其内即算在球上 |

`compute(system, *, progress=None, cancel=None)` 需要 `element` 列和各方向周期的任意形状的盒子。其代价是壳层上的矢量数（体积 $V$（Å³）的盒子约为 $\pi k_\text{max}^2 \times$ `thickness` $\times V$）乘以原子数。

## 结果 { #results }

返回 `ElectronDiffractionResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `k` | (M, 3) float64 | 壳层上的矢量，笛卡尔坐标，单位 1/Å，不含因子 2π，面间距 d 的斑点位于 1/d；其中包括原点处的透射束 |
| `hkl` | (M, 3) int32 | 每个矢量在盒子倒易点阵上的指数 |
| `intensity` | (M,) float64 | 每个矢量的每原子强度（Å²） |
| `plane` | (M, 2) float64 | 每个矢量沿图样两个轴的分量（1/Å） |
| `axes` | (2, 3) float64 | 图样平面的单位矢量：第一个不沿晶带轴的盒子矢量（取其垂直于晶带轴的分量），然后是晶带轴与它的叉积 |
| `zone_axis` | (3,) float64 | 晶带轴的单位矢量 |
| `wavelength` | float64 | 电子波长（Å） |

盒子的矢量为其中晶体的斑点编号：对 $n_1 \times n_2 \times n_3$ 个晶胞的盒子，`hkl / (n1, n2, n3)` 给出斑点在晶胞中的指数。[`mdapy.elements`](../reference/api/utilities.md) 提供散射因子 `electron_form_factors(elements, q)`。

## 错误 { #errors }

晶带轴不是三个有限数或为零、电压或厚度不为正，以及 `k_max` 不为正或超过 4 1/Å 时，`ElectronDiffraction` 抛出 `InvalidParameter`；没有 `element` 列时 `compute` 抛出 `MissingProperty`，盒子非周期时抛出 `InvalidParameter`。

## 定义 { #definition }

盒子的每个矢量 $\mathbf K = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$（$h$、$k$、$l$ 为整数，$\mathbf b_i$ 为其倒易矢量，$\mathbf a_i \cdot \mathbf b_j = \delta_{ij}$）在满足 $|\mathbf K| < k_\text{max}$ 和

$$
\Big|\, \big|\mathbf K - \hat{\mathbf z} / \lambda\big| - 1/\lambda \,\Big| <
t / 2,
$$

时落在图样上，其中 $\hat{\mathbf z}$ 为晶带轴，$t$ 为厚度，其散射为

$$
I(\mathbf K) = \frac{1}{N} \Big| \sum_j f_j(s)\, e^{2\pi i \mathbf K \cdot
\mathbf r_j} \Big|^2, \qquad s = \frac{|\mathbf K|}{2} = \frac{\sin\theta}{\lambda},
$$

即单次散射的运动学强度，$f_j$ 为原子 $j$ 的电子散射因子（[Peng et al. 1996](../reference/references.md#peng1996)）。经电压 $U$ 加速的电子波长取相对论值 $\lambda = h / \sqrt{2 m_e e U (1 + eU / 2 m_e c^2)}$。这是 [Coleman, Spearot and Capolungo (2013)](../reference/references.md#coleman2013) 的方法；LAMMPS 的 `compute saed` 对正交盒子取同样的矢量（其 `dR_Ewald` 为厚度的一半）和同样的散射因子，两者在舍入误差内一致。

!!! quote "请引用"
    散射因子引 [Peng et al. (1996)](../reference/references.md#peng1996)，方法引 [Coleman, Spearot and Capolungo (2013)](../reference/references.md#coleman2013)。

<!-- translated from e6d2d3d749de -->
