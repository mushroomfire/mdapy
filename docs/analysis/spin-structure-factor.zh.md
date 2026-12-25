# 自旋结构因子 { #spin-structure-factor }

`SpinStructureFactor` 给出轨迹中的磁矩在盒子各波矢处如何运动：磁矩的动态结构因子 S(q, ν)，即中子测量的量。它的谱线是运行温度下的自旋波（磁振子）及其宽度。它接收[自旋-晶格动力学](../simulation/spin-lattice.md)的帧，或任何把磁矩写为矢量的程序的帧。

一个铁磁体和一个反铁磁体（同一晶体，最近邻交换作用反号），温度 20 K。这里原子固定不动；运动的原子不需要别的处理：

```python
import numpy as np

from mdapy.analysis import SpinStructureFactor, WaveVectors
from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian
from mdapy.properties.phonons import primitive_cell
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, SpinLangevin

a, moment = 2.87, 2.2  # Å、μB
crystal = build_crystal("bcc", a, elements="Fe", repeat=(6, 6, 6))  # 432 个原子
cell = primitive_cell(build_crystal("bcc", a, elements="Fe"))
waves = WaveVectors.path(crystal, cell, "bcc", symmetry=True)
corner = np.round(2 * crystal["positions"][:, 0] / a) % 2 == 0  # 一个亚晶格
hold = Hold(np.ones(len(crystal), dtype=bool))

results = {}
for name, first in (("ferromagnet", 0.002), ("antiferromagnet", -0.002)):
    # 第一、第二近邻的 J（eV），及其距离（Å）
    spins = SpinHamiltonian(([a * np.sqrt(3) / 2, a], [first, 0.001]), 3.0)
    up = np.where(corner | (first > 0), moment, -moment)
    start = crystal.with_columns(magmoms=np.outer(up, [0, 0, 1]))
    analysis = SpinStructureFactor(waves, resolution=1.0, axis=(0, 0, 1))
    with MolecularDynamics(start, spins, timestep=0.002) as md:
        bath = SpinLangevin(20, 0.1, seed=1)
        md.run(500, controls=[hold, bath])  # 热浴设定温度
        frames = md.iterate(2000, save_every=5, controls=[hold])  # 然后撤去热浴
        results[name] = analysis.compute(frames)

results["ferromagnet"].transverse  # （波矢, 频率），单位 μB²/THz
```

同一交换作用下线性自旋波理论的谱线：

```python
from mdapy.visualization import plot

corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
near, far = a / 2 * corners, a * np.concatenate([np.eye(3), -np.eye(3)])
j1 = 2 * np.cos(waves.q @ near.T).sum(axis=1)  # 每个壳层的 J(q)，meV
j2 = 1 * np.cos(waves.q @ far.T).sum(axis=1)
lines = {
    "ferromagnet": 4 * (16 - j1 + 6 - j2) / moment,
    "antiferromagnet": 4 * np.sqrt((6 - j2 + 16) ** 2 - j1**2) / moment,
}
with plot.style():
    fig, axes = plot.figure("double", 65, nrows=1, ncols=2)
    for ax, label, (name, result) in zip(axes, "ab", results.items()):
        plot.dynamic_structure_factor(
            result, "transverse", ax=ax, unit="meV", log=True, vmax=1
        )
        ax.plot(waves.distances, lines[name], "w.", ms=3)
        ax.set_ylim(0, 70)
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-structure-factor", formats=("png",))
```

![铁磁体和反铁磁体磁矩沿布里渊区路径的横向动态结构因子图，以及线性自旋波理论的能量](images/spin-structure-factor.png)

*20 K 下铁磁体 (a) 和反铁磁体 (b) 的自旋波，盒子各波矢处线性理论的能量画为点。每一列是这些波矢之一，向两侧各延伸到与相邻波矢的中点。(b) 中 H 处的亮斑是反铁磁体的有序，其轴已略偏离 z。*

## 参数 { #parameters }

`SpinStructureFactor(waves, resolution=0.2, *, axis=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `waves` | `WaveVectors` | | | 盒子的[波矢](dynamic-structure-factor.md#wave-vectors)：在路径上、按长度分的球壳中或直接给定；q = 0 处是整体的磁矩 |
| `resolution` | float64 | `0.2` | THz | 使谱展宽的高斯的半高全宽；间隔最大到 1.5 / `resolution`。1 THz 为 4.136 meV |
| `axis` | (3,) float64 | 平均磁矩 | | 纵向部分的方向，长度任意。反铁磁体没有平均磁矩，需要给出 |

`compute(*runs, interval=None, progress=None, cancel=None)` 像 [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) 那样接收一段或多段运行的帧。每一帧有 `magmoms`（(N, 3) float64，单位 μ<sub>B</sub>）和 `waves` 的盒子，盒子保持不变。

- **系综。** 磁矩热浴使磁矩受阻尼：Gilbert 阻尼为 α 时，频率 ν 处铁磁体的谱线宽 2αν。用 [`SpinLangevin`](../simulation/spin-lattice.md) 达到温度，然后像上面那样不带它记录。绝不要用 `precession=False` 记录：这样的磁矩并不像实际那样随时间运动。
- **帧间时间。** 最短周期内至少四帧：最高 100 meV 时取 0.01 ps。铁的交换场产生数百 meV 的波，需要 0.002 ps。
- **多次运行。** 低温下自旋波保持起始时的能量，和[振动](velocity-autocorrelation.md#parameters)一样：一次运行给出位置正确的谱线，多次用不同种子的运行才给出它们的高度。
- **方向。** 热浴使小磁体的整体磁矩缓慢转动。要做平均的各次运行必须共用同一个轴：`SpinHamiltonian` 中的易轴或外场可将它固定。

## 结果 { #results }

返回 `SpinStructureFactorResult`，对 Q 组波矢和 L + 1 个间隔及频率：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `waves` | `WaveVectors` | | 波矢 |
| `times` | (L + 1,) float64 | ps | 间隔 |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | ν（不是 2πν）和 hν |
| `transverse` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | 垂直于轴的 S(q, ν)，按两个方向中每个方向计：即自旋波 |
| `longitudinal` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | 沿轴的那部分；在 q = 0 和磁有序波矢处，它以 ν = 0 处的谱线形式包含有序磁矩 |
| `total` | (Q, L + 1) float64 | μ<sub>B</sub>²/THz | 三个方向合在一起 |
| `total_error`, `longitudinal_error`, `transverse_error` | (Q, L + 1) float64 or None | μ<sub>B</sub>²/THz | 标准误差，同[速度](velocity-autocorrelation.md#results)的做法，在 ν = 0 处偏小 |
| `tensor` | (Q, L + 1, 3, 3) float64 | μ<sub>B</sub>²/THz | 每两个分量 x、y、z 的 S |
| `tensor_f` | (Q, L + 1, 3, 3) float64 | μ<sub>B</sub>² | 时间域关联，不展宽；`tensor_f[:, 0]` 是静态的 |
| `axis` | (3,) float64 or None | | 纵向部分的单位矢量。未给出且平均磁矩低于磁矩大小的十分之一时为 None，横向和纵向两部分也随之为 None |
| `magnetization`, `mean_moment` | (3,) float64, float64 | μ<sub>B</sub> | 作为矢量的平均磁矩，以及平均大小 |
| `num_frames`, `num_blocks` | int32 | | 读取的帧数，以及计算误差所用的分块数 |

[`plot.dynamic_structure_factor`](visualization/plots.md) 可绘制 `"transverse"`、`"longitudinal"` 或 `"total"`。

## 错误 { #errors }

| 抛出 | 条件 |
|---|---|
| `MissingProperty` | 帧没有 `magmoms` |
| `InvalidParameter` | `magmoms` 是数而不是矢量；`axis` 不是三个数或为零；以及同 [`DynamicStructureFactor`](dynamic-structure-factor.md#errors) 的情况 |
| `Cancelled` | 计算被取消 |

## 定义 { #definition }

记 $\mathbf s(\mathbf q, t) = \sum_j \mathbf m_j(t)\, e^{-i \mathbf q \cdot \mathbf r_j(t)}$，每一帧都是一个时间起点 [(Van Hove 1954b)](../reference/references.md#vanhove1954b)，对分量 a、b，

$$
S_{ab}(\mathbf q, \nu) = \frac 1N \int_{-\infty}^{\infty} \operatorname{Re} \langle s_a(\mathbf q, t_0 + t)\,
s_b^*(\mathbf q, t_0) \rangle\, w(t) \cos(2\pi\nu t)\, dt ,
$$

它关于 a、b 对称，高斯 $w$ 即[速度](velocity-autocorrelation.md#definition)的分辨率窗。沿单位矢量 $\mathbf n$ 的纵向部分为 $\mathbf n \cdot S\, \mathbf n$，横向部分为 $(\operatorname{tr} S - \mathbf n \cdot S\, \mathbf n) / 2$。S 在 −ν 处相同，对 ν 积分的两倍是静态结构因子。它不能说明波向哪个方向转动。

对 [`SpinHamiltonian`](../simulation/spin-lattice.md) 的能量 −Σ<sub>i≠j</sub> J<sub>ij</sub> **e**<sub>i</sub> · **e**<sub>j</sub>，线性理论给出铁磁体的波能量 $E = 4\,(J(0) - J(\mathbf q)) / m$（与 DFT 的 [`Exchange.magnons`](../dft/exchange.md) 一致），其横向部分的权重为 $2 m k_B T / E$。磁矩是经典的：波没有零点运动，在远低于波的温度 E / k<sub>B</sub> 时，它的激发程度远高于真实磁体。

谱中只含磁矩：原子的磁形状因子和 **q** 的方向因子（中子实验中也有）不在其中。

## 验证 { #checks }

- 100 T 场中的一个磁矩以 2.7992 THz 转动（精确到 10⁻⁴），且只在垂直于场的方向转动。
- 体心晶格上倾斜 10⁻³ rad 的磁矩，其谱线与线性理论相符到 3 · 10⁻⁴，铁磁体和反铁磁体都如此。
- 在有限温度下，铁磁体的波相互降低彼此的能量。在 20 K 时，例子中铁磁体的波在 128 个原子的盒子中比线性理论低 3.8 %；温度一阶修正，即 [Bloch (1962)](../reference/references.md#bloch1962) 的修正（波的占据数取经典值 $k_B T / E$），为 3.9 %。

## 另见 { #see-also }

- [自旋-晶格动力学](../simulation/spin-lattice.md)：运行。
- [交换相互作用](../dft/exchange.md)：由 DFT 得到铁磁体的 J。
- [动态结构因子](dynamic-structure-factor.md)：原子的动态结构因子。

<!-- translated from b321a822d777 -->
