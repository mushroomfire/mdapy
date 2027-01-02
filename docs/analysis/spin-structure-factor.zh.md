# 自旋结构因子 { #spin-structure-factor }

中子也会被晶体的磁矩散射。磁矩的动态结构因子 S(q, ν) 说明它们在波矢 q 和频率 ν 处怎样涨落。它的谱线是模拟温度下的自旋波（即磁振子），并带有线宽。这个分析由带磁矩的轨迹计算它，例如[自旋-晶格 MD](../simulation/spin-lattice.md) 的轨迹，或其他把磁矩写成矢量的程序的轨迹。如果只要静止磁结构的自旋波，不做模拟，用[线性自旋波理论](../properties/spin-waves.md)。

在 MDAPY 中它是 `SpinStructureFactor` 类。下面的例子比较 20 K 下的铁磁体和反铁磁体。两者是同样的晶体，只有最近邻之间交换作用的符号不同。这里原子固定不动。对于运动的原子，用法相同：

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

下面的代码画出这些谱，以及对同样的交换作用由线性自旋波理论得到的线：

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

![铁磁体和反铁磁体的磁矩的横向动态结构因子沿布里渊区路径的分布图，以及线性自旋波理论的能量](images/spin-structure-factor.png)

*20 K 下铁磁体（a）和反铁磁体（b）的自旋波。点是线性理论在盒子的每个波矢处的能量。每一列是其中一个波矢，向两侧各延伸到与相邻波矢的中点。（b）中 H 处的亮斑来自反铁磁体的磁有序，它的轴已稍微偏离 z。*

## 参数 { #parameters }

`SpinStructureFactor(waves, resolution=0.2, *, axis=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `waves` | `WaveVectors` | | | 盒子的[波矢](dynamic-structure-factor.md#wave-vectors)：沿一条路径、按长度划分的区间，或由你给出；q = 0 是总磁矩 |
| `resolution` | float64 | `0.2` | THz | 展宽谱的高斯分布的半高全宽；关联函数计算到间隔 1.5 / `resolution`。1 THz 是 4.136 meV |
| `axis` | (3,) float64 | 平均磁矩 | | 纵向部分的方向，是任意长度的矢量。反铁磁体没有平均磁矩，所以要给出这个轴 |

`compute(*runs, interval=None, progress=None, cancel=None)` 接受一次或多次模拟的各帧，与 [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) 相同。每一帧都需要有 `magmoms`，即 (N, 3) float64，单位为 μ<sub>B</sub>。盒子必须是 `waves` 的盒子，并且不能变化。

- **系综。** 磁矩的热浴会使磁矩的运动衰减。Gilbert 阻尼为 α 时，铁磁体在频率 ν 处的谱线宽度为 2αν。请像例子中那样，先用 [`SpinLangevin`](../simulation/spin-lattice.md) 达到温度，再去掉它进行记录。记录时绝不要使用 `precession=False`，因为那样磁矩就不按它们真实的方式随时间运动。
- **相邻两帧的时间间隔。** 在最短的周期内至少保存四帧，对于不超过 100 meV 的能量，即每 0.01 ps 一帧。铁的交换场会产生几百 meV 的波，需要每 0.002 ps 一帧。
- **多次模拟。** 在低温下，自旋波保持它开始时的能量，与[振动](velocity-autocorrelation.md#how-to-run)一样。一次模拟就能得到正确的谱线频率，但要得到可靠的高度，需要几次随机种子不同的模拟。
- **方向。** 热浴会使小磁体的总磁矩缓慢转动。取平均的各次模拟必须有相同的轴。`SpinHamiltonian` 中的易轴或磁场可以使它固定。

## 结果 { #results }

`compute` 返回 `SpinStructureFactorResult`，这里设有 Q 组波矢，以及 L + 1 个间隔和频率：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `waves` | `WaveVectors` | | 波矢 |
| `times` | (L + 1,) float64 | ps | 各个间隔 |
| `frequencies`、`energies` | (L + 1,) float64 | THz、meV | 频率 ν（不是 2πν）和能量 hν |
| `transverse` | (Q, L + 1) float64 或 None | μ<sub>B</sub>²/THz | 垂直于轴的 S(q, ν)，取两个方向之一；它显示自旋波 |
| `longitudinal` | (Q, L + 1) float64 或 None | μ<sub>B</sub>²/THz | 沿轴的 S(q, ν)；在 q = 0 和磁有序的波矢处，有序的磁矩表现为 ν = 0 处的谱线 |
| `total` | (Q, L + 1) float64 | μ<sub>B</sub>²/THz | 三个方向之和 |
| `total_error`、`longitudinal_error`、`transverse_error` | (Q, L + 1) float64 或 None | μ<sub>B</sub>²/THz | 标准误差，计算方法与[速度](velocity-autocorrelation.md#results)相同，在 ν = 0 处略偏小 |
| `tensor` | (Q, L + 1, 3, 3) float64 | μ<sub>B</sub>²/THz | x、y 和 z 每两个分量的 S(q, ν) |
| `tensor_f` | (Q, L + 1, 3, 3) float64 | μ<sub>B</sub>² | 随时间的关联函数，没有展宽；`tensor_f[:, 0]` 是静态结构因子 |
| `axis` | (3,) float64 或 None | | 纵向部分的单位矢量。如果没有给出轴，而平均磁矩小于磁矩大小的十分之一，它就是 `None`，`longitudinal` 和 `transverse` 也是如此 |
| `magnetization`、`mean_moment` | (3,) float64、float64 | μ<sub>B</sub> | 作为矢量的平均磁矩，以及磁矩的平均大小 |
| `num_frames`、`num_blocks` | int32 | | 读取的帧数，以及计算误差所用的块数 |

[`plot.dynamic_structure_factor`](visualization/plots.md) 画出 `"transverse"`、`"longitudinal"` 或 `"total"`。

## 错误 { #errors }

如果 `axis` 不是三个数，或者为零，构造函数会抛出 `InvalidParameter`。如果各帧没有 `magmoms`，`compute` 会抛出 `MissingProperty`。如果 `magmoms` 是数而不是矢量，它会抛出 `InvalidParameter`；[`DynamicStructureFactor`](dynamic-structure-factor.md#errors) 抛出它的情况，在这里也一样。

## 定义 { #definition }

设 $\mathbf s(\mathbf q, t) = \sum_j \mathbf m_j(t)\, e^{-i \mathbf q \cdot \mathbf r_j(t)}$。每一帧都是一个时间起点（[Van Hove 1954b](../reference/references.md#vanhove1954b)）。对于分量 a 和 b，

$$
S_{ab}(\mathbf q, \nu) = \frac 1N \int_{-\infty}^{\infty} \operatorname{Re} \langle s_a(\mathbf q, t_0 + t)\,
s_b^*(\mathbf q, t_0) \rangle\, w(t) \cos(2\pi\nu t)\, dt ,
$$

它对 a 和 b 是对称的。$w$ 是分辨率对应的高斯函数，与[速度](velocity-autocorrelation.md#definition)的情况相同。

对于单位矢量 $\mathbf n$，纵向部分是 $\mathbf n \cdot S\, \mathbf n$，横向部分是 $(\operatorname{tr} S - \mathbf n \cdot S\, \mathbf n) / 2$。S 在 −ν 处的值相同，它对 ν 的积分的两倍是静态结构因子。它不能显示波沿哪个方向旋转。

**线性理论。** [`SpinHamiltonian`](../simulation/spin-lattice.md) 的能量是 −Σ<sub>i≠j</sub> J<sub>ij</sub> **e**<sub>i</sub> · **e**<sub>j</sub>。由线性理论，铁磁体的波的能量为 $E = 4\,(J(0) - J(\mathbf q)) / m$，DFT 的 [`Exchange.magnons`](../dft/exchange.md) 也计算它。这些波在横向部分中的权重是 $2 m k_B T / E$。

**限制。** 磁矩是经典的，所以这些波没有零点运动。温度远低于 E / k<sub>B</sub> 时，波的激发程度比真实磁体中高得多。这些谱只包含磁矩。中子实验中还有原子的磁形状因子，以及与 **q** 的方向有关的因子，MDAPY 不包括它们。

## 验证 { #checks }

- 100 T 磁场中的磁矩以 2.7992 THz 进动，误差为 10⁻⁴，并且只出现在垂直于磁场的方向。
- 体心点阵上倾斜 10⁻³ rad 的磁矩，谱线与线性理论的偏差为 3 · 10⁻⁴，铁磁体和反铁磁体都是如此。
- 在有限温度下，铁磁体的各个波会互相降低能量。在 20 K、128 个原子的盒子中，例子中铁磁体的能量比线性理论低 3.8 %。对温度的一阶修正为 3.9 %，它取自 [Bloch (1962)](../reference/references.md#bloch1962)，其中波的占据数取经典值 $k_B T / E$。

## 另见 { #see-also }

- [自旋-晶格 MD](../simulation/spin-lattice.md) 说明这些模拟。
- [交换作用](../dft/exchange.md)用 DFT 计算铁磁体的 J。
- [动态结构因子](dynamic-structure-factor.md)是对原子密度的同样的分析。

<!-- translated from 989c24dba12d -->
