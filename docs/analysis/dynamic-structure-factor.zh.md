# 动态结构因子 { #dynamic-structure-factor }

中子和 X 射线散射实验测量动态结构因子 S(q, ν)：在波矢 q 和频率 ν 处，原子密度的涨落有多强。这个分析由轨迹计算它，同时计算随时间变化的中间散射函数，以及纵向流和横向流的谱。在晶体中，这些函数显示模拟温度下的声子及其线宽。在液体或玻璃中，它们显示声波和弛豫。

在 MDAPY 中它是 `DynamicStructureFactor` 类。它在盒子的波矢处计算这些函数，波矢用 `WaveVectors` 选择。下面的例子使用 300 K 的铝，沿它的能带结构路径计算：

```python
from mdapy.analysis import DynamicStructureFactor, WaveVectors
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import MolecularDynamics

potential = EAM.zhou(["Al"])
crystal = build_crystal("fcc", 4.07, elements="Al", repeat=(8, 8, 8))  # 2048 个原子
cell = primitive_cell(build_crystal("fcc", 4.07, elements="Al"))

waves = WaveVectors.path(crystal, cell, "fcc", symmetry=True)  # 与盒子相容的波矢
analysis = DynamicStructureFactor(waves, resolution=0.3, currents=True)

with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(
        1000,
        ensemble="nvt",
        temperature=300,
        thermostat="langevin",
        keep_momentum=True,
        seed=1,
    )
    result = analysis.compute(md.iterate(8000, save_every=10))  # 随运行进行

result.s  # （波矢, 频率），单位 1/THz
result.longitudinal, result.transverse  # Å²/ps² 每 THz
```

```python
from mdapy.visualization import plot

bands = phonons(cell, potential).band_structure("fcc")
with plot.style():
    fig, axes = plot.figure("double", 65, nrows=1, ncols=2)
    for ax, name, label in zip(axes, ("longitudinal", "transverse"), "ab"):
        plot.dynamic_structure_factor(result, name, ax=ax, log=True)
        plot.band_structure(bands, ax=ax, color="w")
        ax.set_ylim(0, 11)
        plot.panel_label(ax, label)
    plot.save(fig, "images/dynamic-structure-factor", formats=("png",))
```

![300 K 下铝的纵向流和横向流的谱沿能带结构路径的分布图，线是静止晶体的声子](images/dynamic-structure-factor.png)

*300 K 下铝的流的谱，分别沿波矢方向（a）和垂直于波矢方向（b）。线是静止晶体的声子。每张图显示使原子沿该方向运动的声子支。离开对称线后，一个声子支在两张图中都出现。盒子在路径上只有少数几个点。每一列是其中一个点，向两侧各延伸到与相邻点的中点。*

**声子请看流的谱。** 在第一布里渊区中，`s` 只显示纵向部分，并且除以了频率的平方。横向模式只有在其他布里渊区的波矢处才出现在 `s` 中。

## 液体和玻璃 { #liquids-and-glasses }

在液体中，只有波矢的长度起作用，`WaveVectors.shells` 就按长度选择波矢。下面的例子使用液态氩。在 S(q) 的第一个峰附近，它还计算 `incoherent`，即每个原子与自身的关联：

```python
from mdapy.calculators import LennardJones

liquid = build_crystal("fcc", 5.70, elements="Ar", repeat=(5, 5, 5))
argon = LennardJones((0.0104, 3.40), 8.5)
shells = WaveVectors.shells(liquid, q_max=3.0, bins=25, most=20)
peak = WaveVectors.shells(liquid, q_min=1.8, q_max=2.1, bins=1, most=10)

with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(300, seed=1)
    md.run(
        2000,
        ensemble="nvt",
        temperature=120,
        thermostat="langevin",
        keep_momentum=True,  # 液体不能漂移
        seed=1,
    )
    frames = list(md.iterate(12000, save_every=10))  # 60 ps，每 0.05 ps 一帧

sound = DynamicStructureFactor(shells, resolution=0.15).compute(frames)
own = DynamicStructureFactor(peak, resolution=0.15, incoherent=True).compute(frames)
```

```python
with plot.style():
    fig, (a, b) = plot.figure("double", 65, nrows=1, ncols=2)
    plot.dynamic_structure_factor(sound, ax=a, log=True)
    a.set_ylim(0, 3)
    b.semilogx(own.times[1:], own.f[0, 1:] / own.f[0, 0], label="F(q, t) / S(q)")
    b.semilogx(own.times[1:], own.incoherent_f[0, 1:], label="incoherent")
    b.set(xlabel="time (ps)", ylabel="intermediate scattering")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/dynamic-structure-factor-liquid", formats=("png",))
```

![液态氩的 S(q, ν)，以及第一个峰处的相干和非相干中间散射函数](images/dynamic-structure-factor-liquid.png)

*120 K 的液态氩。a：S(q, ν)。零频率处的宽线来自原子的扩散，在 S(q) 的第一个峰处最窄。b：这个峰处的中间散射函数。在最初 1 ps 内，结构的弛豫比单个原子离开原处更慢。5 ps 以后，相干函数只是零附近的噪声，因为它只对十个波矢取平均，而非相干函数对所有原子取平均。*

**慢弛豫。** 各间隔是等距的，从相邻两帧的时间间隔到 1.5 / `resolution`。有 L 个间隔时，`incoherent` 保存 2L 帧的位置，共 48 N L 字节。对于一万个原子和 L = 4000，这是 1.9 GB，覆盖 3.6 个数量级的时间，例如用 `resolution=0.00375` 时为 0.1 到 400 ps。玻璃的慢弛豫跨越更多数量级，请把模拟分析两遍：短时间用间隔小的帧，长时间用间隔大的帧。`run[::100]` 可以从列表或 [`Trajectory`](../structures/trajectory.md) 中取出间隔大的帧。

## 波矢 { #wave-vectors }

在周期性的盒子中，这些函数只在与盒子相容的波矢处有定义。因此，盒子越长，穿过布里渊区的路径上的点就越多。`WaveVectors` 把波矢分成组，结果是对每一组的平均。

| 创建方法 | 选择的波矢 |
|---|---|
| `WaveVectors.path(system, cell, path="auto", *, symmetry=False)` | `system` 的盒子的波矢中，位于穿过 `cell` 的布里渊区的路径上的那些，其中盒子是该晶胞的超胞。`path` 与 [`band_structure`](../properties/phonons.md) 中相同：`"auto"`、`"sc"`、`"fcc"`、`"bcc"`、`"hexagonal"`，或由带标记的点组成的各段。`symmetry` 使每个波矢对由晶胞的对称性与它相联系的所有波矢取平均，统计量增加到 3 至 24 倍 |
| `WaveVectors.shells(system, q_max, bins=50, *, q_min=0.0, most=50, seed=1)` | 长度从 `q_min` 到 `q_max`（1/Å）的波矢，按长度分成区间。每个区间最多有 `most` 个波矢，随机抽取；`most=None` 时全部使用 |
| `WaveVectors.points(system, q, *, cell=None)` | 你给出的 (Q, 3) 个波矢，单位为 1/Å，或以 `cell` 的倒格矢为单位 |

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `length` | (Q,) float64 | 1/Å | 每组波矢的长度；对于按长度划分的区间，是平均长度 |
| `q` | (Q, 3) float64 或 None | 1/Å | 波矢；按长度划分区间时为 `None` |
| `reduced` | (Q, 3) float64 或 None | | 以晶胞的倒格矢为单位的波矢，可用于 `Phonons.frequencies` |
| `distances`、`labels` | (Q,) float64，元组，或 None | 1/Å | 每个波矢沿路径的位置，以及特殊点，与 `BandStructure` 相同 |
| `indices`、`group`、`counts` | (W, 3)、(W,)、(Q,) int64 | | 以盒子的倒格矢为单位的每个波矢、它所属的组，以及每组的波矢数 |

盒子不必恰好是 `cell` 的超胞：允许不超过 5 % 的应变，例如由热膨胀引起的应变。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `waves` | `WaveVectors` | | | 波矢 |
| `resolution` | float64 | `0.2` | THz | 展宽谱的高斯分布的半高全宽；关联函数计算到间隔 1.5 / `resolution` |
| `currents` | bool | `False` | | 同时由速度计算纵向流和横向流 |
| `incoherent` | bool | `False` | | 同时计算每个原子与自身的关联。请只对少数波矢使用，因为每个波矢都要对每个原子做一次傅里叶变换 |

`compute(*runs, interval=None, progress=None, cancel=None)` 接受一次或多次模拟的各帧，与 [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) 相同。那里关于[怎样运行模拟](velocity-autocorrelation.md#how-to-run)的建议在这里也适用，包括相邻两帧的时间间隔、模拟的长度和次数、系综以及漂移。

盒子必须是 `waves` 的盒子，并且不能变化。先在恒定压强下模拟，再用平均的盒子记录各帧。位置是否卷回盒内都可以。

## 结果 { #results }

`compute` 返回 `DynamicStructureFactorResult`，这里设有 Q 组波矢，以及 L + 1 个间隔和频率：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `waves` | `WaveVectors` | | 波矢 |
| `times` | (L + 1,) float64 | ps | 各个间隔 |
| `frequencies`、`energies` | (L + 1,) float64 | THz、meV | 频率 ν（不是 2πν）和能量 hν |
| `f` | (Q, L + 1) float64 | | F(q, t)，没有展宽；`f[:, 0]` 是[静态结构因子](structure-factor.md) |
| `s` | (Q, L + 1) float64 | 1/THz | S(q, ν)，在 −ν 处的值相同，所以它的积分的两倍是 `f[:, 0]` |
| `partial_f`、`partial_s` | 字典 | | 每对元素的贡献；总和是 (a, a) 加上两倍的 (a, b) |
| `longitudinal`、`transverse` | (Q, L + 1) float64 或 None | Å²/ps² 每 THz | 流的谱：沿 **q** 方向的，以及垂直于它的两个方向之一的；在 q = 0 处为 NaN |
| `longitudinal_f`、`transverse_f` | (Q, L + 1) float64 或 None | Å²/ps² | 流随时间的关联函数 |
| `incoherent`、`incoherent_f` | (Q, L + 1) float64 或 None | 1/THz， | 非相干的 S(q, ν)，以及自中间散射函数，后者在 t = 0 处为 1 |
| `partial_incoherent`、`partial_incoherent_f` | 字典 | | 每种元素的这两个量，按该元素的每个原子计 |
| `f_error`、`s_error`、`longitudinal_error`、`transverse_error`、`incoherent_error` | (Q, L + 1) float64 或 None | | 标准误差，计算方法与[速度](velocity-autocorrelation.md#results)相同，在 ν = 0 处略偏小；`incoherent_error` 是 `incoherent_f` 的误差 |
| `fractions`、`num_frames`、`num_blocks` | 字典、int32、int32 | | 每种元素的比例、读取的帧数，以及计算误差所用的块数 |

**与实验对应的量。** `result.weighted("neutron")` 返回的 S(q, ν) 中，每对元素都乘以它们的相干散射长度，单位为 fm² 每 THz 每原子。`result.weighted("xray")` 使用每个长度处的形状因子，单位为电子数² 每 THz 每原子。`weights={"H": 6.6681}` 替换某些元素的权重，与[全散射](total-scattering.md)相同。

## 错误 { #errors }

遇到下面的情况，`WaveVectors` 会抛出 `InvalidParameter`：

- 盒子不是周期性的；
- 盒子不是晶胞的超胞；
- 你给出的某个波矢与盒子不相容；错误信息中有最近的相容的波矢；
- 路径上或范围内没有波矢。

如果盒子有变化，或者不是 `waves` 的盒子，`compute` 会抛出 `InvalidParameter`；[`VelocityAutocorrelation`](velocity-autocorrelation.md#errors) 抛出它的情况，在这里也一样。如果各帧没有 `velocities` 而 `currents` 为 `True`，它会抛出 `MissingProperty`。如果各帧没有元素，`weighted` 会抛出 `MissingProperty`。

## 定义 { #definition }

设 $\rho_a(\mathbf q, t) = \sum_{j \in a} e^{-i \mathbf q \cdot \mathbf r_j(t)}$ 是元素 $a$ 的密度，$\mathbf j(\mathbf q, t) = \sum_j \mathbf v_j\, e^{-i \mathbf q \cdot \mathbf r_j(t)}$ 是流。每一帧都是一个时间起点[（Van Hove 1954）](../reference/references.md#vanhove1954)，并且

$$
F_{ab}(\mathbf q, t) = \frac 1N \operatorname{Re} \langle \rho_a(\mathbf q, t_0 + t)\,
\rho_b^*(\mathbf q, t_0) \rangle , \qquad
S_{ab}(\mathbf q, \nu) = \int_{-\infty}^{\infty} F_{ab}(\mathbf q, t)\, w(t) \cos(2\pi\nu t)\, dt ,
$$

其中 $w$ 是分辨率对应的高斯函数，与[速度](velocity-autocorrelation.md#definition)的情况相同。

**流。** 流的关联函数用同样的方法计算，分别沿 $\hat{\mathbf q}$ 方向和垂直于它的方向，后者是两个方向之和的一半。对于一种元素，在 $t = 0$ 处两者都是 $k_B T / m$。纵向谱为 $C_L(\mathbf q, \nu) = (2\pi\nu / q)^2 S(\mathbf q, \nu)$。

**非相干部分。** 它是 $F_s = \frac 1N \sum_j \langle e^{-i \mathbf q \cdot (\mathbf r_j(t_0 + t) - \mathbf r_j(t_0))} \rangle$。

**量子修正。** 原子的运动是经典的，所以 S(q, ν) 是 ν 的偶函数。量子的简谐模式有两点不同。设 $x = h\nu / k_B T$，它的均方位移是经典值的 $\frac x2 \coth \frac x2$ 倍。中子损失能量 hν 的散射与获得能量 hν 的散射之比为 $e^x$ 比 1。因此，经典谱乘以 $x / (1 - e^{-x})$，就是损失能量 hν 的中子对单个声子测得的谱。超出简谐模式时，这个因子不是精确的，MDAPY 不乘以它。

## 验证 { #checks }

- **声子。** 我们使一个有两种元素的简谐晶体按它自己的[声子](../properties/phonons.md)运动，再比较频率和态密度。在检验过的每个波矢处，纵向谱线的偏差都在 0.01 THz 以内。态密度的偏差小于其积分的 1 %。
- **静态结构因子。** 对于相同的帧，F(q, 0) 与直接计算的 [`StructureFactor`](structure-factor.md) 一致，偏差为 10⁻¹¹。
- **已知的解。** 理想气体得到 $e^{-q^2 k_B T t^2 / 2m}$，Langevin 粒子得到 $e^{-t/\tau}$，都在误差范围内。
- **另一个程序。** 对于相同的帧，[dynasor](https://dynasor.materialsmodeling.org) [（Berger et al. 2025）](../reference/references.md#berger2025)计算的同样的函数与这里一致，偏差为 10⁻⁹。它把一对元素按两种顺序都计入，并使用 2πν。

## 另见 { #see-also }

- [自旋结构因子](spin-structure-factor.md)是对磁矩的同样的分析。
- [结构因子](structure-factor.md)和[全散射](total-scattering.md)描述结构，不涉及时间。
- [速度自相关](velocity-autocorrelation.md)描述原子的运动，不按波矢分辨。
- [有限温度的声子](../properties/thermal-phonons.md)对模拟的数据拟合力常数。

<!-- translated from 4592c15b3ee3 -->
