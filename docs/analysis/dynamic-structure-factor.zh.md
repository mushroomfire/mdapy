# 动态结构因子 { #dynamic-structure-factor }

`DynamicStructureFactor` 给出轨迹中原子密度在盒子各波矢处如何随时间运动：时间域的中间散射函数和频率域的动态结构因子 S(q, ν)（中子和 X 射线测量的量），以及纵向和横向流的谱。在晶体中它们显示运行温度下的声子及其宽度；在液体或玻璃中则显示声波和弛豫。

300 K 的铝沿其能带结构路径：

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

![300 K 铝沿其能带结构路径的纵向和横向流谱图，静止时的声子画为线](images/dynamic-structure-factor.png)

*沿波矢 (a) 和垂直于波矢 (b) 的流的谱，静止晶体的声子画为线。每张图显示使原子沿相应方向运动的支，离开对称线时两张图都有。盒子在路径上只有少数几个点：每一列是其中一个，向两侧各延伸到与相邻点距离的一半处。*

在第一区，`s` 本身只显示纵向部分，而且除以了频率的平方：要看声子请看流。横向模在其他区（超出第一区的波矢处）会出现在 `s` 中。

## 液体和玻璃 { #liquids-and-glasses }

`WaveVectors.shells` 只按长度选取波矢。液态氩，在 S(q) 第一峰附近取每个原子与自身的部分 `incoherent`：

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

![液态氩的 S(q, ν)，以及第一峰处的相干和非相干中间散射函数](images/dynamic-structure-factor-liquid.png)

*a：120 K 液态氩的 S(q, ν)。零频处的宽线来自扩散原子，在 S(q) 第一峰处最窄。b：在峰处，最初几 ps 内结构的弛豫比单个原子离开原位要慢。5 ps 以后相干函数只是零附近的噪声：它只有十个波矢可供平均，非相干函数则有每个原子。*

间隔是等间距的，从帧间时间到 1.5 / `resolution`，`incoherent` 的内存随其个数 L 增长：需要 2L 帧的位置，即 48 N L 字节。一万个原子、L = 4000 占 1.9 GB，覆盖 3.6 个数量级的时间，如用 `resolution=0.00375` 覆盖 0.1 到 400 ps。玻璃中跨更多数量级的缓慢弛豫，需要对运行分析两次：短时间用间隔小的帧，长时间用间隔大的帧，例如对列表或 [`Trajectory`](../structures/trajectory.md) 取 `run[::100]`。

## 波矢 { #wave-vectors }

周期盒子只有与之相容的波矢，这些函数也只在这些波矢处有定义：盒子有多长，路径上就有多少个点。`WaveVectors` 把它们分组保存，结果在组内取平均。

| 构造方式 | 给出 |
|---|---|
| `WaveVectors.path(system, cell, path="auto", *, symmetry=False)` | `system` 盒子的波矢中落在 `cell` 布里渊区路径上的那些，盒子须是该晶胞的超胞。`path` 同 [`band_structure`](../properties/phonons.md)：`"auto"`、`"sc"`、`"fcc"`、`"bcc"`、`"hexagonal"`，或带标记点的分段。`symmetry` 把每个波矢与晶胞对称性关联的波矢一起平均，统计量提高到 3 到 24 倍 |
| `WaveVectors.shells(system, q_max, bins=50, *, q_min=0.0, most=50, seed=1)` | 长度从 `q_min` 到 `q_max`（1/Å）的波矢，按长度分箱，每箱至多 `most` 个，随机抽取；`most=None` 时全部 |
| `WaveVectors.points(system, q, *, cell=None)` | (Q, 3) 给定的波矢，单位 1/Å 或 `cell` 的倒易点阵矢量 |

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `length` | (Q,) float64 | 1/Å | 每组的长度，球壳中为平均值 |
| `q` | (Q, 3) float64 or None | 1/Å | 波矢；球壳时为 None |
| `reduced` | (Q, 3) float64 or None | | 同上，以晶胞的倒易点阵矢量为单位，即 `Phonons.frequencies` 所用的单位 |
| `distances`, `labels` | (Q,) float64、元组，或 None | 1/Å | 每组在路径上的位置和特殊点，同 `BandStructure` |
| `indices`, `group`, `counts` | (W, 3), (W,), (Q,) int64 | | 以盒子波矢为单位的每个波矢、它所属的组、每组的大小 |

取该温度下密度的盒子，与 `cell` 的超胞之间可以相差至多 5 % 的应变。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `waves` | `WaveVectors` | | | 波矢 |
| `resolution` | float64 | `0.2` | THz | 使谱展宽的高斯的半高全宽；间隔达到 1.5 / `resolution` |
| `currents` | bool | `False` | | 同时由速度给出纵向和横向流 |
| `incoherent` | bool | `False` | | 同时给出每个原子与自身的部分：只用于少量波矢，因为每个原子要做一次傅里叶变换 |

`compute(*runs, interval=None, progress=None, cancel=None)` 像 [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) 那样接收一段或多段运行的帧，该页关于帧间时间、长度和运行数、系综和漂移的说明在此同样适用。盒子必须是 `waves` 的盒子且保持不变：恒压运行后，在平均盒子下记录。位置可以卷回盒内，也可以不卷回。

## 结果 { #results }

返回 `DynamicStructureFactorResult`，对 Q 组波矢和 L + 1 个间隔及频率：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `waves` | `WaveVectors` | | 波矢 |
| `times` | (L + 1,) float64 | ps | 间隔 |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | ν（不是 2πν）和 hν |
| `f` | (Q, L + 1) float64 | | F(q, t)，不展宽；`f[:, 0]` 是[静态结构因子](structure-factor.md) |
| `s` | (Q, L + 1) float64 | 1/THz | S(q, ν)，在 −ν 处相同：其积分的两倍为 `f[:, 0]` |
| `partial_f`, `partial_s` | dict | | 每对元素的部分；整体是 (a, a) 之和加上 (a, b) 的两倍 |
| `longitudinal`, `transverse` | (Q, L + 1) float64 or None | Å²/ps² 每 THz | 沿 **q** 的流谱，以及垂直于它的流谱（按每个方向）；q = 0 处为 NaN |
| `longitudinal_f`, `transverse_f` | (Q, L + 1) float64 or None | Å²/ps² | 它们的时间关联 |
| `incoherent`, `incoherent_f` | (Q, L + 1) float64 or None | 1/THz, | 非相干 S(q, ν) 和自中间散射函数（t = 0 时为 1） |
| `partial_incoherent`, `partial_incoherent_f` | dict | | 各元素的对应量，按该元素每原子计 |
| `f_error`, `s_error`, `longitudinal_error`, `transverse_error`, `incoherent_error` | (Q, L + 1) float64 or None | | 标准误差，同[速度](velocity-autocorrelation.md#results)的做法，在 ν = 0 处偏小；`incoherent_error` 是 `incoherent_f` 的误差 |
| `fractions`, `num_frames`, `num_blocks` | dict, int32, int32 | | 各元素的比例、读取的帧数、计算误差所用的分块数 |

`result.weighted("neutron")` 给出中子所见的 S(q, ν)（fm² 每 THz 每原子），每对元素乘以它们的相干散射长度；`result.weighted("xray")` 给出 X 射线所见的（electrons² 每 THz 每原子），采用每个长度处的形状因子；`weights={"H": 6.6681}` 可替换其中某些值，同[全散射](total-scattering.md)。

## 错误 { #errors }

| 抛出 | 条件 |
|---|---|
| `InvalidParameter` | 某个波矢与盒子不相容（消息会给出最接近的一个）；盒子不是晶胞的超胞、不是周期的、发生变化或不是 `waves` 的盒子；路径或范围内没有波矢；以及同 [`VelocityAutocorrelation`](velocity-autocorrelation.md#errors) 的情况 |
| `MissingProperty` | 给了 `currents` 但没有 `velocities`，或 `weighted` 时没有元素 |
| `Cancelled` | 计算被取消 |

## 定义 { #definition }

记 $\rho_a(\mathbf q, t) = \sum_{j \in a} e^{-i \mathbf q \cdot \mathbf r_j(t)}$ 和 $\mathbf j(\mathbf q, t) = \sum_j \mathbf v_j\, e^{-i \mathbf q \cdot \mathbf r_j(t)}$，每一帧都是一个时间起点 [(Van Hove 1954)](../reference/references.md#vanhove1954)，

$$
F_{ab}(\mathbf q, t) = \frac 1N \operatorname{Re} \langle \rho_a(\mathbf q, t_0 + t)\,
\rho_b^*(\mathbf q, t_0) \rangle , \qquad
S_{ab}(\mathbf q, \nu) = \int_{-\infty}^{\infty} F_{ab}(\mathbf q, t)\, w(t) \cos(2\pi\nu t)\, dt ,
$$

其中高斯 $w$ 即[速度](velocity-autocorrelation.md#definition)的分辨率窗。流以同样的方式做关联，沿 $\hat{\mathbf q}$ 以及垂直于它（减半）；$t = 0$ 时对单一元素两者都是 $k_B T / m$，且 $C_L(\mathbf q, \nu) = (2\pi\nu / q)^2 S(\mathbf q, \nu)$。非相干部分为 $F_s = \frac 1N \sum_j \langle e^{-i \mathbf q \cdot (\mathbf r_j(t_0 + t) - \mathbf r_j(t_0))} \rangle$。

运动是经典的：S(q, ν) 关于 ν 是偶函数。记 $x = h\nu / k_B T$，量子简谐模的均方位移是经典值的 $\frac x2 \coth \frac x2$ 倍，它的散射按 $e^x$ 比 1 分配给能量 hν 的损失和获得。于是经典谱乘以 $x / (1 - e^{-x})$ 就是损失 hν 的中子所见到的单声子谱；超出简谐模时并不精确，MDAPY 不做这一修正。

## 验证 { #checks }

- 与[声子](../properties/phonons.md)的频率和态密度比较：在由自身声子驱动的两种元素的简谐晶体中，每个测试波矢处纵向谱线相差在 0.01 THz 以内，态密度相差小于其积分的 1 %。
- F(q, 0) 与同一批帧的直接法 [`StructureFactor`](structure-factor.md) 一致到 10⁻¹¹。
- 理想气体给出 $e^{-q^2 k_B T t^2 / 2m}$，Langevin 粒子给出 $e^{-t/\tau}$，均在误差范围内。
- [dynasor](https://dynasor.materialsmodeling.org) [(Berger et al. 2025)](../reference/references.md#berger2025) 由同样的帧给出相同的函数，一致到 10⁻⁹。它对一对元素的两种顺序都计数，并给出 2πν。

## 另见 { #see-also }

- [自旋结构因子](spin-structure-factor.md)：磁矩的同类量。
- [结构因子](structure-factor.md)和[全散射](total-scattering.md)：不含时间。
- [速度自相关](velocity-autocorrelation.md)：对所有波矢求和。
- [有限温度下的声子](../properties/thermal-phonons.md)：由运行得到力常数。

<!-- translated from 352f35686435 -->
