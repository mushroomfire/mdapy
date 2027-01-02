# GW 准粒子能量 { #quasiparticle-energies-with-gw }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#quasiparticle-energies-with-gw)</p>

LDA 和 GGA 泛函算出的半导体和绝缘体带隙太小：对硅，PBE 得到 0.6 eV，实验值是 1.2 eV。这是因为泛函的能带本来就不等于晶体失去或得到一个电子的能量。`gw` 计算的正是这种能量，叫做准粒子能量。它把每个态的交换关联势换成自能：一部分是精确交换，另一部分来自其他所有电子对加入或移走的这个电子的响应，晶体本身会屏蔽这种作用。

这种方法适合计算有带隙的晶体的带隙和能带。采用网格时，晶胞中最多约 16 个轻原子；只用 Γ 时，可以计算 64 个硅原子。它不能用于金属，也不适合[分子和平板模型](#what-it-works-with)。需要能量、力或结构时，仍然用泛函计算。

下面的例子计算硅的带隙，以及沿一条路径的能带：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(400.0, kpoints=(6, 6, 6), smearing="fixed")
structure = electronic_structure(silicon, dft)

result = structure.gw()
result.direct_gap  # 3.267 eV，位于 Γ；PBE 得到 2.553
result.energies[0, 0] - result.kohn_sham[0, 0]  # Γ 处的修正，eV

bands = structure.gw_band_structure("fcc")
plot.quasiparticle_bands(bands)
```

![硅沿 fcc 路径的能带，灰色为 PBE，蓝色为 GW](images/gw-bands.png)

*硅的能带，灰色为 PBE，蓝色为 GW，两者都以各自的最高占据态为零点。GW 把空带上移约 0.7 eV，能带的形状几乎不变。在一块 V100 上，`gw` 用了 3 分钟，路径上的 66 个波矢用了 8 分钟。*

`gw` 是 [`electronic_structure(system, dft)`](electronic-structure.md) 返回的 `ElectronicStructure` 的方法。它从自洽计算的能带出发（例子中为 PBE），对每条能带只修正一次，这种做法叫做 G<sub>0</sub>W<sub>0</sub>@PBE。波函数本身不变。

## 晶体的带隙 { #the-gap-of-a-crystal }

`gap` 和 `direct_gap` 是 `gw` 算过的波矢中最小的带隙。默认只计算 `mesh` 的波矢，而带边可能落在它们之间。硅的最低空态就在 Γ 到 X 的 84 % 处。请先用泛函的能带找到带边，这一步花费很小，再把带边的波矢交给 `gw`：

<!-- skip-test -->
```python
import numpy as np

# 这个晶胞中从 Γ 到 X = (0.5, 0, 0) 的直线；最高占据态在 Γ
line = np.linspace(0, 0.5, 101)[:, None] * [1, 0, 0]
bands = structure.energies(line, bands=8)[0]
edge = line[bands[:, 4].argmin()]  # (0.42, 0, 0)

structure.gw([[0, 0, 0], edge], bands=[3, 4]).gap  # 1.234 eV；PBE 得到 0.568
```

## 沿路径的能带 { #bands-along-a-path }

`kpoints` 可以是任意波矢。不在 `mesh` 上的波矢也不做插值：凡是与它相差一个网格波矢的地方，`gw` 都求解全部能带，只有响应函数取自网格。

`gw_band_structure` 沿一条路径这样计算，第一个例子就是如此。它接受的路径与 [`band_structure`](bands.md) 相同，可以是晶格的名称，也可以是自己给出的直线。路径两次经过同一个波矢时只计算一次。`points` 是每条直线上的波矢数。默认为 11，这时曲线在能带交叉处会有小的折角。

`plot.quasiparticle_bands(result, ax=None, color=None)` 画出结果，并在下面画出泛函的能带。

## 选择赝势 { #pseudopotentials }

GW 仍然用泛函处理芯电子，所以赝势对结果的影响比对其他性质更大。选择赝势文件有两条规则：

- **壳层要完整。** 如果赝势包含 d 或 f 电子，就必须同时包含同一壳层的 s 和 p 电子，例如镓的 3s、3p 和 3d。否则会丢掉它们之间很强的交换作用，d 态朝错误的方向移动。用 PseudoDojo 的 *standard* 文件，GaAs 的 3d 态上移 2.7 eV；壳层完整时则下移 1.9 eV。[Rohlfing、Krüger 和 Pollmann (1995)](../reference/references.md#rohlfing1995) 在 CdS 中镉的 4d 态上也发现了这一点：只含 4d 时上移 2.2 eV，同时包含 4s 和 4p 时下移 0.7 eV。MDAPY 拒绝壳层不完整的文件。Ga、Ge、As、Se、In、Sn、Sb、Te、Tl、Pb、Bi 和 Po 的 *standard* 文件都有这个问题，请改用 [PseudoDojo](http://www.pseudo-dojo.org) 的 *stringent* 赝势表。对 Ga 和 As，这些文件需要约 1600 eV 的 `encut`。Br、I、Hf 和 Ta 在两个表中的壳层都不完整。
- **泛函要相同。** 和其他计算一样，赝势文件应当与 `DFT` 的泛函一致。

## 参数 { #parameters }

`gw(kpoints=None, bands=None, *, mesh=None, cutoff=None)`

`gw_band_structure(path, *, points=11, bands=None, mesh=None, cutoff=None)`

| 参数 | 默认值 | 含义 |
|---|---|---|
| `kpoints` | `mesh` 中不能由对称性互相得到的所有波矢 | (K, 3) 或 (3,)，以倒格矢为单位的分数坐标，可以不在 `mesh` 上 |
| `path` | | 晶格的名称，例如 `"fcc"`，或由特殊点构成的直线，与 [`band_structure`](bands.md) 相同 |
| `points` | 11 | 路径中每条直线上的波矢数，包括两端 |
| `bands` | 最高的四条占据带和最低的四条空带 | 第一条和最后一条能带，从 0 开始编号 |
| `mesh` | 自洽计算的网格 | 沿各倒格矢的波矢数，一个数或三个数。网格总是包含 Γ |
| `cutoff` | `encut` 的一半 | 响应函数的平面波的最大动能，单位 eV，最多为 `encut` 的三分之二 |

求和用多少条能带、频率怎样取，都不需要选择。`gw` 总是使用平面波能给出的全部能带，因为能带数和截断必须一起增加。如果能带太少，能量看起来已经随截断收敛，实际上仍是错的。[Shih 等 (2010)](../reference/references.md#shih2010) 用氧化锌说明了这一点：以前的计算用约 200 条能带，实际需要约 3000 条。

**网格。** 晶胞含两个原子时，可以先用 4 × 4 × 4。改用 6 以后，硅的直接带隙变化 0.004 eV，金刚石变化 0.06 eV。离开 Γ 时，硅需要更密的网格：在一般的波矢上，带隙的修正从 4 到 6 变化 0.05 eV，再到 8 变化 0.01 eV。晶胞越大，需要的波矢按比例越少。有些晶体需要更密的网格：氧化锌在 Γ 的带隙修正，网格为 4 时是 0.58 eV，为 6 时是 0.88 eV。`renormalization` 偏小就是网格不够的迹象，见[下文](#doubtful-energies)。这种晶体的自能在稀网格上的行为，见 [Rangel 等 (2020)](../reference/references.md#rangel2020)。

**截断。** 能量随 `cutoff` 收敛得很慢。因此 `gw` 用 `cutoff` 的 65 % 到 100 % 之间的八个截断分别计算，再取极限。`errors` 是只用其中较高的一半截断时极限值的变化量。要检验计算，请提高 `encut`，`cutoff` 的默认值也会随之提高。Γ 处的带隙，硅从 300 到 600 eV 变化 0.017 eV，金刚石从 800 到 1600 eV 变化 0.008 eV，MgO 在同一范围变化 0.025 eV，含 3d 电子的 GaAs 从 1200 到 2000 eV 变化 0.05 eV。这些[变化](verification.md#quasiparticle-energies-with-gw)最多是 `errors` 的三倍。单个态的变化可能更大，在 MgO 中达到 0.07 eV，是其 `errors` 的四倍。

## 结果 { #results }

`gw` 返回 `QuasiparticleEnergies`。S 是自旋数，K 是波矢数，B 是计算的能带数，能量的单位是 eV：

| 属性 | 类型 | 含义 |
|---|---|---|
| `energies` | (S, K, B) float64 | 准粒子能量，相对于 `fermi` |
| `errors` | (S, K, B) float64 | 仅由截断外推带来的不确定度，不包含网格、`encut`、赝势和 GW 近似本身的误差 |
| `kohn_sham` | (S, K, B) float64 | 泛函的能带能量，相对于 `fermi` |
| `exchange` | (S, K, B) float64 | 精确交换 |
| `correlation` | (S, K, B) float64 | 自能的关联部分，取在 `energies` 处 |
| `semilocal` | (S, K, B) float64 | 被这两部分替换的交换关联势。`energies = kohn_sham + exchange + correlation - semilocal` |
| `renormalization` | (S, K, B) float64 | Z，电子留在准粒子中的份额，带隙附近的态大多为 0.6 到 0.85 |
| `doubtful` | (S, K, B) bool | 需要你[检查](#doubtful-energies)的能量 |
| `gap`、`direct_gap` | float64 | 所计算的波矢和能带中最小的带隙，以及同一波矢上最小的带隙 |
| `kpoints` | (K, 3) float64 | 波矢 |
| `bands`、`occupied` | (2,)、(S,) int32 | 第一条和最后一条能带，以及占据带的条数 |
| `fermi` | float64 | 能量零点，与 `ElectronicStructure` 的相同 |
| `dielectric` | (3, 3) float64 | 电子的静态介电张量，采用无规相近似 |
| `mesh`、`cutoffs` | (3,) int32、(8,) float64 | 网格，以及以 eV 为单位的各个截断 |

`self_energy(kpoint, band, spin=0)` 返回一个态的自能的关联部分，共两个数组：能量和对应的值，范围是能带能量上下至少 4 eV。`kpoint` 是在 `kpoints` 中的索引，`band` 是能带的编号，与 `bands` 一样从 0 开始。

`gw_band_structure` 返回 `QuasiparticleBandStructure`，除上述内容外还有：

| 属性 | 类型 | 含义 |
|---|---|---|
| `distances` | (K,) float64 | 沿路径的距离，单位 1/Å |
| `labels` | (float64, str) 的元组 | 每个特殊点的距离和名称 |

**能量零点。** 同一晶体中各态之间、两种自旋之间的能量差有意义。没有表面的晶体无法确定能量到真空的距离。

### 可疑的能量 { #doubtful-energies }

准粒子能量就是电子的能量与自能相符的那个能量。通常只有一个这样的能量，`renormalization` 约为 0.75。遇到下面三种情况，`gw` 把能量标为 `doubtful`：`renormalization` 低于 0.6；有几个能量都满足方程；在 `self_energy` 的范围内没有解。有几个解时，取 `renormalization` 最大的一个；没有解时，把自能沿直线延长。如果可疑的是带隙两侧的能带，或者方程没有解，还会发出警告。

带隙两侧的能量可疑，多半说明网格太稀，请用更密的网格重新计算。氧化锌的 `renormalization` 在网格为 4 时是 0.56 到 0.62，为 6 时是 0.67 到 0.77。离带隙超过约 10 eV 的态常常被标出，这有物理原因：这样的电子会激发晶体的等离激元，不再有一个确定的能量。它们的能量与计算的细节有关，硅的最低能带会因此变化 0.03 eV，MgO 的氧 2s 态变化 0.1 eV。

## 能量有多准 { #how-good-the-energies-are }

下表列出 Γ 处的直接带隙，以及到 L 和 X 处最低空态的带隙，单位 eV，并与 [Klimeš、Kaltak 和 Kresse (2014)](../reference/references.md#klimes2014) 比较。他们采用相同的近似，用 PAW 计算，网格同样为 6：

| | Γ，MDAPY | 文献 | L，MDAPY | 文献 | X，MDAPY | 文献 |
|---|---:|---:|---:|---:|---:|---:|
| C | **7.50** | 7.43 | **10.47** | 10.38 | **6.25** | 6.23 |
| SiC | **7.24** | 7.35 | **6.53** | 6.62 | **2.37** | 2.42 |
| Si | **3.27** | 3.25 | **2.22** | 2.14 | **1.38** | 1.28 |
| MgO | **7.33** | 7.55 | **10.73** | 10.80 | **11.93** | 11.82 |

多数值的差别在 0.1 eV 以内，最大的是 MgO 在 Γ 处的 0.22 eV。赝势和设置都相同时，带隙附近的态 MDAPY 与 [ABINIT](verification.md#quasiparticle-energies-with-gw) 相差 0.01 到 0.02 eV。文献的计算采用不同的赝势，外推截断极限的方法也不同，还不清楚差别来自哪一个。

GW 的带隙依赖于出发点的泛函。从 PBE 出发时，对由 s 和 p 电子成键的晶体，带隙与实验值大多相差零点几 eV；氧化锌等含有平坦 d 带的晶体，带隙偏小得更多。[van Setten 等 (2017)](../reference/references.md#vansetten2017) 计算了 75 种不同类型的晶体，带隙比室温下的实验值平均低 0.18 eV，标准差为 0.63 eV。他们同样从 PBE 出发，但用等离激元极点模型处理频率。GW 的带隙不包含三种效应：原子的运动，它使金刚石的实验带隙减小约 0.4 eV（[Klimeš、Kaltak 和 Kresse 2014](../reference/references.md#klimes2014)）；激子，它使光吸收从低于带隙的能量开始；以及自旋轨道耦合。[Golze、Dvorak 和 Rinke (2019)](../reference/references.md#golze2019) 介绍了这种方法和它的各种变体。

## 花费 { #cost }

时间与原子数的四次方成正比，也正比于 `mesh` 的波矢数与对称性约化后波矢数的乘积，并随所计算的态的数目增加。采用默认的能带和对称性约化后的全部波矢时：

| 晶体 | 原子数 | `encut`，eV | `mesh` | V100 | MI250X 的一半 |
|---|---:|---:|---:|---:|---:|
| Si | 2 | 300 | 4 | 15 s | 12 s |
| Si | 16 | 300 | 2 | 6.5 分钟 | 3 分钟 |
| C | 2 | 800 | 4 | 22 s | 16 s |
| C | 16 | 800 | 2 | 13 分钟 | 5.5 分钟 |
| GaAs，含 3s3p3d，只算 Γ 和 X | 2 | 1200 | 2 | 8 分钟 | 3.5 分钟 |

**只用 Γ。** 晶胞很大时，在 `DFT` 中取 `kpoints=(1, 1, 1)`，或取 `mesh=1`，可能就够了。网格和 `kpoints` 都只有 Γ 时，能带是实函数，`gw` 就用实数计算：显存减半，在 V100 上用时不到一半，能量不变。硅取最高的两条占据带和最低的两条空带时需要：

| 原子数 | `encut`，eV | V100 | MI250X 的一半 | 显存 |
|---:|---:|---:|---:|---:|
| 16 | 300 | 9 s | 6 s | 2.7 GB |
| 32 | 300 | 1.5 分钟 | 50 s | 9.3 GB |
| 64 | 200 | 3.6 分钟 | 2 分钟 | 11 GB |

**不在网格上的波矢**需要求解更多的能带。硅取 300 eV 和 4 的网格时，在 V100 上，30 个波矢的路径用 30 s，66 个波矢的用 60 s。如果显存放不下全部能带，`gw` 每次用到时重新求解，用时更长。

含 3d 态的晶体贵得多，因为需要很高的截断能，电子也多。两个原子的 GaAs 用 1600 eV 和 2 的网格需要 18 GB 显存，16 个原子的 GaAs 则无法计算。

如果晶胞放不进 GPU 的显存，`gw` 会在开始之前报错。计算器带有 [`comm`](gpus.md#many-gpus) 时，各进程分担波矢。

## 适用范围 { #what-it-works-with }

`gw` 适用于有带隙的晶体，不考虑自旋或采用共线自旋，使用模守恒赝势和 LDA 或 GGA 泛函。以下情况不支持，会在计算之前抛出 `InvalidParameter`：

- 金属，以及用泛函计算时没有带隙的晶体，例如采用 PBE 的锗；
- 超软赝势和 PAW 数据集，以及[壳层不完整](#pseudopotentials)的赝势；
- 旋量，即非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`；
- r2SCAN、HSE06、DFT+U（`hubbard`）和 `electron_temperature`；
- `constrain_moments`、`total_magnetization`、`excitation`、`charge` 和 `dipole_correction`。

分子、平板模型和二维薄片可以运行，但能量随真空层厚度收敛得极慢，因为各周期镜像中的电子会互相屏蔽。不要对它们使用 `gw`。

## 错误 { #errors }

| 异常 | 何时出现 |
|---|---|
| `InvalidParameter` | `kpoints` 不是 (K, 3) 的波矢；路径不是 [`band_structure`](bands.md) 接受的路径，或 `points` 小于 2；`bands` 不是 0 到平面波数之间的两个数；`mesh` 或 `cutoff` 不是正数；`cutoff` 超过 `encut` 的三分之二 |
| `InvalidParameter` | 用 `self_energy` 取没有计算过的态 |
| `InvalidParameter` | 能带在 `mesh` 上，或在网格与 `kpoints` 相连的波矢上，没有带隙 |
| `InvalidParameter` | [不支持](#what-it-works-with)的设置或赝势，或晶胞放不进显存 |

## 定义 { #definition }

采用 hartree 原子单位。设 $\mathbf k$ 处的态 $n$ 的能量为 $\varepsilon$，准粒子能量 $E$ 满足

$$
E = \varepsilon + \Sigma_x + \Sigma_c(E) - \langle v_{xc} \rangle .
$$

$v_{xc}$ 只取价电子密度的势，因为 $\Sigma_x$ 和 $\Sigma_c$ 也只作用于价电子之间。体积为 $\Omega$ 的晶胞有 $N_k$ 个波矢，对 $\mathbf k + \mathbf q$ 处的每条能带 $m$，记

$$
w_{\mathbf G} = \frac{\sqrt{4\pi}}{|\mathbf q + \mathbf G|}\,
\langle n\mathbf k | e^{-i(\mathbf q + \mathbf G)\cdot\mathbf r} | m\,\mathbf k + \mathbf q\rangle ,
\qquad
M_m(z) = \frac{1}{N_k\Omega}\, w^\dagger\left[\epsilon^{-1}(\mathbf q, z) - 1\right] w ,
$$

交换部分为 $-\sum_{\mathbf q m} |w|^2/(N_k\Omega)$，对占据的 $m$ 求和。关联部分为

$$
\Sigma_c(E) = -\frac{1}{\pi}\int_0^\infty\! d\omega \sum_{\mathbf q m} M_m(i\omega)\,\frac{x}{x^2 + \omega^2}
+ \sum_{\mathbf q m} s_m\, M_m(|x|) ,
\qquad x = E - \varepsilon_m .
$$

$\epsilon = 1 + X$ 是 [RPA](rpa.md#definition) 的介电矩阵。对能量低于 $E$ 的空带，$s_m$ 为 1；对能量高于 $E$ 的占据带为 −1；对其他能带为 0。自能的这种写法叫做围道变形（contour deformation）。它是精确的，所以不需要等离激元极点之类的频率模型。在带隙两侧，所有 $s_m$ 都为零，只需要虚频率。

**频率。** 积分用 16 个点。对更深的态，还要在实轴上方紧邻处计算 $\epsilon$，间隔从 0.25 eV 开始。

**长波极限。** 在 $\mathbf q = 0$ 处库仑相互作用发散。MDAPY 计算对 $\mathbf q$ 的积分与网格求和之差，做法与求点电荷晶格能量的 Ewald 求和相同，并以介电张量作为空间的度规。$\mathbf q = 0$ 处响应的其余部分对 $\mathbf q$ 的方向取平均（[Freysoldt 等 2007](../reference/references.md#freysoldt2007)）。因此各向异性的晶体不论取向如何，能量都是对的。

**截断的极限。** 只要包含全部能带，能量与极限的差就与响应的平面波数成反比（[Klimeš、Kaltak 和 Kresse 2014](../reference/references.md#klimes2014)）。MDAPY 采用与 [`rpa`](rpa.md#definition) 相同的拟合，它的极限相同。

<!-- translated from 20c5b99c2603 -->
