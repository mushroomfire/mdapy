# 化学键：COHP 与 COOP

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

原子对的晶体轨道 Hamilton 布居（COHP）把每个态的能量分配到各化学键上：该态使两个原子成键处为负，反键处为正。它积分到费米能级得到 ICOHP，衡量键的强度；晶体轨道重叠布居（COOP）用重叠做同样的事，以电子数为单位，成键态处为正。`cohp` 对距离小于截断值的每一对原子给出二者，做法同 LOBSTER 的投影 COHP，基于赝势的赝轨道并按 Löwdin 方法正交归一化，即[投影态密度](projections.md)所用的轨道。它是 `ElectronicStructure` 的方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果，该函数运行一次自洽场；下面的 `structure` 就是这样一个对象。

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
structure = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
# 直到第二近邻的原子对
bonds = structure.cohp(4.0, energies=np.linspace(-13.0, 6.0, 1901))
bonds.distances  # Å：2.352 出现四次，然后 3.840 出现十二次
bonds.icohp[0]  # eV：每个键 -5.52，第二近邻 -0.004
bonds.icoop[0]  # 电子数：0.379 和 -0.059
bonds.spilling, bonds.completeness  # 0.009 和 0.98

nearest = bonds.distances < 3.0
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(-bonds.cohp[0, nearest].mean(axis=0), bonds.energies, label="2.35 Å")
    ax.plot(-bonds.cohp[0, ~nearest].mean(axis=0), bonds.energies, label="3.84 Å")
    ax.axvline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("−COHP (eV per eV)")
    ax.set_ylabel("energy (eV)")
    ax.legend()
    plot.save(fig, "images/electronic-cohp", formats=("png",))
```

![硅的 COHP](images/electronic-cohp.png)

*硅中化学键的 −COHP，向右为成键：费米能级（位于 0）以下的价带使最近邻成键，带隙以上的导带是反键的；相距 3.84 Å 的第二近邻几乎不成键。*

## 参数 { #parameters }

`cohp(cutoff, mesh=None, *, energies=None, sigma=None, bands=None)`

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `cutoff` | float64 | | 距离小于此值（Å）的原子对，每对一次；也包括原子与它自身的镜像 |
| `mesh` | int32 或三个整数 | 使每个倒格矢方向上相邻点间距不超过 0.15 1/Å、且超胞厚度超过 `cutoff` 四倍的最少个数 | 沿每个倒格矢的波矢数，过 Γ 点的网格；对应超胞的厚度必须超过 `cutoff` 的两倍 |
| `energies` | float64 数组 | 同 `dos` | 给出曲线的能量点（eV），相对费米能级 |
| `sigma` | float64 | `None` | 曲线中每个态的 Gauss 展宽宽度（eV）；默认用线性四面体方法。积分量始终用四面体 |
| `bands` | int32 | 赝轨道函数数目的四倍 | 每个波矢处求解的能带数，应多于晶胞赝轨道函数数 |

## 结果 { #results }

`CrystalOrbitalPopulations`，其中 S 在共线自旋时为 2（先向上后向下），否则为 1：

| 属性 | 类型 | 含义 |
|---|---|---|
| `pairs` | (P, 5) int32 | 每对原子的第一个原子、第二个原子，以及第二个原子镜像所在的晶胞（沿盒子矢量的三个整数）；按第一个原子排序，再按距离排序 |
| `distances` | (P,) float64 | 每对原子的距离，Å |
| `energies` | (F,) float64 | 曲线的能量点，eV，相对费米能级 |
| `cohp` | (S, P, F) float64 | 每对原子的 COHP，eV 每 eV，态成键处为负 |
| `coop` | (S, P, F) float64 | 每对原子的 COOP，电子数每 eV，态成键处为正 |
| `icohp` | (S, P) float64 | 积分到费米能级的 COHP，eV |
| `icoop` | (S, P) float64 | 积分到费米能级的 COOP，电子数 |
| `spilling` | float64 | 占据态落在赝轨道之外的部分 |
| `completeness` | float64 | 赝轨道的任一组合能被能带容纳的最小比例（对各波矢取最小） |
| `fermi` | float64 | 自洽场的费米能级，eV |
| `mesh` | (3,) int32 | 沿每个倒格矢的波矢数 |

无自旋时布居包含两种自旋。原子与自身镜像构成的原子对只列出一次，取第一个非零晶胞指标为正的镜像；两个不同原子构成的原子对也只列一次。一个原子与其所有近邻的键，就是它作为第一个或第二个原子参与的那些原子对。

## 能带与赝轨道 { #bands-and-pseudo-orbitals }

ICOHP 依赖于局域基组：这里的赝轨道是赝势文件中带有的、生成赝势时原子的态，而 LOBSTER 对自由原子拟合自己的函数。数值应在同一套赝势内比较，与其他程序比较时看符号和曲线形状。spilling 说明赝轨道漏掉了多少占据态：超过约 5% 时布居不可信，例如赝势只含原子占据轨道时（镁只有 3s 而没有 3p）。

赝轨道的成分延伸到远高于费米能级的能带，因此它们之间的 Hamilton 量需要很多能带：默认是晶胞赝轨道函数数目的四倍；其中只取能量低于最后一条能带在整个网格上最低能量的态，这一能量上限对每个波矢都相同。completeness 接近 1 说明能带够用。上面硅的最近邻键在 32 条能带时为 −5.52 eV，16 条时为 −5.17 eV（completeness 0.79），64 条时为 −5.54 eV。盒子中的分子或平板模型需要多得多的能带：真空中的态挤占了费米能级以上的能带。应增大 `bands`，直到 completeness 接近 1 且积分值不再变化。

## 错误 { #errors }

遇到以下情况 `cohp` 抛出 `InvalidParameter`：旋量的能带、激发态、非正的 cutoff 或 `sigma`、`bands` 不多于赝轨道函数数、没有距离小于 cutoff 的原子对、网格不是一个或三个正整数或其超胞厚度不超过 cutoff 的两倍；当某条能带不收敛或能带无法容纳每个赝轨道时抛出 `CalculationFailed`（应增加 `bands`）。

## 定义 { #definition }

在每个波矢 **k** 处，能量为 ε<sub>n</sub> 的 B 条能带 ψ<sub>n</sub> 投影到原子的 F 个赝轨道 φ<sub>μ</sub> 上，使用超软和 PAW 赝势的重叠算符 S，赝轨道的重叠矩阵 O<sub>μν</sub> = ⟨φ<sub>μ</sub>|S|φ<sub>ν</sub>⟩ 按 [Löwdin (1950)](../reference/references.md#lowdin1950) 的方法使它们正交归一化：

$$
\tilde C = O^{-1/2} \langle \phi | S | \psi \rangle, \qquad
U = (\tilde C \tilde C^\dagger)^{-1/2}\, \tilde C, \qquad
\tilde H(\mathbf k) = U \operatorname{diag}(\varepsilon)\, U^\dagger,
$$

U 是能带在正交归一函数上的系数，并对能带正交归一化（[Sánchez-Portal et al. 1995](../reference/references.md#sanchezportal1995)，[Maintz et al. 2013](../reference/references.md#maintz2013)）。原胞中函数 μ 与晶胞 **R** 中函数 ν 之间的 Hamilton 量为 $H_{\mu\nu}(\mathbf R) = \frac{1}{K} \sum_{\mathbf k} e^{-2\pi i \mathbf k \cdot \mathbf R}
\tilde H_{\mu\nu}(\mathbf k)$（对网格的 K 个波矢求和），原胞中原子 A 与晶胞 **R** 中原子 B 这一对的 COHP 为

$$
\mathrm{COHP}_{AB}(E) = \frac{1}{K} \sum_{\mathbf k, n} \operatorname{Re}\Big[
e^{2\pi i \mathbf k \cdot \mathbf R} \sum_{\mu \in A,\, \nu \in B}
U^*_{\mu n} U_{\nu n} H_{\mu\nu}(\mathbf R) \Big]\, \delta(E - \varepsilon_n),
$$

无自旋时乘以 2（两种自旋）（[Dronskowski and Blöchl 1993](../reference/references.md#dronskowski1993)）。从另一端看这一对原子（B 在原胞、A 在晶胞 −**R** 中）布居相同，不再重复列出。COOP 则取赝轨道本身的系数 $O^{-1/2} U$，并用它们的重叠 $O(\mathbf R)$ 代替 $H(\mathbf R)$（[Hughbanks and Hoffmann 1983](../reference/references.md#hughbanks1983)）。能带在整个网格上求解，−**k** 处的取 **k** 处的复共轭；简并组中的各态均分布居，曲线像态密度一样用线性四面体方法或 Gauss 展宽。利用自洽场的对称性时，由对称操作互相转换的原子对取平均值，否则金属的四面体（沿某一条对角线切分）会使它们略有差别。

!!! quote "请引用"
    [Dronskowski and Blöchl (1993)](../reference/references.md#dronskowski1993)；COOP 请引用 [Hughbanks and Hoffmann (1983)](../reference/references.md#hughbanks1983)；平面波投影请引用 [Deringer et al. (2011)](../reference/references.md#deringer2011) 和 [Maintz et al. (2013)](../reference/references.md#maintz2013)。

<!-- translated from 287dd668bd96 -->
