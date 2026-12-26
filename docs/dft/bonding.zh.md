# 化学键：COHP 与 COOP

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

两个原子之间的键有多强？是哪些电子态让它们成键？晶体轨道哈密顿布居（COHP）把每个电子态的能量分给各个原子对，由此回答这两个问题。一个态使两个原子成键时，这对原子分到的值为负；反键时为正。COHP 积分到费米能级得到 ICOHP，它衡量键的强度。晶体轨道重叠布居（COOP）按轨道的重叠来分配电子，而不是能量，成键处为正。

`cohp` 对距离小于截断半径的每一对原子计算这两个量，方法与 LOBSTER 的投影 COHP 相同。它使用的轨道是赝势中的赝轨道，并按 Löwdin 的方法正交归一化；[投影态密度](projections.md)用的也是这组轨道。`cohp` 是 `ElectronicStructure` 的方法，这个对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 做一次自洽计算后返回：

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

*硅中各化学键的 −COHP，成键态朝右，费米能级在 0 处。费米能级以下的价带使最近邻原子成键，带隙以上的导带是反键的。相距 3.84 Å 的第二近邻几乎不成键。*

## 参数 { #parameters }

`cohp(cutoff, mesh=None, *, energies=None, sigma=None, bands=None)`

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `cutoff` | float64 | | 原子对的最大距离，单位 Å。每个原子对只列一次；原子也可以与自身的周期镜像组成原子对 |
| `mesh` | int32 或三个整数 | 满足以下条件的最小数目：相邻波矢间距不超过 0.15 1/Å，且对应的超胞厚度大于 `cutoff` 的四倍 | 沿各倒格矢的波矢数，网格经过 Γ 点。晶胞按这些数目重复后，厚度必须大于 `cutoff` 的两倍 |
| `energies` | float64 数组 | 同 `dos` | 曲线的能量点，单位 eV，相对于费米能级 |
| `sigma` | float64 | `None` | 曲线中每个态的高斯展宽宽度，单位 eV。默认用线性四面体方法画曲线；积分值始终用四面体方法计算 |
| `bands` | int32 | 赝轨道函数数目的四倍 | 每个波矢处求解的能带数，必须大于晶胞中赝轨道函数的数目 |

## 结果 { #results }

`cohp` 返回 `CrystalOrbitalPopulations`。表中 P 是原子对的数目，F 是能量点的数目，S 是自旋的数目：共线自旋时为 2，先自旋向上，后自旋向下；其他情况为 1。

| 属性 | 类型 | 含义 |
|---|---|---|
| `pairs` | (P, 5) int32 | 每个原子对的第一个原子、第二个原子，以及第二个原子所在的晶胞（沿盒子矢量的三个整数）。先按第一个原子排序，再按距离排序 |
| `distances` | (P,) float64 | 每对原子的距离，Å |
| `energies` | (F,) float64 | 曲线的能量点，eV，相对于费米能级 |
| `cohp` | (S, P, F) float64 | 每对原子的 COHP，eV/eV，成键处为负 |
| `coop` | (S, P, F) float64 | 每对原子的 COOP，电子数/eV，成键处为正 |
| `icohp` | (S, P) float64 | 积分到费米能级的 COHP，eV |
| `icoop` | (S, P) float64 | 积分到费米能级的 COOP，电子数 |
| `spilling` | float64 | 占据态中赝轨道无法描述的比例 |
| `completeness` | float64 | 能带对赝轨道的描述有多完整：在最差的波矢处，最差的赝轨道组合能被能带描述的比例；能带完备时为 1 |
| `fermi` | float64 | 自洽计算的费米能级，eV |
| `mesh` | (3,) int32 | 沿各倒格矢的波矢数 |

不考虑自旋时，布居是两种自旋之和。

每个原子对在 `pairs` 中只出现一次。原子与自身的周期镜像组成原子对时，只列出第一个非零晶胞指标为正的那个镜像。要找一个原子的所有键，应取它作为第一个原子和作为第二个原子的全部原子对。

## 能带与赝轨道 { #bands-and-pseudo-orbitals }

**赝轨道。** ICOHP 的数值依赖于所用的局域轨道。MDAPY 使用赝势文件中的赝轨道，即生成赝势时所用原子的态；LOBSTER 则用自己的函数去拟合自由原子。因此，只能在同一套赝势内比较数值；与其他程序比较时，应比较正负号和曲线的形状。

`spilling` 是占据态中赝轨道漏掉的比例。它超过约 5 % 时，布居不可信。如果赝势只包含原子的占据轨道，例如镁只有 3s 而没有 3p，就会出现这种情况。

**能带。** 赝轨道与远高于费米能级的能带也有重叠，所以计算赝轨道之间的哈密顿量需要很多能带。默认情况下，`cohp` 求解的能带数是晶胞中赝轨道函数数目的四倍。它只使用低于某一能量的态，这个能量对所有波矢都相同，等于最高一条能带在网格上的最低能量。

能带足够时，`completeness` 接近 1。以上面的硅为例，最近邻键的 ICOHP 在 32 条能带时为 −5.52 eV，16 条时为 −5.17 eV（completeness 为 0.79），64 条时为 −5.54 eV。盒子中的分子或平板模型需要多得多的能带，因为真空在费米能级以上带来许多态。应增大 `bands`，直到 completeness 接近 1，且积分值不再变化。

## 错误 { #errors }

以下情况 `cohp` 抛出 `InvalidParameter`：

- 非共线自旋或自旋轨道耦合（这时能带是旋量），以及[激发态](excited-states.md)；
- `cutoff` 或 `sigma` 不是正数，或 `cutoff` 之内没有任何原子对；
- `bands` 不大于赝轨道函数的数目；
- `mesh` 不是一个或三个正整数，或对应的超胞厚度不大于截断半径的两倍。

如果有能带不收敛，或者能带完全漏掉了某个赝轨道，则抛出 `CalculationFailed`。遇到后一种情况，应增大 `bands`。

## 定义 { #definition }

在每个波矢 **k** 处，把能量为 ε<sub>n</sub> 的能带 ψ<sub>n</sub> 投影到各原子的赝轨道 φ<sub>μ</sub> 上。S 是超软赝势和 PAW 赝势的重叠算符。按 [Löwdin (1950)](../reference/references.md#lowdin1950) 的方法，用赝轨道的重叠矩阵 O<sub>μν</sub> = ⟨φ<sub>μ</sub>|S|φ<sub>ν</sub>⟩ 使投影正交归一：

$$
\tilde C = O^{-1/2} \langle \phi | S | \psi \rangle, \qquad
U = (\tilde C \tilde C^\dagger)^{-1/2}\, \tilde C, \qquad
\tilde H(\mathbf k) = U \operatorname{diag}(\varepsilon)\, U^\dagger,
$$

其中 $U$ 是能带在正交归一函数上的系数，这些系数本身也经过了正交归一化（[Sánchez-Portal 等 1995](../reference/references.md#sanchezportal1995)，[Maintz 等 2013](../reference/references.md#maintz2013)）。原点晶胞中的函数 μ 与晶胞 **R** 中的函数 ν 之间的哈密顿量为 $H_{\mu\nu}(\mathbf R) = \frac{1}{K} \sum_{\mathbf k} e^{-2\pi i \mathbf k \cdot \mathbf R} \tilde H_{\mu\nu}(\mathbf k)$，其中 K 是网格的波矢数。原点晶胞中的原子 A 与晶胞 **R** 中的原子 B 之间的 COHP 为

$$
\mathrm{COHP}_{AB}(E) = \frac{1}{K} \sum_{\mathbf k, n} \operatorname{Re}\Big[
e^{2\pi i \mathbf k \cdot \mathbf R} \sum_{\mu \in A,\, \nu \in B}
U^*_{\mu n} U_{\nu n} H_{\mu\nu}(\mathbf R) \Big]\, \delta(E - \varepsilon_n),
$$

不考虑自旋的计算要再乘以 2，以计入两种自旋（[Dronskowski 和 Blöchl 1993](../reference/references.md#dronskowski1993)）。同一个原子对也可以从另一端来看，即 B 在原点晶胞、A 在晶胞 −**R** 中，这时布居相同，所以不重复列出。

计算 COOP 时，用赝轨道本身的系数 $O^{-1/2} U$ 代替 $U$，用赝轨道的重叠 $O(\mathbf R)$ 代替 $H(\mathbf R)$（[Hughbanks 和 Hoffmann 1983](../reference/references.md#hughbanks1983)）。

求和遍历整个网格，其中 −**k** 处的能带是 **k** 处能带的复共轭。简并态平分它们的布居。与态密度一样，曲线用线性四面体方法或高斯展宽得到。如果自洽计算利用了晶体的对称性，对称性等价的原子对都取它们的平均值。若不取平均，金属中这些值会略有差别，因为四面体是沿网格的某一条对角线切分的。

!!! quote "请引用"
    COHP 请引用 [Dronskowski 和 Blöchl (1993)](../reference/references.md#dronskowski1993)；COOP 请引用 [Hughbanks 和 Hoffmann (1983)](../reference/references.md#hughbanks1983)；平面波的投影请引用 [Deringer 等 (2011)](../reference/references.md#deringer2011) 和 [Maintz 等 (2013)](../reference/references.md#maintz2013)。

<!-- translated from 365537043792 -->
