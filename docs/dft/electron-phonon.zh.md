# 电声耦合 { #electron-phonon-coupling }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#electron-phonon-coupling)</p>

金属中的电子被声子散射，热电子由此加热原子。`electron_phonon` 从第一性原理计算这一耦合的强弱：由[微扰理论](dfpt.md)求出每个声子引起的势，再取它在电子态之间的矩阵元。它给出[双温模型](../simulation/two-temperature.md)中随电子温度变化的耦合系数 G，无需任何实测参数，还给出超导理论中的耦合常数 λ 和 Eliashberg 谱函数 α²F。它是 `ElectronicStructure` 的一个方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果：

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.simulation.controls import TwoTemperature
from mdapy.visualization import plot

aluminium = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
dft = DFT(500.0, kpoints=(16, 16, 16), sigma=0.27, tolerance=1e-10)
structure = electronic_structure(aluminium, dft)
coupled = structure.electron_phonon(4)  # 4 × 4 × 4 晶胞的声子

coupled.coupling([1000.0, 5000.0, 20000.0])  # W/(m³ K)：5.5e17、5.5e17、5.8e17
coupled.coupling_constant  # λ：0.42
coupled.coupling_moment  # meV²：344

# 双温模型所用的表
temperatures = np.linspace(300.0, 20000.0, 60)
electrons = TwoTemperature(
    (1, 1, 40), 96.0 * temperatures.mean(), 237.0, coupled.table(temperatures)
)

frequencies = np.linspace(0.0, 11.0, 300)
with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.plot(frequencies, coupled.spectral_function(frequencies, sigma=0.4))
    left.set_xlabel("frequency (THz)")
    left.set_ylabel(r"$\alpha^2F$")
    right.plot(temperatures / 1e3, coupled.coupling(temperatures) / 1e17)
    right.set_ylim(0.0, 8.0)
    right.set_xlabel("electron temperature ($10^3$ K)")
    right.set_ylabel("coupling ($10^{17}$ W m$^{-3}$ K$^{-1}$)")
    plot.save(fig, "images/electron-phonon-aluminium", formats=("png",))
```

![铝的谱函数和耦合系数](images/electron-phonon-aluminium.png)

*PBE 下铝的 Eliashberg 谱函数，以及其电子与原子的耦合系数随电子温度的变化。*

## 参数 { #parameters }

```text
structure.electron_phonon(supercell, *, mesh=None, temperature=20000.0,
                          sigma=None, symmetry=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `supercell` | int32 或 (3,) int32 | | | 声子的波矢，即这么多晶胞组成的超胞所对应的波矢，与 [`phonons`](dfpt.md) 中一样 |
| `mesh` | int32 或 (3,) int32 | `None` | | 对态对求和时电子沿各倒格矢方向的波矢数；态密度取两倍于此。`None` 表示使相邻间距不超过 0.2 1/Å 的最小数目 |
| `temperature` | float64 | `20000.0` | K | `coupling` 将被要求给出的最高电子温度：能带要达到它所需的能量 |
| `sigma` | float64 | `None` | eV | 代替两个能量 delta 函数中每一个的高斯函数宽度；`None` 表示宽度随能带而定 |
| `symmetry` | bool | `None` | | 像 `phonons` 中那样利用晶体对称性；`None` 表示 `True` |

声子所响应的自洽场，其 k 点、截断能和展宽都是计算器的设置，与 [`phonons`](dfpt.md) 一样，其密度先收敛到 1e-12 eV。

## 结果 { #results }

结果为 `ElectronPhononCoupling`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `phonons` | [`Phonons`](../properties/phonons.md#results) | | 同一响应给出的声子 |
| `wave_vectors` | (Q, 3) float64 | 倒格矢 | 超胞的全部波矢 |
| `frequencies` | (Q, 3N) float64 | THz | 各波矢处声子的频率，升序 |
| `mode_couplings` | (Q, 3N) float64 | | 每个声子的 λ；Γ 处的平动和不稳定模式为 0 |
| `coupling_constant` | float64 | | λ，对一个波矢的声子求和，再对波矢取平均 |
| `coupling_moment` | float64 | meV² | λ⟨ω²⟩ 乘以 ħ²，即 [`hot_electrons`](hot-electrons.md#the-coupling) 所用的量 |
| `fermi_density` | float64 | 1/eV | 费米能级处的态密度，每晶胞，计两个自旋 |
| `energies`, `strengths` | (F,) float64 | eV | 从费米能级算起的各能量处的耦合强度 H（[见下文](#definition)） |
| `dos_energies`, `dos` | (D,) float64 | eV, 1/eV | 态密度，每晶胞，计两个自旋 |
| `volume` | float64 | Å³ | 晶胞体积 |
| `mesh` | (3,) int32 | | 电子的波矢 |

`coupling(temperatures)` 给出以 K 为单位的电子温度处的 G（W/(m³ K)），`table(temperatures)` 给出 [`TwoTemperature`](../simulation/two-temperature.md) 所用的温度与数值对，`spectral_function(frequencies, sigma=0.2)` 给出以 THz 为单位的频率处的 α²F，每个声子用标准差为 `sigma`（THz）的高斯函数表示。

## 收敛 { #convergence }

G 和 λ⟨ω²⟩ 不依赖声子频率，收敛很快；λ 给慢声子较大的权重，需要更多波矢。需要收敛两套网格：声子的网格 `supercell` 和电子的网格 `mesh`。下表为 PBE 结果，铝的密度在 16<sup>3</sup> 个 k 点上求得（6<sup>3</sup> 的声子网格用 18<sup>3</sup>），铜和金在 12<sup>3</sup> 上（8<sup>3</sup> 的声子网格用 16<sup>3</sup>），G 的单位为 10<sup>17</sup> W/(m³ K)：

| 金属 | `supercell` | `mesh` | G，300 K | G，10 000 K | λ |
|---|---|---|---|---|---|
| 铝 | 4 | 12 | 5.29 | 5.61 | 0.42 |
| | 4 | 16 | 5.42 | 5.62 | 0.41 |
| | 4 | 24 | 5.46 | 5.68 | 0.40 |
| | 6 | 12 | 5.45 | 5.60 | 0.47 |
| | 8 | 12 | 5.67 | 5.76 | 0.48 |
| | 8 | 16 | 5.62 | 5.69 | 0.46 |
| 铜 | 4 | 8 | 1.06 | 3.37 | 0.16 |
| | 4 | 12 | 0.95 | 3.37 | 0.13 |
| | 4 | 16 | 0.91 | 3.40 | 0.12 |
| | 6 | 12 | 0.92 | 3.31 | 0.13 |
| | 6 | 16 | 0.90 | 3.30 | 0.12 |
| | 8 | 12 | 0.92 | 3.29 | 0.13 |
| 金 | 4 | 8 | 0.24 | 0.67 | 0.20 |
| | 4 | 12 | 0.22 | 0.67 | 0.17 |
| | 4 | 16 | 0.22 | 0.68 | 0.16 |
| | 6 | 12 | 0.21 | 0.65 | 0.16 |
| | 6 | 16 | 0.21 | 0.65 | 0.15 |
| | 8 | 12 | 0.21 | 0.65 | 0.16 |

默认的 `mesh`（此处沿各矢量为 14 到 16）配合 `supercell` 为 4，所得三种金属的 G 与最密网格的结果相差在 6 % 以内。

计算器的 `kpoints` 应取为 `supercell` 的整数倍。金属的声子需要 k 处和 k + **q** 处的电子；当网格不包含 **q** 时，这是两套网格，其密度相差 k 点的误差，恢复力中就带有这一差别。铝中它很小；铜在倒格矢的八分之一处，用 12<sup>3</sup> 和 18<sup>3</sup> 个 k 点时出现虚频（低至 −4.1 和 −2.3 THz），用 16<sup>3</sup> 时得到正确值 2.0 和 3.3 THz。`electron_phonon` 会对此给出警告。

`mode_couplings` 在 Γ 处为零，因此 λ 中缺少 Γ 在网格中所占的那一小格，这部分与沿一条边的晶胞数的平方成反比地减小。

## 耦合系数与态密度 { #the-coupling-and-the-density-of-states }

[`hot_electrons`](hot-electrons.md#the-coupling) 由态密度和一个数 `coupling_moment` 得到 G，对所有态用同一个矩阵元。`electron_phonon` 计算这个数，此外还计算每个能量处的矩阵元。当 s 电子和 d 电子耦合强度相近时，两者给出的结果相同：铝在 20 000 K 以下相差在 4 % 以内。在铜和金中，d 带电子的耦合弱于费米能级处的电子：在 1000 K 时正确的常数矩阵元，在 10 000 K 时给出的铜耦合系数是实际的 2.8 倍，金是 1.6 倍。对热电子能够触及其 d 带的金属，应使用 `electron_phonon` 的 `table`，而不是 `coupling_moment`。

G 随电子温度的变化仅来自占据数：能带、矩阵元和声子都是自洽场的结果，默认即基态的。带 `electron_temperature` 的计算器则给出热电子下的这些量。

## 错误 { #errors }

| 错误 | 触发条件 |
|---|---|
| `InvalidParameter` | `smearing="fixed"`，或费米能级处没有态：即绝缘体 |
| `InvalidParameter` | 自旋（`magmoms`）、旋量、超软赝势或 PAW 数据集，矩阵元目前还不支持 |
| `InvalidParameter` | [`phonons`](dfpt.md) 拒绝的情况：r2SCAN、HSE06、DFT+U（`hubbard`）、`constrain_moments`、`total_magnetization`、`charge`、`dipole_correction` 等 |
| `InvalidParameter` | `supercell`、`mesh`、`temperature` 或 `sigma` 不为正 |
| `InvalidParameter` | `coupling` 和 `table`：温度不为正，或高于能带所能覆盖的温度；`table` 中不同的温度少于两个 |
| `CalculationFailed` | 某条能带或响应不收敛 |
| 警告 | 计算器的 `kpoints` 不是 `supercell` 的整数倍（见[收敛](#convergence)） |

## 定义 { #definition }

考虑原子沿某方向的位移 $u_p$（$p = (I, a)$），它按波矢 $\mathbf q$ 逐晶胞变化；对它引起的整个势的变化（经电子屏蔽），矩阵元为

$$
d^p_{mn}(\mathbf k, \mathbf q) = \langle \psi_{\mathbf k+\mathbf q, m} |
\frac{\partial V}{\partial u_p} | \psi_{\mathbf k n} \rangle ,
$$

在 $\mathbf q = 0$ 处扣除费米能级的移动。对频率为 $\omega$、偏振为 $e_p$ 的声子 $\nu$，$|g_\nu|^2 = \frac{\hbar}{2\omega} |\sum_p e_p d^p / \sqrt{M_p}|^2$，并有

$$
\lambda_{\mathbf q\nu} = \frac{2}{\hbar\omega_{\mathbf q\nu} N(\varepsilon_F)} \Big\langle \sum_{mn} |g_\nu|^2\,
\delta(\varepsilon_{\mathbf k n} - \varepsilon_F)\, \delta(\varepsilon_{\mathbf k+\mathbf q, m} - \varepsilon_F) \Big\rangle_{\mathbf k},
\qquad
\alpha^2F(\omega) = \frac12 \Big\langle \sum_\nu \omega_{\mathbf q\nu} \lambda_{\mathbf q\nu}\, \delta(\omega - \omega_{\mathbf q\nu}) \Big\rangle_{\mathbf q},
$$

$N$ 为单个自旋的态密度（[Savrasov and Savrasov 1996](../reference/references.md#savrasov1996)）。温度为 $T_e$ 的电子按 Fermi 黄金定则把能量传给温度为 $T$ 的声子。当声子能量远小于 $k_B T$ 时，功率为 $G (T_e - T)$，其中（[Allen 1987](../reference/references.md#allen1987)）

$$
G(T_e) = \frac{4\pi k_B}{\hbar\Omega} \int \left(-\frac{\partial f}{\partial\varepsilon}\right) H(\varepsilon)\, d\varepsilon ,
\qquad
H(\varepsilon) = \Big\langle \sum_{mn} \sum_p \frac{\hbar^2}{2 M_p} |d^p_{mn}|^2\,
\delta(\varepsilon_{\mathbf k n} - \varepsilon)\, \delta(\varepsilon_{\mathbf k+\mathbf q, m} - \varepsilon) \Big\rangle_{\mathbf k, \mathbf q},
$$

$\Omega$ 为晶胞体积，计两个自旋：一个波矢的各声子的 $\hbar\omega |g_\nu|^2$ 之和等于对各位移的求和，与声子本身如何无关。在费米能级处 $\hbar^2\lambda\langle\omega^2\rangle = 2 H(\varepsilon_F) / N(\varepsilon_F)$，若 $H \propto N^2$，耦合系数就是 [`hot_electrons`](hot-electrons.md#the-coupling) 的结果。低于晶格的 Debye 温度时声子是量子化的，G 会下降，这一形式没有包含。

两个 delta 函数分别是 $\delta(\varepsilon_n - \varepsilon_m)$ 和 $\delta(\frac{\varepsilon_n + \varepsilon_m}{2} - \varepsilon)$，各用一个高斯函数表示，其宽度等于其自变量从网格的一点到下一点的变化量（[Yates et al. 2007](../reference/references.md#yates2007)）。对每个 $\mathbf q$，电子网格取不同的起点，并避开所有对称面：若落在对称面上，网格的整个面上会出现能量相等的态对。$\langle \sum d^{p*} d^{p'} \delta\delta \rangle$ 的矩阵像[动力学矩阵](dfpt.md#definition)那样在每个 $\mathbf q$ 的星上变换搬运。

<!-- translated from e7d8a71e8ec3 -->
