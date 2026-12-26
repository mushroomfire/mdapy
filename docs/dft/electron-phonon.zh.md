# 电声耦合 { #electron-phonon-coupling }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#electron-phonon-coupling)</p>

金属中的电子会被原子的振动（声子）散射。被激光脉冲或快速离子加热的电子，就通过这种散射把能量传给原子。`electron_phonon` 计算这种耦合的强度，不需要任何实验参数。结果有两种用途：

- **耦合系数 G** 随电子温度的变化，是[双温模型](../simulation/two-temperature.md)的输入。
- **耦合常数 λ** 和 Eliashberg 谱函数 α²F，在超导理论中描述电子与声子的相互作用。

这个函数先用[微扰理论](dfpt.md)计算每个声子引起的势的变化，再计算这一变化在电子态之间的矩阵元。它是 `ElectronicStructure` 的方法，该对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 返回：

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

*用 PBE 计算的铝。左：Eliashberg 谱函数。右：电子与原子的耦合系数随电子温度的变化。*

## 参数 { #parameters }

```text
structure.electron_phonon(supercell, *, mesh=None, temperature=20000.0,
                          sigma=None, symmetry=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `supercell` | int32 或 (3,) int32 | | | 声子波矢的网格，用等价超胞的大小表示，与 [`phonons`](dfpt.md) 相同 |
| `mesh` | int32 或 (3,) int32 | `None` | | 对电子态对求和时，沿各倒格矢的电子波矢数。态密度使用两倍的数目。`None` 表示取间距不超过 0.2 1/Å 的最小数目 |
| `temperature` | float64 | `20000.0` | K | 调用 `coupling` 或 `table` 时要用的最高电子温度。它决定能带要计算到多高的能量 |
| `sigma` | float64 | `None` | eV | 高斯函数 exp(−(ε/σ)²) 的宽度 σ，两个能量 delta 函数都用这种高斯函数代替。`None` 表示宽度随[能带的斜率](#definition)调整 |
| `symmetry` | bool | `None` | | 是否利用晶体的对称性，与 `phonons` 相同，但只用把每个原子移到质量相同的原子上的操作；`None` 表示 `True` |

声子计算的 k 点、截断能和展宽都取自计算器。与 [`phonons`](dfpt.md) 一样，密度先收敛到 1e-12 eV。

## 结果 { #results }

`electron_phonon` 返回 `ElectronPhononCoupling`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `phonons` | [`Phonons`](../properties/phonons.md#results) | | 同一次计算得到的声子 |
| `wave_vectors` | (Q, 3) float64 | 倒格矢 | 网格上的所有声子波矢 |
| `frequencies` | (Q, 3N) float64 | THz | 各波矢处的声子频率，按升序排列 |
| `mode_couplings` | (Q, 3N) float64 | | 每个声子的 λ；Γ 处的平移和不稳定的模式为 0 |
| `coupling_constant` | float64 | | λ，先对每个波矢的声子求和，再对波矢取平均 |
| `coupling_moment` | float64 | meV² | λ⟨ω²⟩ 乘以 ħ²，即 [`hot_electrons`](hot-electrons.md#the-coupling) 所要求的形式 |
| `fermi_density` | float64 | 1/eV | 费米能级处的态密度，每晶胞，包括两种自旋 |
| `energies`, `strengths` | (F,) float64 | eV | 耦合强度 H 随能量的变化，能量相对于费米能级（见[定义](#definition)） |
| `dos_energies`, `dos` | (D,) float64 | eV, 1/eV | 态密度，每晶胞，包括两种自旋 |
| `volume` | float64 | Å³ | 晶胞的体积 |
| `mesh` | (3,) int32 | | 电子波矢的网格 |

它有三个方法：

- `coupling(temperatures)` 返回给定电子温度（K）下的 G，单位为 W/(m³ K)。
- `table(temperatures)` 返回温度和数值两个数组，即 [`TwoTemperature`](../simulation/two-temperature.md) 所要求的形式。
- `spectral_function(frequencies, sigma=0.2)` 返回给定频率（THz）处的 α²F。每个声子用标准差为 `sigma`（THz）的高斯函数展宽。

## 收敛 { #convergence }

有两套网格需要收敛：声子的 `supercell` 和电子的 `mesh`。G 和 λ⟨ω²⟩ 与声子频率无关，收敛很快。λ 中低频声子的权重更大，需要更多波矢。

下表列出用 PBE 计算的 G，单位为 10<sup>17</sup> W/(m³ K)。计算密度时，铝使用 16<sup>3</sup> 个 k 点（`supercell` 为 6 时用 18<sup>3</sup>），铜和金使用 12<sup>3</sup> 个（`supercell` 为 8 时用 16<sup>3</sup>）。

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

对这些金属，默认的 `mesh` 沿每个方向有 14 到 16 个波矢。`supercell` 为 4 时，三种金属的 G 与最密网格的结果相差都在 6 % 以内。

**`kpoints` 应取 `supercell` 的整数倍。** 计算金属的声子需要 **k** 处和 **k** + **q** 处的电子。如果 k 点网格不包含 **q**，这就是两套不同的网格。它们的密度之差与 k 点的误差相当，这个差别会进入恢复力。铝受到的影响很小。而在铜中，在倒格矢的八分之一处，用 12<sup>3</sup> 和 18<sup>3</sup> 个 k 点得到的频率是虚数（低至 −4.1 和 −2.3 THz）。用 16<sup>3</sup> 个 k 点则得到正确的 2.0 和 3.3 THz。如果 `kpoints` 不是 `supercell` 的整数倍，`electron_phonon` 会发出警告。

**λ 缺少 Γ 附近声学声子的贡献。** 在 Γ 点上，它们的 `mode_couplings` 为零，因此网格中围绕这个点的那一格不包含它们的贡献。缺少的部分按 1/N² 减小，N 是 `supercell` 一条边上的晶胞数。

## 耦合系数与态密度 { #the-coupling-and-the-density-of-states }

[`hot_electrons`](hot-electrons.md#the-coupling) 提供了一种更简单的方法来计算 G。它使用态密度和一个数 `coupling_moment`，并假定所有态的矩阵元都相同。`electron_phonon` 也计算这个数，此外还计算每个能量处的矩阵元。

- **如果 s 电子和 d 电子的耦合同样强，** 两种方法的结果一致。对铝，直到 20 000 K，两者最多相差 4 %。
- **在铜和金中，** d 电子的耦合比费米能级处的电子弱。如果用一个在 1000 K 时正确的常数矩阵元，10 000 K 时得到的耦合系数对铜是正确值的 2.8 倍，对金是 1.6 倍。

因此，如果热电子能到达金属的 d 带，应使用 `electron_phonon` 的 `table`，而不是 `coupling_moment`。

G 只通过占据数随电子温度变化。能带、矩阵元和声子始终来自自洽计算，默认是基态的。要计算热电子情况下的这些量，应在计算器中设置 `electron_temperature`。

## 错误 { #errors }

| 错误 | 触发条件 |
|---|---|
| `InvalidParameter` | `smearing="fixed"`，或体系是绝缘体，在费米能级处没有态 |
| `InvalidParameter` | 使用了自旋（`magmoms`）、旋量、超软赝势或 PAW 数据集，目前还不支持 |
| `InvalidParameter` | 使用了 [`phonons`](dfpt.md) 不支持的其他设置：r2SCAN、HSE06、[热电子泛函](functionals.md#free-energies-for-hot-electrons)、DFT+U（`hubbard`）、`constrain_moments`、`total_magnetization`、`excitation`、`charge` 或 `dipole_correction` |
| `InvalidParameter` | `supercell`、`mesh`、`temperature` 或 `sigma` 不是正数 |
| `InvalidParameter` | 在 `coupling` 和 `table` 中，温度不是正数，或对已计算的能带来说太高；在 `table` 中，不同的温度少于两个 |
| `CalculationFailed` | 有能带不收敛，或响应不收敛 |
| 警告 | 计算器的 `kpoints` 不是 `supercell` 的整数倍（见[收敛](#convergence)） |

## 定义 { #definition }

设 $u_p$ 是一个原子沿一个方向的位移，$p = (I, a)$，它的相位按波矢 $\mathbf q$ 逐晶胞变化。这个位移改变总势，其中包括电子的屏蔽。总势变化的矩阵元为

$$
d^p_{mn}(\mathbf k, \mathbf q) = \langle \psi_{\mathbf k+\mathbf q, m} |
\frac{\partial V}{\partial u_p} | \psi_{\mathbf k n} \rangle ,
$$

在 $\mathbf q = 0$ 处要减去费米能级的移动。对频率为 $\omega$、偏振为 $e_p$ 的声子 $\nu$，$|g_\nu|^2 = \frac{\hbar}{2\omega} |\sum_p e_p d^p / \sqrt{M_p}|^2$，并且

$$
\lambda_{\mathbf q\nu} = \frac{2}{\hbar\omega_{\mathbf q\nu} N(\varepsilon_F)} \Big\langle \sum_{mn} |g_\nu|^2\,
\delta(\varepsilon_{\mathbf k n} - \varepsilon_F)\, \delta(\varepsilon_{\mathbf k+\mathbf q, m} - \varepsilon_F) \Big\rangle_{\mathbf k},
\qquad
\alpha^2F(\omega) = \frac12 \Big\langle \sum_\nu \omega_{\mathbf q\nu} \lambda_{\mathbf q\nu}\, \delta(\omega - \omega_{\mathbf q\nu}) \Big\rangle_{\mathbf q},
$$

其中 $N$ 是一种自旋的态密度（[Savrasov 和 Savrasov 1996](../reference/references.md#savrasov1996)）。温度为 $T_e$ 的电子按费米黄金定则把能量传给温度为 $T$ 的声子。如果声子能量远小于 $k_B T$，功率就是 $G (T_e - T)$，其中（[Allen 1987](../reference/references.md#allen1987)）

$$
G(T_e) = \frac{4\pi k_B}{\hbar\Omega} \int \left(-\frac{\partial f}{\partial\varepsilon}\right) H(\varepsilon)\, d\varepsilon ,
\qquad
H(\varepsilon) = \Big\langle \sum_{mn} \sum_p \frac{\hbar^2}{2 M_p} |d^p_{mn}|^2\,
\delta(\varepsilon_{\mathbf k n} - \varepsilon)\, \delta(\varepsilon_{\mathbf k+\mathbf q, m} - \varepsilon) \Big\rangle_{\mathbf k, \mathbf q},
$$

这里 $\Omega$ 是晶胞的体积，两种自旋都计算在内。对一个波矢的所有声子求 $\hbar\omega |g_\nu|^2$ 之和，等于对各位移 $p$ 求和，所以 $H$ 与声子的频率和偏振无关。在费米能级处，$\hbar^2\lambda\langle\omega^2\rangle = 2 H(\varepsilon_F) / N(\varepsilon_F)$；再取 $H \propto N^2$，就得到 [`hot_electrons`](hot-electrons.md#the-coupling) 的耦合系数。计算 G 时把声子当作经典的。如果原子的温度低于 Debye 温度，得到的 G 偏大。

两个 delta 函数是 $\delta(\varepsilon_n - \varepsilon_m)$ 和 $\delta(\frac{\varepsilon_n + \varepsilon_m}{2} - \varepsilon)$，各用一个高斯函数代替。默认情况下，高斯函数的宽度取决于其自变量在相邻网格点之间的变化（[Yates 等 2007](../reference/references.md#yates2007)）。对每个 $\mathbf q$，电子网格的平移量都不同，并且避开所有对称面。如果网格落在对称面上，就会有整面的网格点包含能量相等的态对。矩阵 $\langle \sum d^{p*} d^{p'} \delta\delta \rangle$ 对每个星（star）只计算一个 $\mathbf q$，再旋转到其他波矢，与[动力学矩阵](dfpt.md#definition)的做法相同。

<!-- translated from 74b9f71f1eb0 -->
