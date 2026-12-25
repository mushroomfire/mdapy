# 光学谱 { #optical-spectra }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

`dielectric_function` 给出晶体在光学频率范围内各频率处的介电张量 ε(ω)，并由它得到折射率、反射率、吸收系数、光电导率和能量损失函数。它把自洽场能带之间独立电子的跃迁加起来，对金属还加上自由载流子的响应。它是 `ElectronicStructure` 的一个方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果。电子彼此响应时的静态张量以及 Born 有效电荷则由 [`dielectric`](dielectric.md) 给出。

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
structure = electronic_structure(silicon, DFT(800.0, kspacing=0.2, smearing="fixed"))
spectrum = structure.dielectric_function(np.arange(0.02, 10, 0.02), mesh=24, sigma=0.1)
spectrum.epsilon.imag  # (499, 3, 3)，吸收部分
spectrum.refractive_index[:, 0]  # 沿 x 偏振光的 n + iκ

aluminium = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
structure = electronic_structure(aluminium, DFT(500.0, kspacing=0.1, sigma=0.1))
metal = structure.dielectric_function(mesh=40, damping=0.047)  # eV
metal.plasma_frequency  # (3, 3)，eV²
metal.reflectivity[:, 0]

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.plot(spectrum.energies, spectrum.epsilon[:, 0, 0].real, label="real part")
    left.plot(spectrum.energies, spectrum.epsilon[:, 0, 0].imag, label="imaginary part")
    left.set(xlabel="photon energy (eV)", ylabel="dielectric function", xlim=(0, 10))
    left.legend()
    right.plot(metal.energies, metal.reflectivity[:, 0])
    right.set(xlabel="photon energy (eV)", ylabel="reflectivity",
              xlim=(0, 20), ylim=(0, 1), xticks=range(0, 21, 5))  # fmt: skip
    plot.save(fig, "images/optical-spectra", formats=("png",))
```

![硅的介电函数和铝的反射率](images/optical-spectra.png)

*左：PBE 下硅的 ε(ω)，零频处为 13.5，从直接带隙起开始吸收。右：铝的反射率，其自由载流子反射到约 15 eV；1.5 eV 处的凹陷是两条平行能带之间的吸收，其深度取决于 `sigma` 和[网格](#the-mesh)。*

## 参数 { #parameters }

| 参数 | 默认值 | 含义 |
|---|---|---|
| `energies` | 0.01 到 20，步长 0.01 | 光子能量（eV），为正 |
| `mesh` | 相邻间距不超过 0.08 1/Å | 过 Γ 点的网格沿各倒格矢的波矢数，一个或三个整数 |
| `bands` | 由 `energies` 和温度所需决定 | 从最低起的能带数 |
| `sigma` | 无：线性四面体 | 每个跃迁的高斯展宽（eV） |
| `damping` | 无 | 金属自由载流子失去动量的能量 ħ/τ（eV）；金属必须给出 |
| `scissors` | 0 | 绝缘体空带上移的能量（eV） |

占据数取 0 K 的（无论自洽场的 `smearing` 如何），或取 [`DFT`](hot-electrons.md) 的 `electron_temperature` 下的，化学势使这个网格上的电子数守恒。

## 结果 { #results }

返回 `DielectricFunction`，其数组只读：

| 属性 | 类型 | 含义 |
|---|---|---|
| `energies` | (W,) float64 | 光子能量，eV |
| `epsilon` | (W, 3, 3) complex128 | 介电张量，含跃迁和自由载流子；虚部为正表示吸收 |
| `epsilon_static` | (3, 3) float64 | 跃迁部分的零频值，为网格上的求和 |
| `plasma_frequency` | (3, 3) float64 | 自由载流子的 ħ²ω<sub>p</sub>²，eV²；绝缘体为零 |
| `mesh`, `bands` | (3,) int32, int32 | 网格和能带数 |
| `conductivity` | (W, 3, 3) complex128 | 光电导率，S/m |
| `energy_loss` | (W, 3) float64 | 小动量沿 x、y、z 方向时的 −Im 1/ε |
| `refractive_index` | (W, 3) complex128 | 沿 x、y、z 偏振光的 n + iκ |
| `reflectivity` | (W, 3) float64 | 从真空正入射时反射的强度比例 |
| `absorption` | (W, 3) float64 | 强度的吸收系数，1/m |

后三项要求 x、y、z 是张量的主轴，当某个非对角元超过对角元的 1e-3 时抛出 `InvalidParameter`：请旋转晶体。

[双温模型](../simulation/two-temperature.md)中的薄膜吸收脉冲的 1 − `reflectivity` 部分，吸收深度为 1/`absorption`，两者都取激光光子能量处的值；对热电子还要用 `electron_temperature`。

## 网格 { #the-mesh }

光谱需要的网格比能量密得多。本节的数值为 400 eV 下的 `pbe_pw`：硅用模守恒赝势，铝用超软赝势。

**绝缘体。** 硅的静态极限在 16 × 16 × 16 时就已达到。对能量做插值的四面体把带边放得过高、实部放得过低，误差大致随间距的平方减小；对每个跃迁取高斯则没有这个问题：

| 网格 | 1/Å | `epsilon_static` | 零频 ε，四面体 | 零频 ε，`sigma=0.1` |
|---|---:|---:|---:|---:|
| 8 | 0.25 | 14.62 | 12.45 | 14.64 |
| 12 | 0.17 | 13.62 | 12.53 | 13.63 |
| 16 | 0.13 | 13.50 | 12.86 | 13.51 |
| 24 | 0.084 | 13.48 | 13.17 | 13.49 |
| 32 | 0.063 | 13.48 | 13.29 | 13.49 |
| 48 | 0.042 | 13.48 | 13.39 | 13.49 |

在晶体透明的区域求折射率时给出 `sigma`，并保持在带边以下几个 `sigma`，因为带边的高斯尾部会吸收。四面体更适合描述吸收的形状：经 0.1 eV 展宽后，它的谱在 24 × 24 × 24 时与 48 × 48 × 48 的结果相差最多达峰值的 7 %，32 × 32 × 32 时为 3 %，而 `sigma=0.1` 的相应值为 14 % 和 8 %。

**金属。** 自由载流子收敛快，带间跃迁则不然。铝中有两条能带在布里渊区的整个面上平行，相距约 1.5 eV，形成那里的吸收峰：

| 网格 | 1/Å | ħω<sub>p</sub>，eV | 1.5 eV 处 Im ε，四面体 | `sigma=0.1` | `sigma=0.2` |
|---|---:|---:|---:|---:|---:|
| 16 | 0.17 | 11.85 | 23.2 | 102.0 | 55.8 |
| 24 | 0.11 | 12.45 | 26.8 | 55.3 | 35.4 |
| 32 | 0.084 | 12.35 | 37.8 | 55.1 | 41.9 |
| 48 | 0.056 | 12.49 | 58.1 | 60.9 | 44.8 |
| 64 | 0.042 | 12.46 | 83.6 | 64.9 | 44.7 |
| 80 | 0.034 | 12.46 | 111.3 | 63.6 | 44.7 |
| 96 | 0.028 | 12.45 | 136.8 | 63.9 | 44.8 |

Im ε 是跃迁部分的值，不含自由载流子。默认网格把等离子体频率保持在约 1 % 以内。用四面体时，1.5 eV 处的峰没有收敛的高度：网格越密它越高。用 `sigma` 则有：取 0.2 eV 时从 48 × 48 × 48 起收敛，取 0.1 eV 时从 64 × 64 × 64 起收敛到 2 % 以内，但这个高度是所给展宽宽度的高度：宽度减半，峰高变为 1.4 倍。请给出能代表真实金属展宽的 `sigma`，并加密 `mesh` 直到所需的那部分谱不再变化。电子温度为 10 000 K 时，等离子体频率收敛得更快：16 × 16 × 16 时为 12.80 eV，48 × 48 × 48 时为 12.78 eV。

## 金属的阻尼 { #the-damping-of-a-metal }

静止完美晶体的能带并不告诉我们载流子失去动量有多快，因此没有 `damping` 的金属会被拒绝。对室温实测光谱的拟合（[Rakić 等 1998](../reference/references.md#rakic1998)，其表 2 中的 Γ<sub>0</sub>）给出铜为 0.030 eV，铝为 0.047，银和镍为 0.048，金为 0.053，钨为 0.064，铂为 0.080。电阻率 ρ 也能给出它：ħ/τ = ħε<sub>0</sub>ω<sub>p</sub>²ρ。它随原子温度增大，远高于室温时也随电子温度增大：对热金属，该值由你决定，而在 1.5 eV 处它决定了相当大部分的吸收。

只有自由载流子有阻尼。两条能带之间的跃迁，无论它们靠得多近，都算跃迁，直到间距小于 1e-5 eV，此时它们算作一组简并的自由载流子能带。当费米能级处的能带分开不超过 `damping` 时（例如一个小势场打开的交叉点处），这两类在真实金属中并不分开，载流子会在这样的能带之间散射：于是在光子能量低于几倍 `damping` 处，结果仍保留实验测不到的结构。

## 独立电子近似遗漏了什么 { #what-independent-electrons-miss }

- **电子与空穴相互吸引。** 缺了它，硅在 3.4 eV 处的第一个强峰偏弱，而 MgO、LiF、金刚石等宽带隙晶体带隙以下的束缚激子则完全没有。
- **局域场。** 电子不对彼此产生的场作响应：静态极限比包含局域场的 [`dielectric`](dielectric.md) 高几个百分点。
- LDA 和 GGA 泛函的**带隙**偏小，因此吸收起始能量过低，静态极限过大。`scissors` 把空带整体上移一个常数，能带之间的位置矩阵元不变，正如 [Levine 与 Allan (1989)](../reference/references.md#levine1989) 所论证的：谱原样上移，静态极限下降。
- **声子。** 只有同一波矢处的跃迁：硅和金刚石直到直接带隙都是透明的。
- **真空。** 平板模型的张量是整个晶胞的张量，包括真空。

## 错误 { #errors }

| 错误 | 触发条件 |
|---|---|
| `InvalidParameter` | `energies`、`sigma`、`damping`、`mesh` 或 `bands` 不为正；`scissors` 为负 |
| `InvalidParameter` | 金属没有给 `damping`；金属或带 `electron_temperature` 时给了 `scissors` |
| `InvalidParameter` | 能带过于平坦，四面体漏掉超过 5 % 的跃迁，如大晶胞中的分子：请给出 `sigma` |
| `InvalidParameter` | 在求解任何能带之前指名拒绝：旋量（非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`）、r2SCAN、HSE06、[热电子泛函](functionals.md#free-energies-for-hot-electrons)、超软赝势或 PAW 数据集上的 `hubbard`、`constrain_moments`、`total_magnetization`、`excitation`、`charge` 和 `dipole_correction` |
| `CalculationFailed` | 某条能带不收敛；给定的 `bands` 达不到占据态以上的最高光子能量 |

接受共线自旋，以及模守恒赝势下的 DFT+U。

## 定义 { #definition }

采用 [Ehrenreich 与 Cohen (1959)](../reference/references.md#ehrenreich1959) 的形式，hartree 原子单位，$w_k$ 为网格权重，$f$ 为满带容纳的电子数（无自旋时为 2；有自旋时为 1，此时求和也遍历自旋），$f_{nk}$ 为从 0 到 1 的 Fermi-Dirac 占据数，$\varepsilon_{mn} = \varepsilon_{mk} - \varepsilon_{nk}$，$\Omega$ 为晶胞体积：

$$
\varepsilon_{ab}(\omega) = \delta_{ab} + \frac{4\pi}{\Omega} \sum_k w_k f
\sum_{\varepsilon_m > \varepsilon_n} (f_{nk} - f_{mk})\, \mathrm{Re}(r^a_{nm} r^b_{mn})
\left[\frac{1}{\varepsilon_{mn} - \omega} + \frac{1}{\varepsilon_{mn} + \omega}\right]
- \frac{\omega^2_{p,ab}}{\omega(\omega + i\gamma)},
$$

$$
\omega^2_{p,ab} = \frac{4\pi}{\Omega} \sum_k w_k f \sum_n
\left(-\frac{\partial f}{\partial \varepsilon}\right)_{nk} v^a_{nn} v^b_{nn},
$$

$\gamma$ 即 `damping`。位置矩阵元由速度得出，$r_{nm} = -i\, v_{nm} / (\varepsilon_n - \varepsilon_m)$，速度矩阵元包含动能和赝势投影子对波矢的导数，对超软赝势和 PAW 数据集，还包含交叠算符的导数和缀加电荷的偶极矩（[Tóbik 与 Dal Corso 2004](../reference/references.md#tobik2004)）。对一组简并能带，$v^a v^b$ 取其矩阵元之和，它与能带的选取无关。

虚部是过间隔 0.01 eV 各点的折线。不给 `sigma` 时，每个点是线性四面体中对等 $\varepsilon_{mn}$ 面的积分（[Blöchl 等 1994](../reference/references.md#blochl1994)，不含其修正），每个四面体内 $(f_n - f_m)\, v^a v^b$ 为线性，再除以 $\omega^2$；费米面部分同样处理。实部是该折线的 Kramers-Kronig 积分，对该折线是精确的。由晶体对称操作相互联系的波矢只求解一次，其张量经旋转得到。

<!-- translated from ff04b141eafd -->
