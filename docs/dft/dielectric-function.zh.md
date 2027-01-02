# 光学谱 { #optical-spectra }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

晶体如何吸收、反射和折射光？`dielectric_function` 在指定的光子能量处计算介电张量 ε(ω)。由它可以得到折射率、反射率、吸收系数、光电导率和能量损失函数。

计算采用独立电子近似：把自洽计算所得能带之间的电子跃迁加起来，对金属再加上自由载流子的响应。这个函数是 `ElectronicStructure` 的方法，该对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 返回。如果需要考虑电子之间相互响应的静态张量，或者需要 Born 有效电荷，应使用 [`dielectric`](dielectric.md)。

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

*左：PBE 计算的硅的 ε(ω)。能量为零时为 13.5，从直接带隙处开始吸收。右：铝的反射率。自由载流子反射约 15 eV 以下的光。1.5 eV 处的凹陷来自两条平行能带之间的吸收，其深度取决于 `sigma` 和[网格](#the-mesh)。*

## 参数 { #parameters }

| 参数 | 默认值 | 含义 |
|---|---|---|
| `energies` | 0.01 到 20，步长 0.01 | 光子能量，单位 eV，必须为正 |
| `mesh` | 相邻波矢间距不超过 0.08 1/Å | 沿各倒格矢的波矢数，一个或三个整数，网格经过 Γ 点 |
| `bands` | 由 `energies` 和温度决定，取够用的数目 | 能带数，从最低的能带算起 |
| `sigma` | 无：用线性四面体方法 | 每个跃迁的高斯展宽宽度，单位 eV |
| `damping` | 无 | 能量 ħ/τ，单位 eV，表示金属中自由载流子失去动量的快慢。金属必须设置 |
| `scissors` | 0 | 把绝缘体的空带向上移动的能量，单位 eV |

无论自洽计算的 `smearing` 是什么，能带都按 0 K 占据。如果 [`DFT`](hot-electrons.md) 设置了 `electron_temperature`，则按这个温度占据。化学势的取值保证这个网格上的电子数正确。

## 结果 { #results }

`dielectric_function` 返回 `DielectricFunction`，其中的数组都是只读的：

| 属性 | 类型 | 含义 |
|---|---|---|
| `energies` | (W,) float64 | 光子能量，eV |
| `epsilon` | (W, 3, 3) complex128 | 介电张量，包括跃迁和自由载流子的贡献。虚部为正表示吸收 |
| `epsilon_static` | (3, 3) float64 | 零频率处只由跃迁贡献的张量，由网格上的求和得到 |
| `plasma_frequency` | (3, 3) float64 | 自由载流子的 ħ²ω<sub>p</sub>²，eV²；绝缘体为零 |
| `mesh`, `bands` | (3,) int32, int32 | 网格和能带数 |
| `conductivity` | (W, 3, 3) complex128 | 光电导率，S/m |
| `energy_loss` | (W, 3) float64 | 动量很小且沿 x、y、z 方向时的 −Im 1/ε。有限动量见[能量损失](energy-loss.md) |
| `refractive_index` | (W, 3) complex128 | 沿 x、y、z 偏振的光的 n + iκ |
| `reflectivity` | (W, 3) float64 | 光从真空正入射时，被反射的强度比例 |
| `absorption` | (W, 3) float64 | 强度的吸收系数，1/m |

只有当 x、y、z 是张量的主轴时，后三项才有定义。如果有非对角元大于对角元的 1e-3，它们抛出 `InvalidParameter`。这时应旋转晶体。

这些结果可以用于[双温模型](../simulation/two-temperature.md)中被激光加热的薄膜。在激光的光子能量处，薄膜吸收脉冲能量的比例为 1 − `reflectivity`，吸收深度为 1/`absorption`。设置 `electron_temperature` 可以得到热电子情况下的这两个值。电场很强，或者需要考虑电子之间的相互响应时，请使用[实时 TDDFT](laser-pulses.md)。

## 网格 { #the-mesh }

计算光谱所需的网格比计算能量密得多。下面的数值用 `pbe_pw` 在 400 eV 下算出，硅用模守恒赝势，铝用超软赝势。

**绝缘体。** 对硅，`epsilon_static` 在 16 × 16 × 16 时已经收敛。四面体方法在网格点之间对能量插值，这使带边偏高、实部偏低，误差大致与网格间距的平方成正比。对每个跃迁使用高斯展宽则没有这种误差：

| 网格 | 1/Å | `epsilon_static` | 零频 ε，四面体 | 零频 ε，`sigma=0.1` |
|---|---:|---:|---:|---:|
| 8 | 0.25 | 14.62 | 12.45 | 14.64 |
| 12 | 0.17 | 13.62 | 12.53 | 13.63 |
| 16 | 0.13 | 13.50 | 12.86 | 13.51 |
| 24 | 0.084 | 13.48 | 13.17 | 13.49 |
| 32 | 0.063 | 13.48 | 13.29 | 13.49 |
| 48 | 0.042 | 13.48 | 13.39 | 13.49 |

要计算晶体透明区的折射率，应设置 `sigma`，并且光子能量要比吸收边低几个 `sigma`，因为吸收边的高斯尾部也会产生吸收。要得到吸收谱的形状，四面体方法更好。它的谱在算出后再展宽 0.1 eV，与 48 × 48 × 48 网格的谱相比，24 × 24 × 24 时最多相差峰值的 7 %，32 × 32 × 32 时最多相差 3 %。使用 `sigma=0.1` 时，相应的差别为 14 % 和 8 %。

**金属。** 自由载流子的贡献收敛很快，能带之间的跃迁则不然。在铝中，有两条能带在布里渊区的整个面上相互平行，能量相差约 1.5 eV。因此铝的吸收在这个能量处有一个峰：

| 网格 | 1/Å | ħω<sub>p</sub>，eV | 1.5 eV 处 Im ε，四面体 | `sigma=0.1` | `sigma=0.2` |
|---|---:|---:|---:|---:|---:|
| 16 | 0.17 | 11.85 | 23.2 | 102.0 | 55.8 |
| 24 | 0.11 | 12.45 | 26.8 | 55.3 | 35.4 |
| 32 | 0.084 | 12.35 | 37.8 | 55.1 | 41.9 |
| 48 | 0.056 | 12.49 | 58.1 | 60.9 | 44.8 |
| 64 | 0.042 | 12.46 | 83.6 | 64.9 | 44.7 |
| 80 | 0.034 | 12.46 | 111.3 | 63.6 | 44.7 |
| 96 | 0.028 | 12.45 | 136.8 | 63.9 | 44.8 |

表中的 Im ε 只包含跃迁的贡献，不包含自由载流子。

- **等离子体频率**在默认网格上的误差约为 1 %。电子温度为 10 000 K 时收敛更快：16 × 16 × 16 时为 12.80 eV，48 × 48 × 48 时为 12.78 eV。
- **用四面体方法时，** 1.5 eV 处的峰始终不收敛，网格每加密一次，它就更高。
- **用 `sigma` 时，** 这个峰会收敛：0.2 eV 时从 48 × 48 × 48 起收敛；0.1 eV 时从 64 × 64 × 64 起收敛到 2 % 以内。但峰高取决于所选的宽度，宽度减半，峰高变为 1.4 倍。

因此，应选取能代表真实金属展宽的 `sigma`，再增大 `mesh`，直到所需的那部分光谱不再变化。

## 金属的阻尼 { #the-damping-of-a-metal }

从静止的完美晶体的能带，看不出载流子失去动量有多快。所以金属必须设置 `damping`，否则 `dielectric_function` 会报错。下面的数值由室温下测得的光谱拟合得到（[Rakić 等 1998](../reference/references.md#rakic1998) 表 2 中的 Γ<sub>0</sub>）：

| 金属 | `damping`，eV |
|---|---:|
| 铜 | 0.030 |
| 铝 | 0.047 |
| 银、镍 | 0.048 |
| 金 | 0.053 |
| 钨 | 0.064 |
| 铂 | 0.080 |

也可以由电阻率 ρ 计算：ħ/τ = ħε<sub>0</sub>ω<sub>p</sub>²ρ。阻尼随原子温度升高而增大；远高于室温时，还随电子温度升高而增大。对热金属，需要自己选定这个值，而它对 1.5 eV 处的吸收影响很大。

`damping` 只作用于自由载流子。两条能带无论靠得多近，只要能量差大于 1e-5 eV，MDAPY 就把它们当作不同的能带；差别更小时视为简并，归入自由载流子。而在真实金属中，如果两条能带的间距小于 `damping`，载流子会在它们之间散射。如果这样的能带位于费米能级处，例如较小的势在能带交叉处打开了一个能隙，跃迁和自由载流子就不再能分开。这时，在光子能量低于 `damping` 的几倍时，计算结果会出现实验中看不到的结构。

## 独立电子近似遗漏了什么 { #what-independent-electrons-miss }

- **电子与空穴的吸引。** 没有考虑这种作用，所以硅在 3.4 eV 处的第一个强峰偏弱。对 MgO、LiF 和金刚石等宽带隙晶体，带隙以下的束缚激子完全没有出现。
- **局域场。** 电子不响应彼此的场，因此静态极限比包含局域场的 [`dielectric`](dielectric.md) 的结果高几个百分点。
- **正确的带隙。** LDA 和 GGA 泛函的带隙偏小，因此吸收开始的能量偏低，静态极限偏大。`scissors` 按 [Levine 和 Allan (1989)](../reference/references.md#levine1989) 的方法把空带整体向上移动一个常数，能带之间的位置矩阵元保持不变。光谱整体向高能移动而形状不变，静态极限降低。这个常数可以由 [`gw`](gw.md) 算出的带隙得到。
- **声子。** 只包括波矢相同的跃迁，所以硅和金刚石在直接带隙以下都是透明的。

对平板模型，张量是整个晶胞的张量，包括真空。

## 错误 { #errors }

| 错误 | 触发条件 |
|---|---|
| `InvalidParameter` | `energies`、`sigma`、`damping`、`mesh` 或 `bands` 不是正数，或 `scissors` 为负 |
| `InvalidParameter` | 金属没有设置 `damping`；对金属或在设置了 `electron_temperature` 时使用 `scissors` |
| `InvalidParameter` | 能带太平，四面体方法漏掉了超过 5 % 的跃迁，例如大晶胞中的分子。应设置 `sigma` |
| `InvalidParameter` | 计算器使用了不支持的设置。在求解任何能带之前就报错，并指出是哪一项：旋量（非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`）、r2SCAN、HSE06、[热电子泛函](functionals.md#free-energies-for-hot-electrons)、超软赝势或 PAW 数据集下的 `hubbard`、`constrain_moments`、`total_magnetization`、`excitation`、`charge` 或 `dipole_correction` |
| `CalculationFailed` | 有能带不收敛，或设置的 `bands` 太少，最高能带没有达到占据态以上最高光子能量处 |

支持共线自旋，也支持模守恒赝势下的 DFT+U。

## 定义 { #definition }

介电张量采用 [Ehrenreich 和 Cohen (1959)](../reference/references.md#ehrenreich1959) 的形式，使用 hartree 原子单位。$w_k$ 是网格的权重。$f$ 是一条满带的电子数：不考虑自旋时为 2；有自旋时为 1，这时求和也遍历两种自旋。$f_{nk}$ 是 0 到 1 之间的 Fermi-Dirac 占据数，$\varepsilon_{mn} = \varepsilon_{mk} - \varepsilon_{nk}$，$\Omega$ 是晶胞体积：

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

其中 $\gamma$ 就是 `damping`。位置矩阵元由速度矩阵元得到，$r_{nm} = -i\, v_{nm} / (\varepsilon_n - \varepsilon_m)$。速度包含动能和赝势投影子对波矢的导数；对超软赝势和 PAW 数据集，还包含重叠算符的导数和缀加电荷的偶极矩（[Tóbik 和 Dal Corso 2004](../reference/references.md#tobik2004)）。对简并能带，$v^a v^b$ 是它们所有矩阵元之和，与简并能带的选取方式无关。

虚部在间隔 0.01 eV 的点上计算，点与点之间为线性。不设置 `sigma` 时，每个点的值是在线性四面体中对 $\varepsilon_{mn}$ 等值面的积分（[Blöchl 等 1994](../reference/references.md#blochl1994)，不含其中的修正）。在每个四面体内，$(f_n - f_m)\, v^a v^b$ 是线性的，积分结果再除以 $\omega^2$。费米面上的积分用同样的方法计算。实部是对这个分段线性虚部的严格 Kramers-Kronig 积分。对称性等价的波矢只求解一个，再把它的张量旋转到其他波矢。

<!-- translated from 7757d97788c9 -->
